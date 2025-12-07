# ===========================================================================
# 1. SETUP & IMPORTS
# ===========================================================================
import os
import pickle
import warnings
import cv2
import numpy as np
import pandas as pd
import time
import sys
import zipfile
import traceback  # For detailed error reporting
import random

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

# --- Import for advanced metrics ---
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm
from PIL import Image

# --- FIX for Matplotlib/Tkinter RuntimeError ---
# Set a non-interactive backend *before* importing pyplot
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torch.optim.lr_scheduler import ReduceLROnPlateau

warnings.filterwarnings("ignore")


# ===========================================================================
# 2. REPRODUCIBILITY
# ===========================================================================
def set_seeds(seed_value=42):
    """Sets all random seeds for full reproducibility."""
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ===========================================================================
# 3. CONFIGURATION
# ===========================================================================
class Config:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    BASE_DATASET_DIR = os.path.join(SCRIPT_DIR, "ZIP datasets")

    DATASET_CATALOG = {
        "1": {
            "name": "Medical_Waste_4.0",
            "zip_name": "Medical Waste 4.0.zip",
            "image_path": r"Medical Waste 4.0",
            "finetune_epochs": 8,
        },
        "2": {
            "name": "XRay_Fracture_Comprehensive",
            "zip_name": "X-ray Bone Fracture Dataset Comprehensive Imaging for Fracture Classification and Medical Research.zip",
            "image_path": r"X-ray Bone Fracture Dataset Comprehensive Imaging for Fracture Classification and Medical Research\Bone -Fracture.zip\Bone Fracture\Augmented",
            "finetune_epochs": 8,
        },
        "3": {
            "name": "UC_Merced",
            "zip_name": "archive.zip",
            "image_path": r"UCMerced_LandUse\UCMerced_LandUse\Images",
            "finetune_epochs": 8,
        },
    }
    IMAGE_SIZE = (256, 256)
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    FINETUNE_BATCH_SIZE = 32
    # --- ADJUST NUM_WORKERS ---
    # Set based on your CPU cores, e.g., os.cpu_count() or a lower number like 4 or 8
    # If you get errors related to multiprocessing/pickling, set this to 0
    NUM_WORKERS = 0 if sys.platform == "win32" else 8  # Safer default for Windows
    # ---
    L2_REG_FACTOR = 0.001
    EARLY_STOPPING_PATIENCE = 3
    FITNESS_ERROR_WEIGHT = 0.99
    DSSA_MAX_ITER = 50
    DSSA_N_SALPS = 20
    FINAL_CLASSIFIER = "SVM"  # Can be "SVM", "RandomForest"
    OUTPUT_DIR = "project_output"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ===========================================================================
# 4. UI MANAGER CLASS
# ===========================================================================
class UIManager:
    """Handles console output formatting."""

    class Color:
        RESET = "\033[0m"
        BOLD = "\033[1m"
        CYAN = "\033[36m"
        GREEN = "\033[32m"
        YELLOW = "\033[33m"
        MAGENTA = "\033[35m"
        BLUE = "\033[34m"
        RED = "\033[31m"

    def header(self, text, color=Color.CYAN):
        print(
            f"\n{color}┌{'─' * 78}┐{self.Color.RESET}\n{color}│ {self.Color.BOLD}{text:<76}{self.Color.RESET}{color} │{self.Color.RESET}\n{color}└{'─' * 78}┘{self.Color.RESET}"
        )

    def status(self, message, status="INFO"):
        prefixes = {"INFO": "i", "SUCCESS": "✓", "WARN": "!", "ERROR": "x"}
        colors = {
            "INFO": self.Color.BLUE,
            "SUCCESS": self.Color.GREEN,
            "WARN": self.Color.YELLOW,
            "ERROR": self.Color.RED,
        }
        print(
            f"  {colors.get(status, self.Color.RESET)}[{prefixes.get(status, '?')}] {message}{self.Color.RESET}"
        )

    def kv_pair(self, key, value):
        print(
            f"    {self.Color.MAGENTA}▫{self.Color.RESET} {key:<25}: {self.Color.BOLD}{value}{self.Color.RESET}"
        )

    def prompt(self, message):
        return input(f"\n{self.Color.BOLD}  > {message}: {self.Color.RESET}")

    def wait_for_user(self, prompt_text="Press [Enter] to continue..."):
        try:
            input(f"\n{self.Color.YELLOW}  ! {prompt_text}{self.Color.RESET}")
        except KeyboardInterrupt:
            self.status("\nUser requested exit.", "ERROR")
            sys.exit()


# ===========================================================================
# 5. CORE LOGIC
# ===========================================================================


def auto_unzip_and_get_path(ui, base_dir, zip_name, expected_image_path):
    """Handles outer and potentially one level of nested zip extraction."""
    path_parts = expected_image_path.replace("\\", "/").split("/")
    inner_zip_index = next(
        (i for i, part in enumerate(path_parts) if part.lower().endswith(".zip")), -1
    )
    correct_final_path = (
        os.path.join(base_dir, *(path_parts[inner_zip_index + 1 :]))
        if inner_zip_index != -1
        else os.path.join(base_dir, *path_parts)
    )

    if os.path.exists(correct_final_path) and os.path.isdir(correct_final_path):
        ui.status(f"Dataset path found: {correct_final_path}", "SUCCESS")
        return correct_final_path
    ui.status(f"Processing outer ZIP: {zip_name}", "INFO")
    outer_zip_file_path = os.path.join(base_dir, zip_name)
    if not os.path.exists(outer_zip_file_path):
        ui.status(f"Outer ZIP not found: {outer_zip_file_path}", "ERROR")
        return None
    expected_outer_item_path = os.path.join(base_dir, path_parts[0])
    if not os.path.exists(expected_outer_item_path):
        ui.status(f"Extracting outer ZIP: {outer_zip_file_path}...", "INFO")
        ui.status("This might take a moment...", "INFO")
        try:
            with zipfile.ZipFile(outer_zip_file_path, "r") as zr:
                zr.extractall(base_dir)
            ui.status("Outer ZIP extraction complete.", "SUCCESS")
        except Exception as e:
            ui.status(f"Outer ZIP extraction failed: {e}", "ERROR")
            traceback.print_exc()
            return None
    else:
        ui.status(f"Assuming outer ZIP '{zip_name}' already extracted.", "INFO")
    if inner_zip_index != -1:
        inner_zip_file_path = os.path.join(base_dir, *path_parts[: inner_zip_index + 1])
        inner_extract_target_dir = base_dir
        ui.status(f"Nested ZIP detected: {path_parts[inner_zip_index]}", "INFO")
        if not os.path.exists(inner_zip_file_path):
            ui.status(f"Inner ZIP NOT found: {inner_zip_file_path}", "ERROR")
            return None
        if os.path.exists(correct_final_path) and os.path.isdir(correct_final_path):
            ui.status(
                f"Assuming inner ZIP '{path_parts[inner_zip_index]}' already extracted.",
                "INFO",
            )
        else:
            ui.status(f"Extracting inner ZIP: {inner_zip_file_path}...", "INFO")
            ui.status(f"Extracting to: {inner_extract_target_dir}", "INFO")
            try:
                with zipfile.ZipFile(inner_zip_file_path, "r") as zr:
                    zr.extractall(inner_extract_target_dir)
                ui.status("Inner ZIP extraction complete.", "SUCCESS")
            except Exception as e:
                ui.status(f"Inner ZIP extraction failed: {e}", "ERROR")
                traceback.print_exc()
                return None
    if os.path.exists(correct_final_path) and os.path.isdir(correct_final_path):
        ui.status(f"Verified dataset path: {correct_final_path}", "SUCCESS")
        return correct_final_path
    else:
        ui.status(f"Verification failed. Path NOT found: {correct_final_path}", "ERROR")
        ui.status("Please check 'image_path' in Config.", "WARN")
        return None


def custom_collate(batch):
    """Collator function that filters out None values."""
    batch = list(filter(lambda x: x is not None and x[0] is not None, batch))
    if not batch:
        return torch.tensor([]), torch.tensor([])
    return torch.utils.data.dataloader.default_collate(batch)


class ImageDataset(Dataset):
    """Loads images for PyTorch."""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths, self.labels, self.transform = image_paths, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert("RGB")
            img_np = np.array(img)
            img_resized = cv2.resize(img_np, Config.IMAGE_SIZE)
            image = Image.fromarray(img_resized)
            if self.transform:
                image = self.transform(image)
            return image, torch.tensor(self.labels[idx], dtype=torch.long)
        except Exception as e:
            print(
                f"W: Img load/transform error {os.path.basename(self.image_paths[idx])}: {e}. Skipping."
            )
            return None, None


class ConvNeXtFeatureExtractor(nn.Module):
    """ConvNeXt feature extractor."""

    def __init__(
        self, num_classes=0
    ):  # num_classes is placeholder, not directly used in extraction
        super().__init__()
        convnext = models.convnext_tiny(
            weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        )
        self.features = convnext.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.custom_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.5),
        )
        self.feature_layer = nn.Sequential(nn.Linear(1024, 512), nn.ReLU())
        for p in self.parameters():
            p.requires_grad = False
        for i in [6, 7]:
            for p in self.features[i].parameters():
                p.requires_grad = True
        for p in self.custom_head.parameters():
            p.requires_grad = True
        for p in self.feature_layer.parameters():
            p.requires_grad = True

    def forward(self, x):
        raise NotImplementedError("Use extract() method.")

    def extract(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.custom_head(x)
        x = self.feature_layer(x)
        return x


def train_model(
    ui, model, train_loader, val_loader, criterion, optimizer, scheduler, epochs, device
):
    """Trains/validates model with early stopping."""
    best_val_loss = float("inf")
    patience_counter = 0
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best_model_state = None

    # --- Add temporary classifier head for fine-tuning ---
    # --- FIX: Use np.unique() to get number of classes from numpy array ---
    num_classes = len(np.unique(train_loader.dataset.labels))
    temp_classifier = nn.Linear(512, num_classes).to(device)
    # ---
    optimizer.add_param_group(
        {"params": temp_classifier.parameters()}
    )  # Add its params to optimizer

    for epoch in range(epochs):
        model.train()
        temp_classifier.train()
        train_loss, train_correct, train_total = 0, 0, 0
        train_pbar = tqdm(
            train_loader,
            desc=f"  Epoch {epoch + 1}/{epochs} [Train]",
            bar_format="{l_bar}{bar:20}{r_bar}",
            colour="green",
            file=sys.stdout,
        )
        for inputs, labels in train_pbar:
            if inputs.nelement() == 0:
                continue
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            features = model.extract(inputs)
            outputs = temp_classifier(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            if train_total > 0:
                train_pbar.set_postfix(
                    loss=f"{train_loss/train_total:.4f}",
                    acc=f"{train_correct/train_total:.4f}",
                )
        if train_total == 0:
            ui.status(f"Ep {epoch+1} train skip: No valid data.", "WARN")
            continue
        history["loss"].append(train_loss / train_total)
        history["accuracy"].append(train_correct / train_total)

        model.eval()
        temp_classifier.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        val_pbar = tqdm(
            val_loader,
            desc=f"  Epoch {epoch + 1}/{epochs} [Valid]",
            bar_format="{l_bar}{bar:20}{r_bar}",
            colour="blue",
            file=sys.stdout,
        )
        with torch.no_grad():
            for inputs, labels in val_pbar:
                if inputs.nelement() == 0:
                    continue
                inputs, labels = inputs.to(device), labels.to(device)
                features = model.extract(inputs)
                outputs = temp_classifier(features)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                if val_total > 0:
                    val_pbar.set_postfix(
                        val_loss=f"{val_loss/val_total:.4f}",
                        val_acc=f"{val_correct/val_total:.4f}",
                    )
        if val_total == 0:
            ui.status(f"Ep {epoch+1} valid skip: No valid data.", "WARN")
            continue
        avg_val_loss = val_loss / val_total
        avg_val_acc = val_correct / val_total
        history["val_loss"].append(avg_val_loss)
        history["val_accuracy"].append(avg_val_acc)
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= Config.EARLY_STOPPING_PATIENCE:
                ui.status(f"Early stopping at epoch {epoch + 1}.", "WARN")
                break

    del temp_classifier
    torch.cuda.empty_cache() if Config.DEVICE == "cuda" else None  # Clean up temp head

    if best_model_state:
        ui.status(
            f"Loading best extractor weights (epoch {np.argmin(history['val_loss']) + 1}).",
            "INFO",
        )
        model.load_state_dict(best_model_state)
    else:
        ui.status("No improvement. Using initial extractor weights.", "WARN")
    return model, history


def load_images_from_single_dataset(dataset_path, image_size, dataset_name):
    """Scans for image files."""
    image_paths, labels = [], []
    if not os.path.isdir(dataset_path):
        print(f"E: Dataset path invalid: {dataset_path}")
        return [], []
    try:
        class_names = sorted(
            [
                d
                for d in os.listdir(dataset_path)
                if os.path.isdir(os.path.join(dataset_path, d))
                and not d.startswith(".")
                and not d.startswith("_")
            ]
        )
    except Exception as e:
        print(f"E: Cannot read class dirs in {dataset_path}: {e}")
        return [], []
    if not class_names:
        print(f"E: No class subdirs found in {dataset_path}")
        return [], []
    allowed_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    for cn in tqdm(
        class_names,
        desc=f"  > Scanning {dataset_name}",
        ncols=100,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}",
        file=sys.stdout,
    ):
        cp = os.path.join(dataset_path, cn)
        try:
            items = os.listdir(cp)
        except Exception as e:
            print(f"W: Cannot read dir {cp}: {e}. Skip class.")
            continue
        for item in items:
            try:
                ip = os.path.join(cp, item)
                if os.path.isdir(ip):
                    continue
                if os.path.splitext(item)[1].lower() in allowed_ext:
                    try:
                        with open(ip, "rb") as f:
                            f.read(10)  # Quick read check
                        image_paths.append(ip)
                        labels.append(cn)
                    except Exception as e:
                        print(
                            f"W: Skipping unreadable/corrupt image {os.path.basename(ip)}: {e}"
                        )
            except Exception as e:
                print(f"W: Error processing item {item} in {cp}: {e}. Skip.")
    return image_paths, labels


def build_and_finetune_model(
    ui, X_train_paths, y_train_enc, X_val_paths, y_val_enc, epochs
):
    """Builds and fine-tunes the ConvNeXt feature extractor."""
    ui.status(f"Using device: {Config.DEVICE}", "INFO")
    train_tfm = transforms.Compose(
        [
            transforms.RandomRotation(20),
            transforms.RandomHorizontalFlip(),
            transforms.RandomResizedCrop(Config.IMAGE_SIZE[0], scale=(0.8, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    val_tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    train_ds = ImageDataset(X_train_paths, y_train_enc, train_tfm)
    val_ds = ImageDataset(X_val_paths, y_val_enc, val_tfm)
    if not train_ds or not val_ds:
        ui.status("Dataset creation failed.", "ERROR")
        return None, None  # Return None for history
    num_classes = len(np.unique(np.concatenate((y_train_enc, y_val_enc))))
    if num_classes < 2:
        ui.status(f"Need >= 2 classes, found {num_classes}.", "ERROR")
        return None, None  # Return None for history
    pin = Config.DEVICE == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=Config.FINETUNE_BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=pin,
        collate_fn=custom_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=Config.FINETUNE_BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=pin,
        collate_fn=custom_collate,
    )
    model = ConvNeXtFeatureExtractor().to(Config.DEVICE)  # Instantiate base extractor
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.0001,
        weight_decay=Config.L2_REG_FACTOR,
    )
    scheduler = ReduceLROnPlateau(optimizer, "min", patience=1, factor=0.1)
    ui.status(f"Starting fine-tuning extractor (max {epochs} epochs)...", "INFO")
    model, history = train_model(
        ui,
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        epochs,
        Config.DEVICE,
    )
    if not history or not history["val_loss"]:
        ui.status("Fine-tuning failed.", "ERROR")
        return None, history  # Return history even if failed
    best_idx = np.argmin(history["val_loss"])
    ui.status("Extractor fine-tuning complete.", "SUCCESS")
    ui.kv_pair("Best Epoch", f"{best_idx + 1}/{len(history['val_loss'])}")
    ui.kv_pair("Best Val Loss", f"{history['val_loss'][best_idx]:.4f}")
    ui.kv_pair("Val Acc (Best Epoch)", f"{history['val_accuracy'][best_idx]*100:.2f}%")
    model.eval()
    return model, history  # <-- *** CHANGED: RETURN HISTORY ***


class DynamicSalpSwarmAlgorithm:
    """DSSA for Feature Selection."""

    def __init__(self, n_salps, max_iter, dim):
        if not (
            isinstance(n_salps, int)
            and n_salps > 0
            and isinstance(max_iter, int)
            and max_iter > 0
            and isinstance(dim, int)
            and dim >= 0
        ):
            raise ValueError("Invalid DSSA params")
        self.n_salps, self.max_iter, self.dim = n_salps, max_iter, dim
        self.best_accuracy = 0.0
        self.best_accuracy_pos = np.zeros(self.dim) if self.dim > 0 else np.array([])
        self.all_accuracies = []

    def _fitness(self, pos, X_tr, y_tr, X_v, y_v):
        if self.dim == 0:
            self.all_accuracies.append(0.0)
            return 1.0
        pos = np.asarray(pos)
        selected = np.where(pos > 0.5)[0]
        num_selected = len(selected)
        acc = 0.0
        if num_selected > 0 and num_selected <= X_tr.shape[1]:
            try:
                X_tr_sel, X_v_sel = X_tr[:, selected], X_v[:, selected]
                if X_tr_sel.shape[0] > 1 and not np.all(
                    np.std(X_tr_sel, axis=0) < 1e-6
                ):
                    knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1).fit(
                        X_tr_sel, y_tr
                    )
                    acc = knn.score(X_v_sel, y_v)
            except Exception as e:
                print(f"W: kNN fitness error: {e}")
                acc = 0.0
        self.all_accuracies.append(acc)
        if acc > self.best_accuracy:
            self.best_accuracy = acc
            self.best_accuracy_pos = (pos > 0.5).astype(float)
        err = 1.0 - acc
        feat_ratio = num_selected / self.dim if self.dim > 0 else 0
        return (
            Config.FITNESS_ERROR_WEIGHT * err
            + (1 - Config.FITNESS_ERROR_WEIGHT) * feat_ratio
        )

    def _singer_chaos_map_init(self):
        if self.dim == 0:
            return np.empty((self.n_salps, 0))
        pop = np.zeros((self.n_salps, self.dim))
        pop[0, :] = np.random.rand(self.dim) * 0.99 + 0.005
        mu = 1.07
        for i in range(1, self.n_salps):
            xp = pop[i - 1, :]
            pop[i, :] = mu * (
                7.86 * xp - 23.31 * (xp**2) + 28.75 * (xp**3) - 13.302875 * (xp**4)
            )
            pop[i, :] = np.clip(pop[i, :], 0.001, 0.999)
        return pop

    def _local_search(self, best_pos_binary, X_tr, y_tr, X_v, y_v):
        if self.dim == 0:
            return best_pos_binary
        current_fit = self._fitness(best_pos_binary, X_tr, y_tr, X_v, y_v)
        trial_pos_binary = best_pos_binary.copy()
        rand_idx = np.random.randint(0, self.dim)
        trial_pos_binary[rand_idx] = 1.0 - trial_pos_binary[rand_idx]
        trial_fit = self._fitness(trial_pos_binary, X_tr, y_tr, X_v, y_v)
        return trial_pos_binary if trial_fit < current_fit else best_pos_binary

    def optimize(self, X_train, y_train, X_val, y_val):
        if self.dim == 0:
            return np.array([]), 1.0, 0.0, [], []
        salp_pos_cont = self._singer_chaos_map_init()
        salp_pos_binary = (salp_pos_cont > 0.5).astype(float)
        food_pos_binary = np.zeros(self.dim)
        food_fit = float("inf")
        history = []
        self.all_accuracies = []
        self.best_accuracy = 0.0
        self.best_accuracy_pos = np.zeros(self.dim)
        for i in range(self.n_salps):
            fit = self._fitness(salp_pos_binary[i, :], X_train, y_train, X_val, y_val)
            if fit < food_fit:
                food_fit = fit
                food_pos_binary = salp_pos_binary[i, :].copy()
        if self.best_accuracy == 0.0 and np.sum(food_pos_binary) > 0:
            self.best_accuracy_pos = (
                food_pos_binary.copy()
            )  # Initial best if no accuracy improvement yet
        with tqdm(
            range(self.max_iter),
            desc="  > DSSA Optimization",
            ncols=100,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}",
            file=sys.stdout,
        ) as pbar:
            for it in pbar:
                c1 = 2 * np.exp(-((4 * it / self.max_iter) ** 2))
                for i in range(self.n_salps):
                    if i < self.n_salps / 2:
                        c2, c3 = np.random.rand(self.dim), np.random.rand(self.dim)
                        new_pos_cont = np.where(
                            c3 < 0.5,
                            food_pos_binary + c1 * c2,
                            food_pos_binary - c1 * c2,
                        )
                    else:
                        prev_pos_binary = (salp_pos_cont[i - 1, :] > 0.5).astype(float)
                        current_pos_binary = (salp_pos_cont[i, :] > 0.5).astype(float)
                        new_pos_cont = (current_pos_binary + prev_pos_binary) / 2
                    salp_pos_cont[i, :] = 1 / (1 + np.exp(-10 * (new_pos_cont - 0.5)))
                    salp_pos_cont[i, :] = np.clip(salp_pos_cont[i, :], 0, 1)
                    current_binary_pos = (salp_pos_cont[i, :] > 0.5).astype(float)
                    fit = self._fitness(
                        current_binary_pos, X_train, y_train, X_val, y_val
                    )
                    if fit < food_fit:
                        food_fit = fit
                        food_pos_binary = current_binary_pos.copy()
                food_pos_binary = self._local_search(
                    food_pos_binary, X_train, y_train, X_val, y_val
                )
                food_fit = self._fitness(
                    food_pos_binary, X_train, y_train, X_val, y_val
                )
                history.append(food_fit)
                pbar.set_postfix(
                    best_fit=f"{food_fit:.4f}", best_acc=f"{self.best_accuracy:.4f}"
                )
        return (
            self.best_accuracy_pos,
            food_fit,
            self.best_accuracy,
            history,
            self.all_accuracies,
        )


# ===========================================================================
# 6. SINGLE DATASET PIPELINE
# ===========================================================================
def process_single_dataset(ui, dataset_name, dataset_path, dataset_config):
    start_time = time.time()
    ui.header(f"PIPELINE: {dataset_name}")
    if not os.path.exists(Config.OUTPUT_DIR):
        try:
            os.makedirs(Config.OUTPUT_DIR)
            ui.status(f"Created dir: {Config.OUTPUT_DIR}", "SUCCESS")
        except OSError as e:
            ui.status(f"Error creating dir {Config.OUTPUT_DIR}: {e}", "ERROR")
            return
    ft_cache = os.path.join(Config.OUTPUT_DIR, f"{dataset_name}_features_convnext.pkl")
    model_path = os.path.join(
        Config.OUTPUT_DIR, f"{dataset_name}_final_model_dssa_convnext.pkl"
    )
    plot_path = os.path.join(
        Config.OUTPUT_DIR, f"{dataset_name}_DSSA_convergence_convnext.png"
    )
    report_path = os.path.join(Config.OUTPUT_DIR, f"{dataset_name}_accuracy_report.csv")
    metrics_report_path = os.path.join(
        Config.OUTPUT_DIR, f"{dataset_name}_metrics_report.txt"
    )

    ui.status("PHASE 1: FEATURE EXTRACTION / CACHE CHECK", "INFO")
    features, labels = None, None
    le = None
    phase1_skipped = False
    if os.path.exists(ft_cache):
        ui.status(f"Cache file found: {ft_cache}", "INFO")
        try:
            with open(ft_cache, "rb") as f:
                features_loaded, labels_loaded = pickle.load(f)
            if (
                features_loaded is not None
                and labels_loaded is not None
                and len(features_loaded) == len(labels_loaded)
                and len(features_loaded) > 0
            ):
                features, labels = features_loaded, labels_loaded
                ui.status(f"Loaded {len(features)} features from cache.", "SUCCESS")
                try:
                    le = LabelEncoder().fit(labels)
                    ui.status("LabelEncoder fitted from cache.", "INFO")
                    phase1_skipped = True
                except Exception as e:
                    ui.status(f"Error fitting LE on cache: {e}. Reprocessing.", "WARN")
                    features, labels = None, None
            else:
                raise ValueError("Invalid cache content.")
        except Exception as e:
            ui.status(f"Cache load error ({e}). Reprocessing.", "WARN")
            features, labels = None, None
    else:
        ui.status("No cache file found. Processing from source.", "INFO")

    if not phase1_skipped:
        ui.status("Executing Full Phase 1...", "INFO")
        img_paths, labels_list = load_images_from_single_dataset(
            dataset_path, Config.IMAGE_SIZE, dataset_name
        )
        if not img_paths:
            ui.status(f"No images found for {dataset_name}. Abort.", "ERROR")
            return
        ui.kv_pair("Images Found", len(img_paths))
        ui.kv_pair("Classes Found", len(np.unique(labels_list)))
        min_samp = np.min(np.unique(labels_list, return_counts=True)[1])
        if min_samp < 5:
            ui.status(f"Too few samples (min={min_samp}). Abort.", "ERROR")
            return
        try:
            le = LabelEncoder().fit(labels_list)
            labels_enc = le.transform(labels_list)
            labels = np.array(labels_list)
            ui.status("LabelEncoder fitted.", "INFO")
        except Exception as e:
            ui.status(f"Label encode error Ph1: {e}. Abort.", "ERROR")
            return
        try:
            X_tv_p, _, y_tv_e, _ = train_test_split(
                img_paths,
                labels_enc,
                test_size=Config.TEST_SIZE,
                random_state=Config.RANDOM_STATE,
                stratify=labels_enc,
            )
            X_t_p, X_v_p, y_t_e, y_v_e = train_test_split(
                X_tv_p,
                y_tv_e,
                test_size=0.1,
                random_state=Config.RANDOM_STATE,
                stratify=y_tv_e,
            )
        except ValueError as e:
            ui.status(f"Data split error Ph1: {e}.", "ERROR")
            return

        # --- *** CHANGED: RECEIVE HISTORY *** ---
        ft_extractor, finetune_history = build_and_finetune_model(
            ui, X_t_p, y_t_e, X_v_p, y_v_e, dataset_config["finetune_epochs"]
        )
        if ft_extractor is None:
            ui.status("Feature extractor training failed. Abort.", "ERROR")
            return

        # --- *** NEW CODE: PLOT FINE-TUNING LOSS *** ---
        if (
            finetune_history
            and "loss" in finetune_history
            and "val_loss" in finetune_history
        ):
            try:
                finetune_plot_path = os.path.join(
                    Config.OUTPUT_DIR, f"{dataset_name}_finetune_loss_plot.png"
                )
                plt.figure(figsize=(10, 6))
                plt.plot(finetune_history["loss"], label="Training Loss", marker="o")
                plt.plot(
                    finetune_history["val_loss"], label="Validation Loss", marker="x"
                )
                plt.title(f"{dataset_name} - Fine-Tuning Loss vs. Validation Loss")
                plt.xlabel("Epoch")
                plt.ylabel("Loss")
                plt.legend()
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(finetune_plot_path)
                plt.close()
                ui.status(
                    f"Fine-tuning loss plot saved: {finetune_plot_path}", "SUCCESS"
                )
            except Exception as e:
                ui.status(f"Fine-tuning plot saving error: {e}", "WARN")
        # --- *** END OF NEW CODE *** ---

        ui.wait_for_user("Fine-tuning done. Extract ALL features?")
        ui.status("Extracting all features...", "INFO")
        ext_tfm = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        all_ds = ImageDataset(img_paths, labels_enc, ext_tfm)
        if not all_ds:
            ui.status("Full dataset load failed. Abort.", "ERROR")
            return
        pin_mem = Config.DEVICE == "cuda"
        all_loader = DataLoader(
            all_ds,
            batch_size=Config.FINETUNE_BATCH_SIZE,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
            pin_memory=pin_mem,
            collate_fn=custom_collate,
        )
        ft_list = []
        ft_extractor.eval()
        with torch.no_grad():
            for inputs, _ in tqdm(
                all_loader,
                desc="  > Extracting Features",
                ncols=100,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}",
                file=sys.stdout,
            ):
                if inputs.nelement() == 0:
                    continue
                # --- Small fix: Move inputs to device ---
                inputs = inputs.to(Config.DEVICE)
                # ---
                try:
                    ft_list.append(ft_extractor.extract(inputs).cpu().numpy())
                except Exception as e:
                    ui.status(f"Batch extract error: {e}. Skip.", "WARN")
        if not ft_list:
            ui.status("No features extracted. Abort.", "ERROR")
            return
        try:
            features = np.vstack(ft_list)
        except ValueError as e:
            ui.status(f"Feature stacking error: {e}. Abort.", "ERROR")
            return
        if len(features) != len(img_paths):
            ui.status(
                f"Feature/Image count mismatch ({len(features)} vs {len(img_paths)}).",
                "WARN",
            )
            labels = (
                labels[: len(features)] if len(features) < len(labels) else labels
            )  # Adjust labels if needed
        ui.status(f"Caching {len(features)} features/labels: {ft_cache}", "INFO")
        try:
            with open(ft_cache, "wb") as f:
                pickle.dump((features, labels), f)
            ui.status("Caching successful.", "SUCCESS")
        except Exception as e:
            ui.status(f"Cache save error: {e}", "WARN")

    if (
        features is None
        or labels is None
        or le is None
        or len(features) == 0
        or len(labels) == 0
        or len(features) != len(labels)
    ):
        ui.status(f"Data invalid after Ph1. Abort.", "ERROR")
        return
    prompt_msg = "Cache Load" if phase1_skipped else "Feature Extraction"
    ui.wait_for_user(f"PHASE 1 ({prompt_msg}) complete. Proceed to Phase 2 (DSSA)?")
    ui.status("Starting DSSA... 🚀", "INFO")

    # --- PHASE 2 ---
    ui.status("\nPHASE 2: DSSA FEATURE SELECTION", "INFO")
    try:
        labels_enc = le.transform(labels)
    except Exception as e:
        ui.status(f"Label encode error Ph2: {e}. Abort.", "ERROR")
        return
    min_samp_ph2 = np.min(np.unique(labels_enc, return_counts=True)[1])
    if min_samp_ph2 < 4:
        ui.status(
            f"Too few samples (min={min_samp_ph2}) for DSSA splits. Abort.", "ERROR"
        )
        return
    try:
        X_tv, X_te, y_tv, y_te = train_test_split(
            features,
            labels_enc,
            test_size=Config.TEST_SIZE,
            random_state=Config.RANDOM_STATE,
            stratify=labels_enc,
        )
        X_tr_d, X_v_d, y_tr_d, y_v_d = train_test_split(
            X_tv, y_tv, test_size=0.1, random_state=Config.RANDOM_STATE, stratify=y_tv
        )
    except ValueError as e:
        ui.status(f"DSSA data split error: {e}.", "ERROR")
        return
    if any(len(arr) == 0 for arr in [X_tr_d, X_v_d, X_te, y_tr_d, y_v_d, y_te]):
        ui.status("Data split empty. Abort.", "ERROR")
        return
    scaler = StandardScaler()
    try:
        X_tr_d = scaler.fit_transform(X_tr_d)
        X_v_d = scaler.transform(X_v_d)
        X_te_scaled = scaler.transform(X_te)
        X_tv_scaled = scaler.transform(X_tv)
    except Exception as e:
        ui.status(f"Scaling error: {e}. Abort.", "ERROR")
        return
    num_features = X_tr_d.shape[1]
    if num_features == 0:
        ui.status("No features after Ph1. Abort.", "ERROR")
        return
    dssa = DynamicSalpSwarmAlgorithm(
        n_salps=Config.DSSA_N_SALPS, max_iter=Config.DSSA_MAX_ITER, dim=num_features
    )
    try:
        sel_mask, best_fit, best_val_acc, fit_hist, all_opt_acc = dssa.optimize(
            X_tr_d, y_tr_d, X_v_d, y_v_d
        )
    except Exception as e:
        ui.status(f"DSSA optimize error: {e}", "ERROR")
        traceback.print_exc()
        return
    sel_idx = np.where(sel_mask == 1)[0]
    num_sel = len(sel_idx)
    try:
        # --- *** CHANGED: REMOVED LOCAL IMPORT *** ---
        # import matplotlib.pyplot as plt (already imported at top)
        plt.figure(figsize=(10, 6))
        plt.plot(fit_hist)
        plt.title(f"{dataset_name}-DSSA Convergence")
        plt.xlabel("Iteration")
        plt.ylabel("Best Fitness (kNN Proxy)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        ui.status(f"Plot saved: {plot_path}", "SUCCESS")
    except Exception as e:
        ui.status(f"Plotting error: {e}", "WARN")

    # --- PHASE 3 ---
    ui.wait_for_user(
        f"PHASE 2 complete ({num_sel}/{num_features} feats). Proceed to Phase 3?"
    )
    ui.status("Tuning final model... 🏆", "INFO")
    ui.status("\nPHASE 3: FINAL EVALUATION & HYPERPARAMETER TUNING", "INFO")
    final_acc = 0.0
    avg_opt_acc = np.mean(all_opt_acc) if all_opt_acc else 0.0
    std_opt_acc = np.std(all_opt_acc) if all_opt_acc else 0.0
    reduc_rate = (1.0 - num_sel / num_features) if num_features > 0 else 0.0
    final_model = None
    best_params = {}
    class_report_str = "N/A"
    conf_matrix_str = "N/A"
    y_pred = None
    if num_features == 0:
        ui.status("No features.", "ERROR")
    elif num_sel == 0:
        ui.status("0 features selected.", "WARN")
    else:
        X_tr_fin = X_tv_scaled[:, sel_idx]
        X_te_fin = X_te_scaled[:, sel_idx]
        y_tr_fin = y_tv
        try:
            model_to_tune = None
            param_grid = {}
            if Config.FINAL_CLASSIFIER == "SVM":
                ui.status("Using final classifier: SVM", "INFO")
                model_to_tune = SVC(probability=True, random_state=Config.RANDOM_STATE)
                param_grid = {
                    "C": [0.1, 1, 10, 100],
                    "kernel": ["linear", "rbf", "poly", "sigmoid"],
                    "gamma": ["scale", "auto", 0.1, 1],
                }
            elif Config.FINAL_CLASSIFIER == "RandomForest":
                ui.status("Using final classifier: Random Forest", "INFO")
                model_to_tune = RandomForestClassifier(
                    random_state=Config.RANDOM_STATE, n_jobs=-1
                )
                param_grid = {
                    "n_estimators": [50, 100, 200],
                    "max_depth": [None, 10, 20],
                    "min_samples_split": [2, 5],
                }
            if model_to_tune:
                grid_search = GridSearchCV(
                    model_to_tune,
                    param_grid,
                    cv=3,
                    scoring="accuracy",
                    n_jobs=-1,
                    verbose=1,
                )
                ui.status(
                    f"Running GridSearchCV (cv=3) for {Config.FINAL_CLASSIFIER}...",
                    "INFO",
                )
                grid_search.fit(X_tr_fin, y_tr_fin)
                final_model = grid_search.best_estimator_
                best_params = grid_search.best_params_
                ui.status(f"Best params: {best_params}", "SUCCESS")
                y_pred = final_model.predict(X_te_fin)
                final_acc = accuracy_score(y_te, y_pred)
            else:
                ui.status(f"Unknown classifier: {Config.FINAL_CLASSIFIFvER}", "ERROR")
        except Exception as e:
            ui.status(f"Final model tuning error: {e}", "ERROR")
            traceback.print_exc()
            final_acc = 0.0

    if y_pred is not None:
        try:
            class_report_str = classification_report(
                y_te, y_pred, target_names=le.classes_, digits=4
            )
            conf_matrix = confusion_matrix(y_te, y_pred)
            conf_matrix_df = pd.DataFrame(
                conf_matrix, index=le.classes_, columns=le.classes_
            )
            conf_matrix_str = (
                "Confusion Matrix (Rows: True, Columns: Predicted):\n"
                + conf_matrix_df.to_string()
            )
        except Exception as e:
            ui.status(f"Metrics generation error: {e}", "WARN")
            class_report_str = "Error"
            conf_matrix_str = "Error"

    ui.header(f"FINAL REPORT: {dataset_name}", color=ui.Color.GREEN)
    print(f"\n  {ui.Color.BOLD}Performance Summary{ui.Color.RESET}")
    ui.kv_pair("Final Classifier", Config.FINAL_CLASSIFIER)
    ui.kv_pair("Best Hyperparameters", f"{best_params}")
    ui.kv_pair("Final Test Accuracy", f"{final_acc * 100:.2f}%")
    ui.kv_pair("Best DSSA Acc (Val)", f"{best_val_acc*100:.2f}%")
    ui.kv_pair("Avg DSSA Acc (All)", f"{avg_opt_acc * 100:.2f}%")
    ui.kv_pair("Std Dev DSSA Acc", f"{std_opt_acc:.4f}")
    ui.kv_pair("Original Features", num_features)
    ui.kv_pair("Selected Feats (DSSA)", num_sel)
    ui.kv_pair("Reduction Rate", f"{reduc_rate * 100:.2f}%")
    ui.kv_pair("DSSA Best Fitness", f"{best_fit:.4f}")
    ui.kv_pair("Elapsed Time", f"{time.time() - start_time:.2f}s")
    print("\n(Detailed metrics saved to file)")

    try:
        report_data = {
            "Metric": [
                "Final_Classifier",
                "Best_Params",
                "Final_Test_Accuracy",
                "Best_DSSA_Acc_Val",
                "Avg_DSSA_Acc_All",
                "StdDev_DSSA_Acc",
                "DSSA_Best_Fit",
                "Orig_Feats",
                "Selected_Feats",
                "Reduction_Rate",
                "Elapsed_Secs",
            ],
            "Value": [
                Config.FINAL_CLASSIFIER,
                f"{best_params}",
                final_acc,
                best_val_acc,
                avg_opt_acc,
                std_opt_acc,
                best_fit,
                num_features,
                num_sel,
                reduc_rate * 100,
                time.time() - start_time,
            ],
        }
        pd.DataFrame(report_data).to_csv(report_path, index=False)
        ui.status(f"Summary saved: {report_path}", "SUCCESS")
        with open(metrics_report_path, "w", encoding="utf-8") as f:
            f.write(
                f"REPORT: {dataset_name}\n{'='*50}\n\nSUMMARY\nClassifier: {Config.FINAL_CLASSIFIER}\nBest Params: {best_params}\nAccuracy: {final_acc*100:.2f}%\n\nCLASSIFICATION REPORT\n{class_report_str}\n\nCONFUSION MATRIX\n{conf_matrix_str}\n"
            )
            ui.status(f"Detailed metrics saved: {metrics_report_path}", "SUCCESS")
    except Exception as e:
        ui.status(f"Report saving error: {e}", "WARN")

    if num_sel > 0 and final_model is not None:
        model_pkg = {
            "model": final_model,
            "scaler": scaler,
            "label_encoder": le,
            "selected_features_indices": sel_idx,
            "config_classifier": Config.FINAL_CLASSIFIER,
            "best_params": best_params,
        }
        try:
            with open(model_path, "wb") as f:
                pickle.dump(model_pkg, f)
                ui.status(f"Final model saved: {model_path}", "SUCCESS")
        except Exception as e:
            ui.status(f"Model save error: {e}", "WARN")
    else:
        ui.status("Skipping final model saving.", "WARN")


# ===========================================================================
# 7. MAIN INTERACTIVE LOOP
# ===========================================================================
def main():
    set_seeds(Config.RANDOM_STATE)
    ui = UIManager()
    ui.header("🚀 DSSA FEATURE SELECTION PIPELINE 🚀")
    while True:
        try:
            ui.status(f"Base Directory: {Config.BASE_DATASET_DIR}", "INFO")
            print(f"\n{ui.Color.BOLD}  Select dataset:{ui.Color.RESET}")
            for key, cfg in Config.DATASET_CATALOG.items():
                print(f"    {ui.Color.YELLOW}[{key}]{ui.Color.RESET} {cfg['name']}")
            print(f"    {ui.Color.YELLOW}[q]{ui.Color.RESET} Quit")
            choice = ui.prompt("Enter choice").strip().lower()
            if choice == "q":
                ui.status("Exiting... 👋", "INFO")
                break
            if choice not in Config.DATASET_CATALOG:
                ui.status(f"Invalid choice '{choice}'.", "ERROR")
                continue
            sel_cfg = Config.DATASET_CATALOG[choice]
            full_path = auto_unzip_and_get_path(
                ui, Config.BASE_DATASET_DIR, sel_cfg["zip_name"], sel_cfg["image_path"]
            )
            if full_path:
                process_single_dataset(
                    ui,
                    sel_cfg["name"],
                    full_path,
                    {"finetune_epochs": sel_cfg["finetune_epochs"]},
                )
            else:
                ui.status(f"Skipping {sel_cfg['name']} due to path/zip error.", "WARN")
        except KeyboardInterrupt:
            ui.status("\nInterrupted. Exiting.", "WARN")
            break
        except Exception as e:
            ui.status(f"Unexpected error in main loop: {e}", "ERROR")
            traceback.print_exc()
        cont = False
        while True:
            another = ui.prompt("Process another? (y/n)").strip().lower()
            if another == "y":
                cont = True
                print("-" * 80)
                break
            elif another == "n":
                break
            else:
                ui.status("Invalid input (y/n).", "WARN")
        if not cont:
            ui.status("Mission complete.", "INFO")
            break


if __name__ == "__main__":
    # --- Added safety check for multiprocessing on Windows ---
    # Can prevent freezing issues with DataLoader when num_workers > 0
    if sys.platform == "win32":
        import multiprocessing

        multiprocessing.freeze_support()
    # ---
    main()
