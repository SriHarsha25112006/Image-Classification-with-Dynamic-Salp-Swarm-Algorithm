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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")


# ===========================================================================
# 2. CONFIGURATION
# ===========================================================================
class Config:
    # --- Set to current directory ---
    BASE_DATASET_DIR = "./ZIP datasets"

    # --- Default epoch setting ---
    FINETUNE_EPOCHS_DEFAULT = 8

    # --- FIXED: Corrected paths and UC_Merced nested_zip removed ---
    DATASET_CATALOG = {
        "1": {
            "name": "Medical_Waste_4.0",
            "zip_name": "Medical Waste 4.0.zip",
            "image_path": r"Medical Waste 4.0",
        },
        "2": {
            "name": "XRay_Fracture_Comprehensive",
            "zip_name": "X-ray Bone Fracture Dataset Comprehensive Imaging for Fracture Classification and Medical Research.zip",
            "nested_zip": "Bone -Fracture.zip",
            "image_path": r"Bone Fracture\Augmented",
        },
        "3": {
            "name": "UC_Merced",
            "zip_name": "archive.zip",
            # "nested_zip": "UCMerced_LandUse.zip", # <-- REMOVED
            "image_path": r"UCMerced_LandUse\UCMerced_LandUse\Images",
        },
    }
    IMAGE_SIZE = (256, 256)
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    FINETUNE_BATCH_SIZE = 32
    NUM_WORKERS = 8
    L2_REG_FACTOR = 0.001
    EARLY_STOPPING_PATIENCE = 2

    OUTPUT_DIR = "project_output_basemodel"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ===========================================================================
# 3. UI MANAGER CLASS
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
# 4. HELPER: DATASET UNZIP & PATH (FIXED)
# ===========================================================================
def auto_unzip_and_get_path(ui, base_dir, zip_name, image_path, nested_zip=None):
    """
    Handles finding, unzipping (outer and nested), and returning the
    path to the image dataset.
    """
    outer_zip_path = os.path.join(base_dir, zip_name)

    if not os.path.exists(outer_zip_path):
        ui.status(f"Outer ZIP NOT found: {outer_zip_path}", "ERROR")
        return None

    outer_extract_dir_name = os.path.splitext(zip_name)[0]
    outer_extract_path = os.path.join(base_dir, outer_extract_dir_name)

    if nested_zip:
        target_image_path = os.path.join(outer_extract_path, image_path)
        inner_zip_path = os.path.join(outer_extract_path, nested_zip)
    else:
        target_image_path = os.path.join(base_dir, image_path)

    if os.path.exists(target_image_path):
        ui.status(f"Dataset already extracted: {target_image_path}", "INFO")
        return target_image_path

    outer_target = outer_extract_path if nested_zip else target_image_path

    if not os.path.exists(outer_target):
        try:
            extract_path = os.path.abspath(base_dir)
            if sys.platform == "win32":
                extract_path = "\\\\?\\" + extract_path

            ui.status(f"Extracting outer ZIP: {outer_zip_path}...", "INFO")
            ui.status("This might take a moment...", "INFO")
            with zipfile.ZipFile(outer_zip_path, "r") as zip_ref:
                zip_ref.extractall(extract_path)
            ui.status("Outer ZIP extraction complete.", "SUCCESS")
        except Exception as e:
            ui.status(f"Outer ZIP extraction failed: {e}", "ERROR")
            return None

    if nested_zip:
        ui.status(f"Nested ZIP detected: {nested_zip}", "INFO")
        if not os.path.exists(inner_zip_path):
            inner_zip_path_fallback = os.path.join(base_dir, nested_zip)
            if not os.path.exists(inner_zip_path_fallback):
                ui.status(
                    f"Inner ZIP NOT found at {inner_zip_path} or {inner_zip_path_fallback}",
                    "ERROR",
                )
                return None
            else:
                inner_zip_path = inner_zip_path_fallback

        try:
            inner_extract_path = os.path.abspath(outer_extract_path)
            if sys.platform == "win32":
                inner_extract_path = "\\\\?\\" + inner_extract_path

            ui.status(f"Extracting inner ZIP: {inner_zip_path}...", "INFO")
            with zipfile.ZipFile(inner_zip_path, "r") as zip_ref:
                zip_ref.extractall(inner_extract_path)
            ui.status("Inner ZIP extraction complete.", "SUCCESS")
        except Exception as e:
            ui.status(f"Inner ZIP extraction failed: {e}", "ERROR")
            return None

    if os.path.exists(target_image_path):
        return target_image_path
    else:
        ui.status(
            f"Final dataset path not found after extraction: {target_image_path}",
            "ERROR",
        )
        return None


# ===========================================================================
# 5. DATASET & MODEL CLASSES (ImageDataset FIXED)
# ===========================================================================


class ImageDataset(Dataset):
    """Loads images for PyTorch."""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths, self.labels, self.transform = image_paths, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # --- START FIX: Handle Windows MAX_PATH (260-char) limit ---
        file_path = self.image_paths[idx]
        try:
            if sys.platform == "win32":
                file_path = "\\\\?\\" + os.path.abspath(file_path)
            # --- END FIX ---

            n = np.fromfile(file_path, dtype=np.uint8)
            img = cv2.imdecode(n, cv2.IMREAD_COLOR)
            if img is None:
                raise IOError("cv2.imdecode returned None")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, Config.IMAGE_SIZE)
            image = Image.fromarray(img)
            if self.transform:
                image = self.transform(image)
            return image, torch.tensor(self.labels[idx], dtype=torch.long)
        except Exception as e:
            # Use the original, shorter path for the error message
            print(f"W: Img load error {self.image_paths[idx]}: {e}. Ret zeros.")
            return torch.zeros(
                (3, Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1])
            ), torch.tensor(self.labels[idx], dtype=torch.long)


class ConvNeXtClassifier(nn.Module):
    """ConvNeXt model, modified to act as a full classifier."""

    def __init__(self, num_classes):
        super().__init__()
        convnext = models.convnext_tiny(
            weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        )
        self.features = convnext.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # This is the classifier head
        self.classifier_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes),  # Final classification layer
        )

        # Freeze all layers first
        for p in self.features.parameters():
            p.requires_grad = False

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.classifier_head(x)
        return x


def train_model(
    ui, model, train_loader, val_loader, criterion, optimizer, epochs, device
):
    """Trains/validates model with early stopping."""
    best_val_loss = float("inf")
    patience_counter = 0
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best_model_state = None
    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        train_pbar = tqdm(
            train_loader,
            desc=f"  Epoch {epoch + 1}/{epochs} [Train]",
            bar_format="{l_bar}{bar:20}{r_bar}",
            colour="green",
            file=sys.stdout,
        )
        for inputs, labels in train_pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            if torch.count_nonzero(inputs) == 0:
                continue
            optimizer.zero_grad()
            outputs = model(inputs)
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
                inputs, labels = inputs.to(device), labels.to(device)
                if torch.count_nonzero(inputs) == 0:
                    continue
                outputs = model(inputs)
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

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= Config.EARLY_STOPPING_PATIENCE:
                ui.status(f"Early stopping at epoch {epoch + 1}.", "WARN")
                break
    if best_model_state:
        ui.status(
            f"Loading best weights (epoch {np.argmin(history['val_loss']) + 1}).",
            "INFO",
        )
        model.load_state_dict(best_model_state)
    else:
        ui.status("No improvement. Using final weights.", "WARN")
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
                    image_paths.append(ip)
                    labels.append(cn)
            except Exception as e:
                print(f"W: Error processing {ip}: {e}. Skip item.")
                continue
    return image_paths, labels


def build_and_train_classifier(ui, X_train_paths, y_train_enc, X_val_paths, y_val_enc):
    """Builds and fine-tunes the ConvNeXt model."""
    epochs = Config.FINETUNE_EPOCHS_DEFAULT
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
        return None, None
    pin = Config.DEVICE == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=Config.FINETUNE_BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=Config.FINETUNE_BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=pin,
    )
    num_classes = len(np.unique(np.concatenate((y_train_enc, y_val_enc))))
    if num_classes < 2:
        ui.status(f"Need >= 2 classes, found {num_classes}.", "ERROR")
        return None, None
    model = ConvNeXtClassifier(num_classes).to(Config.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.0001,
        weight_decay=Config.L2_REG_FACTOR,
    )
    ui.status(f"Starting model training (max {epochs} epochs)...", "INFO")
    model, history = train_model(
        ui,
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        epochs,
        Config.DEVICE,
    )
    if not history or not history["val_loss"]:
        ui.status("Model training failed.", "ERROR")
        return None, None
    best_idx = np.argmin(history["val_loss"])
    ui.status("Model training complete using best weights.", "SUCCESS")
    ui.kv_pair("Best Epoch", f"{best_idx + 1}/{len(history['val_loss'])}")
    ui.kv_pair("Best Val Loss", f"{history['val_loss'][best_idx]:.4f}")
    ui.kv_pair("Val Acc (Best Epoch)", f"{history['val_accuracy'][best_idx]*100:.2f}%")
    model.eval()
    return model, history


# --- NEW FUNCTION TO EVALUATE THE MODEL ---
def evaluate_model(ui, model, X_test_paths, y_test_enc, device):
    """Evaluates the trained ConvNeXt model on the test set."""
    ui.status("Starting: Model Evaluation on Test Set", "INFO")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    test_ds = ImageDataset(X_test_paths, y_test_enc, transform)
    pin = device == "cuda"
    test_loader = DataLoader(
        test_ds,
        batch_size=Config.FINETUNE_BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=pin,
    )

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="  > Evaluating", file=sys.stdout):
            inputs, labels = inputs.to(device), labels.to(device)
            if torch.count_nonzero(inputs) == 0:
                continue

            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    if not all_labels:
        ui.status("No valid test data found for evaluation.", "ERROR")
        return 0.0

    test_acc = accuracy_score(all_labels, all_preds)
    return test_acc


def process_single_dataset(ui, dataset_name, dataset_path):
    """Main pipeline for a single dataset (ConvNeXt only)."""
    ui.header(f"Processing Dataset: {dataset_name}")
    start_time = time.time()
    try:
        image_paths, labels = load_images_from_single_dataset(
            dataset_path, Config.IMAGE_SIZE, dataset_name
        )
        if not image_paths:
            ui.status("No images loaded. Aborting.", "ERROR")
            return

        le = LabelEncoder()
        labels_enc = le.fit_transform(labels)
        n_classes = len(le.classes_)
        ui.status(
            f"Loaded {len(image_paths)} images in {n_classes} classes.", "SUCCESS"
        )

        X_train_p, X_test_p, y_train, y_test = train_test_split(
            image_paths,
            labels_enc,
            test_size=Config.TEST_SIZE,
            random_state=Config.RANDOM_STATE,
            stratify=labels_enc,
        )
        X_train_p, X_val_p, y_train, y_val = train_test_split(
            X_train_p,
            y_train,
            test_size=Config.TEST_SIZE,
            random_state=Config.RANDOM_STATE,
            stratify=y_train,
        )

        ui.kv_pair("Train images", len(X_train_p))
        ui.kv_pair("Valid images", len(X_val_p))
        ui.kv_pair("Test images", len(X_test_p))

        # --- Part 1: Train/Finetune Model ---
        ui.status("Starting: Build and Train Classifier", "INFO")
        model, history = build_and_train_classifier(
            ui, X_train_p, y_train, X_val_p, y_val
        )
        if model is None:
            return

        # --- Part 2: Evaluation ---
        test_acc = evaluate_model(ui, model, X_test_p, y_test, Config.DEVICE)

        ui.header(f"Evaluation Results: {dataset_name}")
        best_epoch_idx = np.argmin(history["val_loss"])
        train_acc = history["accuracy"][best_epoch_idx]
        val_acc = history["val_accuracy"][best_epoch_idx]

        ui.kv_pair("Train Accuracy (Best Epoch)", f"{train_acc*100:.2f}%")
        ui.kv_pair("Valid Accuracy (Best Epoch)", f"{val_acc*100:.2f}%")
        ui.kv_pair("Test Accuracy", f"{test_acc*100:.2f}%")

        # --- Part 3: Save Results ---
        os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
        results = {
            "dataset": dataset_name,
            "model_type": "ConvNeXt_Base",
            "finetune_history": history,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "test_acc": test_acc,
            "le_classes": le.classes_,
        }
        f_name = f"results_basemodel_{dataset_name}.pkl"
        with open(os.path.join(Config.OUTPUT_DIR, f_name), "wb") as f:
            pickle.dump(results, f)
        ui.status(f"Saved results to {f_name}", "SUCCESS")

    except Exception as e:
        ui.status(f"FATAL error processing {dataset_name}: {e}", "ERROR")
        traceback.print_exc()

    finally:
        total_time = time.time() - start_time
        ui.status(f"Finished processing {dataset_name} in {total_time:.2f}s.", "INFO")


# ===========================================================================
# 6. MAIN EXECUTION (FIXED)
# ===========================================================================
def main(ui):
    ui.header(f"BASE MODEL: ConvNeXt Pipeline (Device: {Config.DEVICE})")
    os.makedirs(Config.BASE_DATASET_DIR, exist_ok=True)

    while True:
        try:
            print("\nAvailable Datasets:")
            for key, val in Config.DATASET_CATALOG.items():
                print(f"  [{key}] {val['name']}")
            print("  [q] Quit")
            choice = ui.prompt("Select dataset(s) (e.g., '1' or '1,3' or 'all')")
            choice = choice.lower().strip()

            if choice == "q":
                break
            if choice == "all":
                choices = list(Config.DATASET_CATALOG.keys())
            else:
                choices = [c.strip() for c in choice.split(",") if c.strip()]

            if not choices:
                ui.status(f"No valid datasets selected from '{choice}'.", "ERROR")
                continue

            for choice in choices:
                if choice not in Config.DATASET_CATALOG:
                    ui.status(f"Invalid choice '{choice}' skipped.", "WARN")
                    continue

                sel_cfg = Config.DATASET_CATALOG[choice]

                full_path = auto_unzip_and_get_path(
                    ui,
                    Config.BASE_DATASET_DIR,
                    sel_cfg["zip_name"],
                    sel_cfg["image_path"],
                    sel_cfg.get("nested_zip"),
                )

                if full_path:
                    process_single_dataset(
                        ui,
                        sel_cfg["name"],
                        full_path,
                    )
                else:
                    ui.status(
                        f"Skipping {sel_cfg['name']} due to path/zip error.", "WARN"
                    )

                print(f"\n{ui.Color.CYAN}{'=' * 80}{ui.Color.RESET}")

        except KeyboardInterrupt:
            ui.status("\nInterrupted. Exiting.", "WARN")
            break
        except Exception as e:
            ui.status(f"Unexpected error in main loop: {e}", "ERROR")
            traceback.print_exc()

        # --- FIX: Removed 'break' to make the loop continuous ---

    ui.status("Main loop finished. Program exiting.", "INFO")


if __name__ == "__main__":
    ui = UIManager()
    try:
        main(ui)
    except Exception as e:
        ui.status(f"Unhandled exception: {e}", "ERROR")
        traceback.print_exc()
