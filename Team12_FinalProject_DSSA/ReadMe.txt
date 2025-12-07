🚀 Hybrid Feature Selection & Classification Pipeline 🚀
This project provides an interactive, modular pipeline for image classification. It uses a PyTorch ConvNeXt model for deep feature extraction and the Dynamic Salp Swarm Algorithm (DSSA) to intelligently select the best features for a high-performance SVM classifier.
This pipeline is designed to be user-friendly, with automatic .zip file extraction, a menu-based interface, and interactive stop-points to review progress.

✨ Features
Deep Learning Feature Extraction: Uses a fine-tuned PyTorch ConvNeXt model.
Hybrid Feature Selection: Employs the DSSA to find the optimal feature subset.
Automatic Unzipping: Automatically finds and extracts your dataset .zip files on the first run.
Interactive Menu: A simple menu to select which dataset to process (e.g., press [1], [2], [3]).
Interactive Pauses: Pauses after each major phase (fine-tuning, feature selection) for you to review the output.
Feature Caching: Saves extracted features to a .pkl file to make all future runs on that dataset nearly instant.

🐍 Prerequisites
Before you run the script, you must have Python and the required libraries installed:

torch & torchvision 
scikit-learn 
pandas 
numpy 
opencv-python 
tqdm 
Pillow 
matplotlib 

You can install them using pip:
Bash
pip install torch torchvision scikit-learn pandas numpy opencv-python-headless tqdm Pillow matplotlib
Split:
Train : Validation : Test = 64 : 16 : 20

🪄  Datasets 

UCMerced_LandUse 
Link : https://www.kaggle.com/datasets/abdulhasibuddin/uc-merced-land-use-dataset
X-Ray Bone Fracture
Link : https://data.mendeley.com/datasets/8d9kn57pdj/1
Medical Waste 4.0
Link : https://zenodo.org/records/7643417

🚀 How to Run the Pipeline
Follow these steps to run the program successfully.

Step 1: Set Your Base Dataset Directory (IMPORTANT!)
Before you run the script, you must tell it where your .zip dataset files are located. This is especially important if you are running this on a new computer or a different operating system (like Linux or macOS).
Open the script (Final_Model.py).
Go to Section 2: CONFIGURATION.
Find the class Config: block.
Edit the BASE_DATASET_DIR variable to match your folder's path.

Examples:
Windows: Use an r string (r"...") to handle backslashes.

Python
BASE_DATASET_DIR = r"D:\My_New_Projects\ZIP datasets" (Example)
Linux or macOS: Use forward slashes.

Python

BASE_DATASET_DIR = "/home/username/projects/zip_datasets" (Example)
Current Directory: If your .zip files are in the same folder as the script, you can use:

Python

BASE_DATASET_DIR = "."
Step 2: Run the Script
Run the script from your terminal:

Bash

python Final_Model.py
Step 3: Follow the Interactive Menu
The script will first display the directory it's using:

[i] Base Directory: .
It will then show the dataset menu:

  Select dataset:
    [1] Medical_Waste_4.0
    [2] XRay_Fracture_Comprehensive
    [3] UC_Merced
    [q] Quit

 > Enter choice:
Enter your choice (e.g., 1) and press [Enter].

First Run: The script will find the matching .zip file (e.g., Medical Waste 4.0.zip), extract it, and run the full pipeline.
Subsequent Runs: If you pick the same dataset, the script will find the cached .pkl file and skip directly to Phase 2.
Interactive Pauses: The script will pause and ask you to "Press [Enter] to continue..." after major phases, allowing you to review the output.

Step 4: Review the Final Report
After Phase 3, a Performance Summary is printed to the console. The script will then ask if you want to process another dataset.

 > Process another? (y/n):
y: Returns you to the main menu.

n: Exits the program.

🛠️ Adding a New Dataset
Place your new dataset's .zip file into your BASE_DATASET_DIR.
Open the script and go to Config.DATASET_CATALOG.
Add a new entry to the dictionary with a unique menu number.
Example: Adding a new CatsVsDogs.zip dataset.
Zip File: CatsVsDogs.zip
Unzips to: CatsVsDogs\Train (this folder contains the cats and dogs sub-folders)

You would add the following entry to DATASET_CATALOG:

Python

    DATASET_CATALOG = {
        "1": { ... },
        "2": { ... },
        "3": { ... },
        
        # VVVV ADD YOUR NEW DATASET HERE VVVV
        "4": {
            "name": "Cats_vs_Dogs",
            "zip_name": "CatsVsDogs.zip",
            "image_path": r"CatsVsDogs\Train",
        }
    }
name: A unique name for output files (like .pkl and .png).
zip_name: The exact file name of the .zip file.
image_path: The relative path from BASE_DATASET_DIR to the unzipped folder that contains the class sub-folders (e.g., cats, dogs).

📁 Required Dataset Structure
The script is designed to find .zip files in your BASE_DATASET_DIR. The image_path in the config tells the script where to find the class folders after it unzips the file.

STARTING FOLDER (Your BASE_DATASET_DIR)
C:\Group Project\ZIP datasets\
│
├── Medical Waste 4.0.zip
├── X-ray Bone Fracture Dataset Comprehensive.zip
└── archive.zip
AFTER RUNNING (Auto-Unzipped Structure)
The script automatically creates this structure. The image_path you define must point to the marked folders.

C:\Group Project\ZIP datasets\
│
├── Medical Waste 4.0.zip
├── X-ray Bone Fracture Dataset Comprehensive.zip
├── archive.zip
│
│
├── Medical Waste 4.0\              <-- (image_path: r"Medical Waste 4.0")
│   │
│   ├── [Class_Folder_1]\
│   │     ├── image_001.jpg
│   │     └── ...
│   │
│   └── [Class_Folder_2]\
│         ├── image_003.jpg
│         └── ...
│
│
├── UCMerced_LandUse\
│   └── UCMerced_LandUse\
│       └── Images\                  <-- (image_path: r"UCMerced_LandUse...")
│           │
│           ├── [Class_Folder_A]\
│           │     ├── image_A1.tif
│           │     └── ...
│           │
│           └── [Class_Folder_B]\
│                 ├── image_B1.tif
│                 └── ...
│
│
└── X-ray Bone Fracture Dataset ...\
     └── Bone -Fracture\
         └── Bone Fracture\
             └── Augmented\           <-- (image_path: r"X-ray Bone ...\Augmented")
                 │
                 ├── [Class_Folder_X]\
                 │     ├── image_X1.jpg
         _       │     └── ...
                 │
                 └── [Class_Folder_Y]\
                       ├── image_Y1.jpg
                       └── ...