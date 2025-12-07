=====================================================================
                 DATASET DOWNLOAD & SETUP INSTRUCTIONS
=====================================================================

This project requires large datasets that exceed GitHub's file size limits. 
Please follow the instructions below to download the required data and 
set up your local environment correctly.

STEP 1: CREATE DIRECTORY
------------------------
Create a new folder named "ZIP datasets" inside the main project directory.
Path: ./ZIP datasets/

STEP 2: DOWNLOAD DATASETS
-------------------------
Download the following three datasets and move the downloaded .zip files 
directly into the "ZIP datasets" folder you just created.

1. Medical-Waste-4.0-Dataset (v0.1)
   - Link: https://zenodo.org/records/7643417
   - Action: Click the "Download" button for the zip file.
   
2. X-ray Bone Fracture Dataset
   - Link: https://data.mendeley.com/datasets/8d9kn57pdj/1
   - Action: Click "Download All" to get the zip file.

3. UC Merced Land Use Dataset
   - Link: https://www.kaggle.com/datasets/abdulhasibuddin/uc-merced-land-use-dataset
   - Action: Click the "Download" button (requires Kaggle account).

STEP 3: FINAL STRUCTURE
-----------------------
Once downloaded, your project folder should look like this:

Project_Folder/
│
├── ZIP datasets/
│   ├── [Medical-Waste-Filename].zip
│   ├── [X-ray-Fracture-Filename].zip
│   └── [UC-Merced-Filename].zip
│
├── project_output/
├── project_output_basemodel/
└── ... (other project files)

=====================================================================