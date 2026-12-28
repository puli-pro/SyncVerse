SyncVerse: Dataset Preparation Guide
This guide provides instructions for setting up the wav2lip-preprocessed dataset for use with the SyncVerse framework.

1. Download the Dataset
The dataset is available on Kaggle: Wav2Lip-Preprocessed. You will need a Kaggle account to download it. You can use the Kaggle API for easier downloading.

# Install kaggle api
pip install kaggle

# Configure your Kaggle credentials
# Go to your Kaggle Account page, create a new API token, and place kaggle.json in ~/.kaggle/
mkdir -p ~/.kaggle
mv /path/to/your/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Download the dataset
kaggle datasets download -d yinxj24/wav2lippreprocessed -p data/

2. Folder Structure
After downloading and unzipping, your data/ directory should look like this. The SyncVerseDataset class expects this structure.

SyncVerse/
└── data/
    └── wav2lip_preprocessed/
        ├── train/
        │   ├── 00001.mp4
        │   ├── 00001.wav
        │   ├── 00002.mp4
        │   └── 00002.wav
        └── val/
            ├── 00001.mp4
            ├── 00001.wav
            ├── 00002.mp4
            └── 00002.wav

3. Platform-Specific Setup
Google Colab
Upload the zipped dataset to your Google Drive, preferably in a datasets folder.

Mount your Google Drive in the Colab notebook:

from google.colab import drive
drive.mount('/content/drive')

Unzip the dataset within Colab's local storage for faster access:

!unzip /content/drive/MyDrive/datasets/wav2lippreprocessed.zip -d /content/data/

In your config file, set data_root to /content/data/wav2lip_preprocessed.

Kaggle Notebooks
Create a new Kaggle Notebook.

Click "+ Add Data" and search for the wav2lip-preprocessed dataset. Add it to your notebook.

The dataset will be available at the path /kaggle/input/wav2lippreprocessed/.

In your config file, set data_root to /kaggle/input/wav2lippreprocessed/wav2lip-preprocessed.

Local Environment
Simply follow the download and structure steps above. Set the data_root in your config file to the absolute or relative path to the wav2lip_preprocessed directory.