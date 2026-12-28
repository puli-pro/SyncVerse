SyncVerse: An Audio-Visual Synchronization and Lip-Sync Framework
SyncVerse is a research framework for deep learning-based audio-visual synchronization and high-fidelity lip-sync video generation. It features a novel architecture that combines robust hybrid feature extractors, multi-scale temporal modeling, and a modular design for state-of-the-art performance.

Key Features
Hybrid Feature Extraction: Combines self-supervised models (HuBERT, Wav2Vec2), spectral features (Mel), and multi-modal visual features (appearance, landmarks, motion) for robustness.

Advanced Temporal Modeling: Utilizes an Enhanced Temporal Pyramid Network (TPN) and a Recurrent Transformer to capture complex temporal dependencies.

End-to-End Pipeline: Ingests raw audio and video, and outputs a synchronized audio waveform, a frame-level sync score, and a lip-synced video.

Modular & Reproducible: Designed for research with clear separation of modules, comprehensive configuration, and a state-of-the-art training pipeline.

🔧 Setup Instructions
1. Clone the Repository
git clone [https://github.com/your-username/SyncVerse.git](https://github.com/your-username/SyncVerse.git)
cd SyncVerse

2. Environment Setup
We provide three ways to set up the environment: pip, conda, or the automated setup.sh script.

Option A: Using setup.sh (Recommended for Linux/macOS)
This script will create a Python virtual environment and install all dependencies.

bash setup.sh
source venv/bin/activate

Option B: Using pip and requirements.txt

python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
pip install -r requirements.txt

Option C: Using conda

conda env create -f environment.yml
conda activate syncverse

3. Additional Dependencies
The dlib library requires cmake to be installed.

Ubuntu: sudo apt-get install build-essential cmake

macOS: brew install cmake

You will also need to download the dlib shape predictor model:

wget [http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2)
bzip2 -d shape_predictor_68_face_landmarks.dat.bz2
# Move shape_predictor_68_face_landmarks.dat to a known location.

Update the path to this file in syncverse/encoders/config.py.

📂 Dataset Preparation
Please see the detailed instructions in docs/DATASET_PREP.md for downloading and structuring the wav2lip-preprocessed dataset.

🚀 How to Run the Pipeline
The entire pipeline is managed via the main training and evaluation scripts. All configurations can be modified in configs/base_config.yaml (you will need to create this from syncverse/training/config.py).

1. Training
To start a new training run from scratch:

python -m syncverse.training.train --config_path /path/to/your/config.yaml

To resume training from a checkpoint:

# First, edit your config file to set the resume_from_checkpoint path
python -m syncverse.training.train --config_path /path/to/your/config.yaml

2. Evaluation
To evaluate a trained model checkpoint on the test set:

python -m syncverse.evaluation.run_eval \
    --checkpoint_path checkpoints/best_model.pth \
    --data_root /path/to/your/dataset

3. Running a Demo
To generate a lip-synced video from a single audio and video file:

python scripts/demo.py \
    --checkpoint_path checkpoints/best_model.pth \
    --input_audio path/to/audio.wav \
    --input_video path/to/video.mp4 \
    --output_path results/output.mp4

🔬 Ablation Testing
The ablation study plan is detailed in docs/ablation_plan.md. To run an ablation test, create a new config file (e.g., in configs/ablation/) that modifies the desired component, and then run the training script with it.

# Example: Train without the TPN module
python -m syncverse.training.train --config_path configs/ablation/no_tpn.yaml

✅ Testing & Validation
To ensure the correctness of the individual modules and the integrated pipeline, run the unit and integration tests.

# Run all tests from the root directory
python -m unittest discover -s syncverse -p "test_*.py"

平台支持 (Platform Support)
Google Colab / Kaggle: See docs/DATASET_PREP.md for mounting data from Google Drive or Kaggle Datasets. Remember to select a GPU runtime.

Local (Linux/macOS/Windows): The setup scripts are designed for Unix-like systems. For Windows, manual setup with pip or conda is recommended. Ensure ffmpeg is installed and available in your system's PATH for video generation.