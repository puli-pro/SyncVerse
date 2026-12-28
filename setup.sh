#!/bin/bash
echo "--- Setting up SyncVerse Environment ---"

# 1. Create a Python virtual environment
if [ ! -d "venv" ]; then
    echo "Creating Python virtual environment..."
    python3 -m venv venv
else
    echo "Virtual environment 'venv' already exists."
fi

# 2. Activate the environment
source venv/bin/activate
echo "Virtual environment activated."

# 3. Install dependencies from requirements.txt
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# 4. Download dlib shape predictor
SHAPE_PREDICTOR="shape_predictor_68_face_landmarks.dat"
if [ ! -f "$SHAPE_PREDICTOR" ]; then
    echo "Downloading dlib shape predictor..."
    wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
    bzip2 -d shape_predictor_68_face_landmarks.dat.bz2
    echo "Download complete. Please update the path to '$SHAPE_PREDICTOR' in your config files."
else
    echo "dlib shape predictor already exists."
fi

echo "--- Setup Complete ---"
echo "To activate the environment, run: source venv/bin/activate"
