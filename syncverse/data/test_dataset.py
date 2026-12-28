"""
SyncVerse - Unit Test for Data Pipeline

This script verifies that the SyncVerseDataset and its associated preprocessing
and collation functions are working correctly. It loads a few samples,
batches them using a DataLoader, and prints the resulting tensor shapes.
"""

import os
import torch
from torch.utils.data import DataLoader

from .config import DataConfig
from .dataset import SyncVerseDataset, collate_fn

def test_data_pipeline():
    """
    Initializes and tests the data loading and preprocessing pipeline.
    
    NOTE: You must update `dataset_root` in `config.py` to point to your
    local copy of the wav2lip-preprocessed dataset for this test to run.
    You also need the dlib shape predictor model in the root directory.
    """
    print("--- Initializing Data Pipeline Test ---")
    
    config = DataConfig(
        debug=True,
        batch_size=4,
        num_workers=0 # Set to 0 for easier debugging
    )
    
    # --- IMPORTANT ---
    # Update this path to your actual dataset location
    # For example: config.dataset_root = "/path/to/your/datasets/wav2lip-preprocessed"
    if not os.path.exists(config.dataset_root) or "path/to" in config.dataset_root:
        print("\n[ERROR] Please update `dataset_root` in `syncverse/data/config.py`")
        print("        to point to your local `wav2lip-preprocessed` dataset directory.")
        return

    # Check for dlib model
    if not os.path.exists("shape_predictor_68_face_landmarks.dat"):
         print("\n[ERROR] `shape_predictor_68_face_landmarks.dat` not found.")
         print("        Please download it and place it in the project root directory.")
         return

    print(f"Loading dataset from: {config.dataset_root}")
    
    # 1. Initialize Dataset
    try:
        dataset = SyncVerseDataset(config, split='train')
    except FileNotFoundError as e:
        print(f"\n[ERROR] Could not find filelists. Make sure '{config.filelist_path_train}'")
        print(f"        exists relative to your dataset root: {e}")
        return
        
    if len(dataset) == 0:
        print("\n[ERROR] Dataset is empty. Check filelist paths and content.")
        return
        
    print(f"Successfully initialized dataset. Found {len(dataset)} samples.")

    # 2. Initialize DataLoader
    data_loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_fn
    )
    print("Successfully initialized DataLoader.")

    # 3. Fetch and inspect a batch
    print("\n--- Fetching a sample batch ---")
    try:
        batch = next(iter(data_loader))
        print("Successfully fetched one batch of data.")
    except Exception as e:
        print(f"\n[ERROR] Failed to fetch a batch from the DataLoader: {e}")
        print("        This might be due to an error in a single data sample.")
        print("        Try running with `num_workers=0` to get a clearer error message.")
        return

    # 4. Print shapes and verify
    print("\n--- Verifying Batch Tensor Shapes ---")
    print(f"Keys: {batch['keys']}")
    
    mel_spec = batch['mel_spec']
    video_frames = batch['video_frames']
    waveform = batch.get('waveform')

    print(f"Mel Spectrogram shape: {mel_spec.shape}")
    print(f"Video Frames shape:    {video_frames.shape}")
    if waveform is not None:
        print(f"Waveform shape:        {waveform.shape}")

    # Assertions
    assert mel_spec.dim() == 3, "Mel spec should be [B, n_mels, T_mel]"
    assert mel_spec.shape[0] == config.batch_size
    assert mel_spec.shape[1] == config.audio.n_mels

    assert video_frames.dim() == 5, "Video frames should be [B, T_vid, C, H, W]"
    assert video_frames.shape[0] == config.batch_size
    assert video_frames.shape[2] == 3
    assert video_frames.shape[3:] == config.video.img_size

    if waveform is not None:
        assert waveform.dim() == 3, "Waveform should be [B, 1, T_audio]"
        assert waveform.shape[0] == config.batch_size

    # Check temporal alignment (approximately)
    mel_to_video_ratio = (config.audio.sample_rate / config.audio.hop_length) / config.video.fps
    expected_video_len_from_mel = mel_spec.shape[2] / mel_to_video_ratio
    
    print(f"\nMel-to-Video frame ratio is approx: {mel_to_video_ratio:.2f}")
    print(f"Video length from batch: {video_frames.shape[1]}")
    print(f"Expected video length based on mel: {expected_video_len_from_mel:.2f}")
    
    assert abs(video_frames.shape[1] - expected_video_len_from_mel) < 2, \
        "Temporal alignment between audio and video seems off."

    print("\n✅ Data pipeline test completed successfully!")

if __name__ == '__main__':
    test_data_pipeline()
