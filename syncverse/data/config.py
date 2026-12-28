"""
SyncVerse - Data Loading & Preprocessing Configuration

This file defines the configuration for the data pipeline using Python's
dataclasses. This provides a structured and type-safe way to manage all
parameters related to audio processing, video processing, and dataset paths.
"""

from dataclasses import dataclass, field
from typing import Tuple

@dataclass
class AudioConfig:
    """Configuration for audio processing."""
    sample_rate: int = 16000
    n_mels: int = 80
    n_fft: int = 800
    win_length: int = 800
    hop_length: int = 160 # Results in 100 Hz frame rate for mels
    f_min: int = 55
    f_max: int = 7600
    # Optional pre-emphasis filter
    preemphasis: float = 0.97

@dataclass
class VideoConfig:
    """Configuration for video processing."""
    fps: int = 25
    img_size: Tuple[int, int] = (224, 224)
    # Mean and std for torchvision normalization (ViT/ImageNet compatible)
    norm_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    norm_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    # Face detection padding (top, bottom, left, right)
    face_padding: Tuple[int, int, int, int] = (10, 10, 10, 10)


@dataclass
class DataConfig:
    """Main configuration for the dataset and dataloader."""
    # Path to the root of the wav2lip-preprocessed dataset
    dataset_root: str = "path/to/wav2lip-preprocessed"
    # File containing the list of training/validation samples
    filelist_path_train: str = "filelists/train.txt"
    filelist_path_val: "str" = "filelists/val.txt"

    # Set to True to cache preprocessed items to disk for faster loading
    use_cache: bool = True
    cache_dir: str = "cache"

    # Whether to load optional data
    load_waveform: bool = True
    load_landmarks: bool = False # Set to True to enable landmark extraction

    # Dataloader settings
    batch_size: int = 16
    num_workers: int = 4

    # Debugging
    debug: bool = True # Master switch for debug logs

    # Component configs
    audio: AudioConfig = field(default_factory=AudioConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
