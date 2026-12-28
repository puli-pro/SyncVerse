"""
SyncVerse - Training Configuration
"""
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class DataConfig:
    data_root: str = "/kaggle/input/wav2lippreprocessed/wav2lip-preprocessed"
    batch_size: int = 16
    num_workers: int = 2

@dataclass
class OptimizerConfig:
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    scheduler_type: str = "cosine"  # 'cosine' or 'plateau'
    # Cosine scheduler params
    t_max: int = 200
    eta_min: float = 1e-6
    # Plateau scheduler params
    plateau_factor: float = 0.5
    plateau_patience: int = 5

@dataclass
class TrainingConfig:
    # System
    device: str = "cuda"
    seed: int = 42

    # Training loop
    epochs: int = 200
    gradient_clip_val: float = 1.0
    use_mixed_precision: bool = True
    early_stopping_patience: int = 15

    # Paths and logging
    run_name: str = "syncverse_initial_run"
    log_dir: str = "/kaggle/working/logs/"
    checkpoint_dir: str = "/kaggle/working/checkpoints/"
    log_interval: int = 100

    # Data and Optimizer
    data: DataConfig = field(default_factory=DataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    # Resuming
    resume_from_checkpoint: Optional[str] = None