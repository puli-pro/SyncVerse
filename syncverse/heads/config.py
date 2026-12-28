"""
SyncVerse - Configuration for Output Prediction Heads
"""
from dataclasses import dataclass, field

@dataclass
class HeadsConfig:
    """Configuration for the Synchronization and Speech Synthesis Heads."""
    # The feature dimension of the input from the Recurrent Transformer
    input_dim: int = 512
    # The hidden dimension within the MLP of each head
    hidden_dim: int = 256
    # Dropout rate for regularization
    dropout: float = 0.1
    # The number of bins for the output Mel-spectrogram
    mel_bins: int = 80
    debug: bool = True
