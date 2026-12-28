"""
SyncVerse - Cross-Modal Attention Configuration
"""
from dataclasses import dataclass

@dataclass
class CrossModalAttentionConfig:
    """Configuration for the Cross-Modal Attention module."""
    # Dimension of the input audio features
    audio_dim: int = 768
    # Dimension of the input visual features
    visual_dim: int = 768
    # The internal model dimension for attention
    d_model: int = 512
    num_heads: int = 8
    num_layers: int = 2 # Number of cross-attention blocks
    feedforward_dim: int = 2048
    dropout: float = 0.1
    debug: bool = True
