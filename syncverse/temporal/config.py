"""
SyncVerse - Configuration for Temporal Modeling Modules

This file defines the configurations for the Enhanced Temporal Pyramid Network (TPN)
and the Recurrent Transformer Encoder.
"""
from dataclasses import dataclass, field
from typing import List

@dataclass
class TPNConfig:
    """Configuration for the Enhanced Temporal Pyramid Network."""
    input_dim: int = 512
    output_dim: int = 512
    # Kernel sizes for the parallel convolutional blocks
    kernel_sizes: List[int] = field(default_factory=lambda: [3, 5, 7])
    # Number of convolutional layers within each parallel block
    depth: int = 3
    dropout: float = 0.1

@dataclass
class RecurrentTransformerConfig:
    """Configuration for the Recurrent Transformer Encoder."""
    input_dim: int = 512
    output_dim: int = 512
    num_layers: int = 6
    num_heads: int = 8
    feedforward_dim: int = 2048
    dropout: float = 0.1
    # Max sequence length for positional encoding
    max_seq_len: int = 5000

@dataclass
class TemporalConfig:
    """Main configuration for the temporal processing pipeline."""
    tpn: TPNConfig = field(default_factory=TPNConfig)
    transformer: RecurrentTransformerConfig = field(default_factory=RecurrentTransformerConfig)
    debug: bool = True
