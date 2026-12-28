"""
SyncVerse - Master Configuration

This file defines the master dataclass that aggregates all the individual
module configurations into a single, unified object. This makes managing
the entire FlexiSyncNet architecture straightforward.
"""
from dataclasses import dataclass, field
from .encoders.config import HybridEncoderConfig, VisualEncoderConfig
from .attention.config import CrossModalAttentionConfig
from .temporal.config import TemporalConfig
from .heads.config import HeadsConfig

@dataclass
class FlexiSyncNetConfig:
    """Master configuration for the entire FlexiSyncNet model."""
    hybrid_encoder: HybridEncoderConfig = field(default_factory=HybridEncoderConfig)
    visual_encoder: VisualEncoderConfig = field(default_factory=VisualEncoderConfig)
    attention: CrossModalAttentionConfig = field(default_factory=CrossModalAttentionConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    heads: HeadsConfig = field(default_factory=HeadsConfig)
    debug: bool = False

