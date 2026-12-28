"""
SyncVerse - VisualFeatureExtractor Configuration (Updated)

This file extends the configuration to include parameters for the
VisualFeatureExtractor module, now with an enhanced fusion block.
"""

from dataclasses import dataclass, field
from typing import Tuple, Literal

@dataclass
class ViTConfig:
    """Configuration for the Vision Transformer (ViT) feature extractor."""
    model_name: str = "google/vit-base-patch16-224"
    freeze_pretrained: bool = True
    feature_dim: int = 768

@dataclass
class LandmarkConfig:
    """Configuration for the facial landmark feature extractor."""
    enabled: bool = True
    input_dim: int = 68 * 2
    hidden_dim: int = 256
    feature_dim: int = 128

@dataclass
class OpticalFlowConfig:
    """Configuration for the optical flow feature extractor."""
    enabled: bool = True
    feature_dim: int = 128

@dataclass
class VisualFusionConfig:
    """
    (Updated) Configuration for fusing visual features.
    'attention' method now uses a full transformer layer for robust fusion.
    """
    method: Literal['average', 'concat', 'attention'] = 'attention'
    num_heads: int = 8
    dropout: float = 0.1
    output_dim: int = 768

@dataclass
class VisualEncoderConfig:
    """Main configuration for the VisualFeatureExtractor."""
    vit: ViTConfig = field(default_factory=ViTConfig)
    landmarks: LandmarkConfig = field(default_factory=LandmarkConfig)
    optical_flow: OpticalFlowConfig = field(default_factory=OpticalFlowConfig)
    fusion: VisualFusionConfig = field(default_factory=VisualFusionConfig)

    norm_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    norm_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    img_size: int = 224
    debug: bool = True

