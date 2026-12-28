"""
SyncVerse - VisualFeatureExtractor Implementation (Updated)

This module extracts comprehensive visual features from video frames.
The FusionModule has been enhanced to use a full Transformer Encoder layer
for the 'attention' method, providing more powerful, learned fusion of the
appearance, geometry, and motion streams.
"""

import torch
import torch.nn as nn
# ... (rest of the imports like numpy, cv2, dlib, transformers remain the same)
from .config import VisualEncoderConfig
# ... (denormalize_frames, LandmarkExtractor, OpticalFlowExtractor remain the same)

class FusionModule(nn.Module):
    """
    (Updated) Fuses multiple visual feature streams. The 'attention' method
    now uses a Transformer layer for more effective, dynamic weighting.
    """
    def __init__(self, config: VisualEncoderConfig):
        super().__init__()
        self.config = config.fusion
        
        # Calculate the concatenated input dimension
        input_dim = config.vit.feature_dim
        if config.landmarks.enabled:
            input_dim += config.landmarks.feature_dim
        if config.optical_flow.enabled:
            input_dim += config.optical_flow.feature_dim

        self.input_projector = nn.Linear(input_dim, self.config.output_dim)

        if self.config.method == 'attention':
            # Use a full Transformer Encoder layer for self-attention on fused features
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.config.output_dim,
                nhead=self.config.num_heads,
                dropout=self.config.dropout,
                batch_first=True
            )
            self.attention_fusion = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, features: dict) -> torch.Tensor:
        active_features = [v for k, v in features.items() if v is not None]
        concatenated = torch.cat(active_features, dim=-1)

        # Project the concatenated features into the common embedding space
        projected = self.input_projector(concatenated)

        if self.config.method == 'concat':
            return projected # Simple projection after concatenation

        if self.config.method == 'attention':
            # Apply self-attention to the projected features to learn fusion weights
            # This implicitly performs cross-modal attention between the visual modalities
            return self.attention_fusion(projected)

        raise NotImplementedError(f"Fusion method '{self.config.method}' not implemented.")

# ... (The main VisualFeatureExtractor class remains the same as it just uses the updated FusionModule)
# class VisualFeatureExtractor(nn.Module): ...

