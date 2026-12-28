"""
SyncVerse - The Complete End-to-End Model Pipeline

This file defines FlexiSyncNet, the main nn.Module that orchestrates all
the individual components of the SyncVerse framework, from feature extraction
to the final output generation.
"""
import torch
import torch.nn as nn
from typing import Dict

# Import all module components and their configs
from .config import FlexiSyncNetConfig
from .encoders.encoder import HybridSpeechEncoder
from .encoders.visual_encoder import VisualFeatureExtractor
from .attention.cross_modal_attention import CrossModalAttention
from .temporal.temporal_modeling import EnhancedTPN, RecurrentTransformerEncoder
from .heads.output_heads import MultiOutputHead
from .vocoder.hifigan_vocoder import HiFiGANVocoder
from .lipsync.lip_sync_generator import LipSyncVideoGenerator

class FlexiSyncNet(nn.Module):
    """
    The main FlexiSyncNet model that integrates all SyncVerse modules.
    """
    def __init__(self, config: FlexiSyncNetConfig):
        super().__init__()
        self.config = config
        if self.config.debug:
            print("--- Initializing FlexiSyncNet ---")

        # 1. Feature Extractors
        self.audio_encoder = HybridSpeechEncoder(config.hybrid_encoder)
        self.visual_encoder = VisualFeatureExtractor(config.visual_encoder)

        # 2. Fusion and Temporal Modeling
        self.cross_modal_attention = CrossModalAttention(config.attention)
        self.enhanced_tpn = EnhancedTPN(config.temporal)
        self.recurrent_transformer = RecurrentTransformerEncoder(config.temporal)

        # 3. Output Prediction Heads
        self.output_heads = MultiOutputHead(config.heads)

        # 4. Final Generation Modules (Inference only)
        # These are placeholders and should be replaced with actual models.
        # They are not part of the training graph.
        self.vocoder = HiFiGANVocoder()
        self.lip_sync_generator = LipSyncVideoGenerator()

    def forward(
        self,
        audio_waveform: torch.Tensor,
        video_frames: torch.Tensor,
        run_generation: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Performs a full forward pass through the SyncVerse pipeline.

        Args:
            audio_waveform (torch.Tensor): Raw audio waveform [B, T_audio].
            video_frames (torch.Tensor): Video frames [B, T_video, C, H, W].
            run_generation (bool): If True, runs the vocoder and lip-sync generator.
                                   Should be False during training.

        Returns:
            Dict[str, torch.Tensor]: A dictionary containing all model outputs.
        """
        if self.config.debug:
            print(f"Initial input shapes: Audio: {audio_waveform.shape}, Video: {video_frames.shape}")

        # --- Core Model (Training & Inference) ---
        # 1. Extract features in parallel
        audio_features = self.audio_encoder(audio_waveform)
        visual_features = self.visual_encoder(video_frames)

        # 2. Fuse features
        fused_features = self.cross_modal_attention(audio_features, visual_features)

        # 3. Model temporal dependencies
        temporal_features = self.enhanced_tpn(fused_features)
        refined_features = self.recurrent_transformer(temporal_features)

        # 4. Predict outputs
        outputs = self.output_heads(refined_features)
        # outputs = {'sync_scores': tensor, 'generated_mel_spectrogram': tensor}

        # --- Generation Stage (Inference Only) ---
        if run_generation:
            if self.config.debug:
                print("--- Running generation stage (inference only) ---")
            
            # Use the generated mel-spectrogram for the vocoder
            generated_waveform = self.vocoder(outputs['generated_mel_spectrogram'])
            outputs['generated_waveform'] = generated_waveform

            # Use the generated waveform and original video for the lip-sync generator
            lip_synced_frames = self.lip_sync_generator(video_frames, generated_waveform)
            outputs['lip_synced_frames'] = lip_synced_frames

        return outputs

