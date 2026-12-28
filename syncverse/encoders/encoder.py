"""
SyncVerse - HybridSpeechEncoder Implementation

This file contains the core implementation of the HybridSpeechEncoder, a module
designed to extract and fuse robust audio features from multiple sources:
1. Mel Spectrograms: Capturing spectral information.
2. HuBERT: Capturing phonetic and semantic information.
3. Wav2Vec 2.0: Capturing contextual and multilingual information.

The module is designed to be modular, configurable, and research-grade, with
key features including temporal alignment of features and a Transformer-based
fusion mechanism.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from transformers import HubertModel, Wav2Vec2Model
from typing import Tuple, Dict

# Assuming the config is in the same directory or accessible via PYTHONPATH
from .config import HybridEncoderConfig

class MelSpecExtractor(nn.Module):
    """
    A simple wrapper around torchaudio's MelSpectrogram transform.
    """
    def __init__(self, config: HybridEncoderConfig):
        super().__init__()
        self.config = config.mel_spec
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.config.sample_rate,
            n_fft=self.config.n_fft,
            win_length=self.config.win_length,
            hop_length=self.config.hop_length,
            n_mels=self.config.n_mels,
            f_min=self.config.f_min,
            f_max=self.config.f_max,
            power=self.config.power,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform (torch.Tensor): Input audio waveform of shape [B, T_audio].
        Returns:
            torch.Tensor: Mel spectrogram of shape [B, n_mels, T_mel].
        """
        # MelSpectrogram expects [B, T_audio]
        mel = self.mel_spectrogram(waveform)
        # Convert to log scale for stability
        mel = torch.log(torch.clamp(mel, min=1e-5))
        return mel

class TemporalAligner:
    """
    A utility class to align the temporal dimensions of multiple feature tensors.
    The primary feature (e.g., from HuBERT) is used as the reference length.
    """
    @staticmethod
    def align(
        features: Dict[str, torch.Tensor],
        reference_key: str = "hubert",
        mode: str = "bilinear"
    ) -> Dict[str, torch.Tensor]:
        """
        Aligns all features in the dictionary to the sequence length of the reference feature.

        Args:
            features (Dict[str, torch.Tensor]): A dictionary of features.
                Expected shapes are [B, D, T] or [B, T, D].
                The function handles both by transposing if necessary.
            reference_key (str): The key in the dictionary corresponding to the
                reference feature tensor.
            mode (str): The algorithm for interpolation, e.g., 'linear', 'bilinear'.

        Returns:
            Dict[str, torch.Tensor]: The dictionary with temporally aligned features.
        """
        if reference_key not in features:
            raise ValueError(f"Reference key '{reference_key}' not found in features dictionary.")

        ref_feature = features[reference_key]
        # Assuming shape is [B, T, D], we need the time dimension T
        ref_len = ref_feature.shape[1]
        aligned_features = {}

        for key, feature in features.items():
            if key == reference_key:
                aligned_features[key] = feature
                continue

            # We expect features to be [B, T, D]. For alignment, we interpolate
            # along the time dimension (T). nn.functional.interpolate expects
            # [B, D, T], so we need to transpose.
            is_transposed = False
            if feature.shape[1] != ref_feature.shape[1] and feature.dim() == 3:
                # Assuming [B, T, D], transpose to [B, D, T] for interpolation
                feature_to_align = feature.transpose(1, 2)
                is_transposed = True
            else:
                # Already [B, D, T] or dimensions match
                feature_to_align = feature

            aligned_feat = F.interpolate(
                feature_to_align,
                size=ref_len,
                mode=mode,
                align_corners=False if mode != 'linear' else None
            )

            # Transpose back if we changed it
            if is_transposed:
                aligned_features[key] = aligned_feat.transpose(1, 2)
            else:
                aligned_features[key] = aligned_feat

        return aligned_features


class HybridSpeechEncoder(nn.Module):
    """
    The main HybridSpeechEncoder module. It orchestrates feature extraction,
    temporal alignment, and fusion.
    """
    def __init__(self, config: HybridEncoderConfig):
        super().__init__()
        self.config = config
        self.debug = self.config.debug

        # 1. Feature Extraction Submodules
        self.mel_extractor = MelSpecExtractor(config)

        self.hubert = HubertModel.from_pretrained(config.pretrained_models.hubert_model_name)
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(config.pretrained_models.wav2vec2_model_name)

        if self.config.pretrained_models.freeze_pretrained:
            for param in self.hubert.parameters():
                param.requires_grad = False
            for param in self.wav2vec2.parameters():
                param.requires_grad = False
            self.hubert.eval()
            self.wav2vec2.eval()

        # 2. Temporal Alignment Utility
        self.aligner = TemporalAligner()

        # 3. Fusion Module
        # Calculate input dimension for the fusion transformer
        mel_dim = self.config.mel_spec.n_mels
        hubert_dim = self.hubert.config.hidden_size
        wav2vec2_dim = self.wav2vec2.config.hidden_size
        fusion_input_dim = mel_dim + hubert_dim + wav2vec2_dim
        self.config.fusion.input_dim = fusion_input_dim

        self.fusion_projector = nn.Linear(fusion_input_dim, self.config.fusion.output_dim)

        transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.fusion.output_dim,
            nhead=self.config.fusion.num_heads,
            dim_feedforward=self.config.fusion.feedforward_dim,
            dropout=self.config.fusion.dropout,
            activation=self.config.fusion.activation,
            batch_first=True,
        )
        self.fusion_transformer = nn.TransformerEncoder(
            encoder_layer=transformer_encoder_layer,
            num_layers=self.config.fusion.num_layers,
        )

    def _log(self, message):
        """Helper for conditional debug printing."""
        if self.debug:
            print(f"[HybridSpeechEncoder DEBUG] {message}")

    def forward(self, waveform: torch.Tensor, padding_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass for the HybridSpeechEncoder.

        Args:
            waveform (torch.Tensor): Raw audio waveform, shape [B, T_audio].
            padding_mask (torch.Tensor, optional): Mask for padded audio sequences. Shape [B, T_audio].

        Returns:
            torch.Tensor: Fused audio features of shape [B, T_fused, D_out].
        """
        self._log(f"Initial waveform shape: {waveform.shape}")

        # --- Stage 1: Parallel Feature Extraction ---
        with torch.no_grad() if self.config.pretrained_models.freeze_pretrained else torch.enable_grad():
            hubert_out = self.hubert(
                waveform,
                attention_mask=padding_mask,
                output_hidden_states=self.config.pretrained_models.output_hidden_states
            )
            wav2vec2_out = self.wav2vec2(
                waveform,
                attention_mask=padding_mask,
                output_hidden_states=self.config.pretrained_models.output_hidden_states
            )

        # Extract specific layer (default is last hidden state)
        hubert_features = hubert_out.hidden_states[self.config.pretrained_models.hubert_output_layer]
        wav2vec2_features = wav2vec2_out.hidden_states[self.config.pretrained_models.wav2vec2_output_layer]

        # Extract Mel spectrograms
        # Note: Mel extractor operates on unpadded length if possible, but here we process the whole batch
        mel_spec_features = self.mel_extractor(waveform) # Shape [B, n_mels, T_mel]

        self._log(f"Extracted HuBERT features shape: {hubert_features.shape}") # [B, T_hubert, D]
        self._log(f"Extracted Wav2Vec2 features shape: {wav2vec2_features.shape}") # [B, T_w2v2, D]
        self._log(f"Extracted Mel Spectrogram shape: {mel_spec_features.shape}") # [B, D_mel, T_mel]

        # --- Stage 2: Temporal Alignment ---
        # The reference for alignment is HuBERT's output sequence length.
        # Transpose Mel-spec from [B, D, T] to [B, T, D] for consistency.
        mel_spec_features = mel_spec_features.transpose(1, 2)

        features_to_align = {
            "mel": mel_spec_features,
            "hubert": hubert_features,
            "wav2vec2": wav2vec2_features
        }
        
        aligned_features = self.aligner.align(features_to_align, reference_key="hubert")

        self._log(f"Aligned Mel shape: {aligned_features['mel'].shape}")
        self._log(f"Aligned HuBERT shape: {aligned_features['hubert'].shape}")
        self._log(f"Aligned Wav2Vec2 shape: {aligned_features['wav2vec2'].shape}")


        # --- Stage 3: Feature Concatenation & Fusion ---
        # Concatenate along the feature dimension (D)
        concatenated_features = torch.cat([
            aligned_features['mel'],
            aligned_features['hubert'],
            aligned_features['wav2vec2']
        ], dim=-1)
        self._log(f"Concatenated features shape: {concatenated_features.shape}")
        self._log(f"Expected fusion input dim: {self.config.fusion.input_dim}, Actual: {concatenated_features.shape[-1]}")

        # Project to the model's working dimension
        projected_features = self.fusion_projector(concatenated_features)
        self._log(f"Projected features shape: {projected_features.shape}")

        # Pass through the fusion transformer
        fused_features = self.fusion_transformer(projected_features)
        self._log(f"Final fused features shape: {fused_features.shape}")

        return fused_features
