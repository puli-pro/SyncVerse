"""
SyncVerse - Cross-Modal Attention Module Implementation

This module fuses audio and visual feature streams using multi-head
cross-attention. It temporally aligns the streams and uses the visual
features as the query to inject audio information, creating a unified
audio-visual representation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CrossModalAttentionConfig

class CrossAttentionLayer(nn.Module):
    """
    A single cross-attention block.
    Visual Query attends to Audio Key/Value.
    """
    def __init__(self, config: CrossModalAttentionConfig):
        super().__init__()
        self.d_model = config.d_model
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, config.feedforward_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.feedforward_dim, self.d_model)
        )
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        padding_mask: torch.Tensor = None
    ):
        # Cross-attention
        attn_output, _ = self.cross_attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=padding_mask
        )
        # Residual connection and normalization
        query = self.norm1(query + self.dropout(attn_output))

        # Feed-forward network
        ffn_output = self.ffn(query)
        # Residual connection and normalization
        output = self.norm2(query + self.dropout(ffn_output))
        return output


class CrossModalAttention(nn.Module):
    """
    Orchestrates the temporal alignment and fusion of audio and visual streams.
    """
    def __init__(self, config: CrossModalAttentionConfig):
        super().__init__()
        self.config = config
        self.debug = config.debug

        # Projectors to map input features to the model dimension
        self.audio_proj = nn.Linear(config.audio_dim, config.d_model)
        self.visual_proj = nn.Linear(config.visual_dim, config.d_model)

        # Stack of cross-attention layers
        self.layers = nn.ModuleList(
            [CrossAttentionLayer(config) for _ in range(config.num_layers)]
        )

    def _log(self, message: str):
        if self.debug:
            print(f"[CrossModalAttention DEBUG] {message}")

    def align_temporal(self, audio_feat: torch.Tensor, visual_feat: torch.Tensor) -> torch.Tensor:
        """Aligns audio sequence length to match the visual sequence length."""
        target_len = visual_feat.shape[1]
        current_len = audio_feat.shape[1]

        if target_len == current_len:
            return audio_feat

        self._log(f"Aligning audio from T={current_len} to T={target_len}")
        # Interpolate expects [B, C, T], so we transpose
        audio_feat = audio_feat.transpose(1, 2)
        aligned_audio = F.interpolate(audio_feat, size=target_len, mode='linear', align_corners=False)
        return aligned_audio.transpose(1, 2)

    def forward(
        self,
        audio_features: torch.Tensor,
        visual_features: torch.Tensor,
        audio_padding_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            audio_features (torch.Tensor): Shape [B, T_audio, D_audio]
            visual_features (torch.Tensor): Shape [B, T_visual, D_visual]
            audio_padding_mask (torch.Tensor): Optional mask for audio. Shape [B, T_audio]
        Returns:
            torch.Tensor: Fused features. Shape [B, T_visual, d_model]
        """
        self._log(f"Input audio: {audio_features.shape}, visual: {visual_features.shape}")

        # 1. Temporal Alignment
        aligned_audio = self.align_temporal(audio_features, visual_features)
        
        # Also align the padding mask if it exists
        if audio_padding_mask is not None:
             # Mask needs to be float for interpolation
            audio_padding_mask = self.align_temporal(
                audio_padding_mask.unsqueeze(-1).float(), visual_features
            ).squeeze(-1).bool()


        # 2. Project features into the common d_model space
        audio_kv = self.audio_proj(aligned_audio)
        visual_q = self.visual_proj(visual_features)
        self._log(f"Projected audio (KV): {audio_kv.shape}, visual (Q): {visual_q.shape}")

        # 3. Pass through Cross-Attention Layers
        fused_output = visual_q
        for layer in self.layers:
            fused_output = layer(
                query=fused_output,
                key_value=audio_kv,
                padding_mask=audio_padding_mask
            )

        self._log(f"Final fused output shape: {fused_output.shape}")
        return fused_output
