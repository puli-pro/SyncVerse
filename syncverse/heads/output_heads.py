"""
SyncVerse - Output Prediction Heads Implementation

This file contains the final prediction heads of the SyncVerse model:
1. SynchronizationHead: Predicts a frame-level synchronization score.
2. SpeechSynthesisHead: Predicts a Mel-spectrogram frame for audio generation.
3. MultiOutputHead: A wrapper that combines both heads for efficient use.
"""

import torch
import torch.nn as nn

from .config import HeadsConfig

class SynchronizationHead(nn.Module):
    """
    Predicts a synchronization score for each time step.
    The score (0-1) indicates the probability of audio-visual alignment.
    """
    def __init__(self, config: HeadsConfig):
        super().__init__()
        self.config = config
        self.mlp = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
            nn.Sigmoid() # Squeeze output to be a probability between 0 and 1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input features of shape [B, T, D_in]
        Returns:
            torch.Tensor: Sync scores of shape [B, T, 1]
        """
        return self.mlp(x)


class SpeechSynthesisHead(nn.Module):
    """
    Predicts a Mel-spectrogram frame from the fused features.
    The output is used by a vocoder (e.g., HiFi-GAN) to generate audio.
    """
    def __init__(self, config: HeadsConfig):
        super().__init__()
        self.config = config
        self.mlp = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.mel_bins)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input features of shape [B, T, D_in]
        Returns:
            torch.Tensor: Mel-spectrogram frames of shape [B, T, mel_bins]
        """
        return self.mlp(x)


class MultiOutputHead(nn.Module):
    """
    A convenient wrapper module that contains and runs both the
    Synchronization and Speech Synthesis heads on a shared input feature.
    """
    def __init__(self, config: HeadsConfig):
        super().__init__()
        self.config = config
        self.debug = config.debug

        self.sync_head = SynchronizationHead(config)
        self.speech_head = SpeechSynthesisHead(config)

    def _log(self, message: str):
        if self.debug:
            print(f"[MultiOutputHead DEBUG] {message}")

    def forward(self, x: torch.Tensor) -> dict:
        """
        Args:
            x (torch.Tensor): Shared input features of shape [B, T, D_in]
        Returns:
            dict: A dictionary containing the outputs from both heads.
                  {'sync_scores': [B, T, 1], 'mel_spectrogram': [B, T, mel_bins]}
        """
        self._log(f"Input features shape: {x.shape}")

        sync_scores = self.sync_head(x)
        mel_spectrogram = self.speech_head(x)

        self._log(f"Sync scores output shape: {sync_scores.shape}")
        self._log(f"Mel-spectrogram output shape: {mel_spectrogram.shape}")

        return {
            "sync_scores": sync_scores,
            "mel_spectrogram": mel_spectrogram
        }
