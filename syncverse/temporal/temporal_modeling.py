"""
SyncVerse - Temporal Modeling Pipeline Implementation

This file contains two core modules for temporal processing:
1. EnhancedTPN: Captures multi-scale temporal features using parallel
   1D convolutional blocks with different kernel sizes.
2. RecurrentTransformerEncoder: Models long-range dependencies in the features
   from the TPN using a standard Transformer Encoder architecture, with
   support for stateful/streaming inference.
"""

import torch
import torch.nn as nn
import math
from .config import TemporalConfig

# --- Positional Encoding Helper ---
class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer."""
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.transpose(0, 1)) # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# --- Enhanced TPN Implementation ---
class TPNBlock(nn.Module):
    """A single block of stacked 1D convolutions for the TPN."""
    def __init__(self, in_channels, out_channels, kernel_size, depth, dropout):
        super().__init__()
        layers = []
        for i in range(depth):
            # Maintain sequence length with padding
            padding = (kernel_size - 1) // 2
            layers.append(
                nn.Sequential(
                    nn.Conv1d(in_channels if i == 0 else out_channels, out_channels, kernel_size, padding=padding),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout)
                )
            )
        self.conv_stack = nn.ModuleList(layers)
        # Residual connection projector if dimensions mismatch
        self.residual_proj = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x):
        residual = x
        if self.residual_proj:
            residual = self.residual_proj(x)

        out = x
        for i, layer in enumerate(self.conv_stack):
            out = layer(out)
            # Add residual connection after the first layer
            if i == 0:
                out += residual
        return out


class EnhancedTPN(nn.Module):
    """Enhanced Temporal Pyramid Network."""
    def __init__(self, config: TemporalConfig):
        super().__init__()
        self.config = config.tpn
        self.debug = config.debug

        self.blocks = nn.ModuleList([
            TPNBlock(self.config.input_dim, self.config.input_dim, k, self.config.depth, self.config.dropout)
            for k in self.config.kernel_sizes
        ])

        # Fusion layer to combine outputs from all parallel blocks
        fusion_input_dim = self.config.input_dim * len(self.config.kernel_sizes)
        self.fusion_conv = nn.Conv1d(fusion_input_dim, self.config.output_dim, kernel_size=1)

    def _log(self, message: str):
        if self.debug:
            print(f"[EnhancedTPN DEBUG] {message}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input of shape [B, T, D_in]
        Returns:
            torch.Tensor: Output of shape [B, T, D_out]
        """
        # Conv1D expects [B, D, T], so we permute
        x = x.permute(0, 2, 1)
        self._log(f"Input shape (permuted for Conv1D): {x.shape}")

        # Process through parallel blocks
        block_outputs = [block(x) for block in self.blocks]
        
        # Concatenate along the channel/feature dimension
        concatenated = torch.cat(block_outputs, dim=1)
        self._log(f"Concatenated blocks shape: {concatenated.shape}")

        # Fuse with a 1x1 convolution
        fused = self.fusion_conv(concatenated)
        self._log(f"Fused output shape (before permute): {fused.shape}")

        # Permute back to [B, T, D]
        return fused.permute(0, 2, 1)


# --- Recurrent Transformer Encoder Implementation ---
class RecurrentTransformerEncoder(nn.Module):
    """
    Recurrent Transformer Encoder for modeling long-range dependencies
    with optional support for streaming inference.
    """
    def __init__(self, config: TemporalConfig):
        super().__init__()
        self.config = config.transformer
        self.debug = config.debug

        self.pos_encoder = PositionalEncoding(
            d_model=self.config.input_dim,
            dropout=self.config.dropout,
            max_len=self.config.max_seq_len
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.input_dim,
            nhead=self.config.num_heads,
            dim_feedforward=self.config.feedforward_dim,
            dropout=self.config.dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=self.config.num_layers
        )
        # Optional projection if input and output dimensions differ
        self.output_proj = nn.Linear(self.config.input_dim, self.config.output_dim) \
            if self.config.input_dim != self.config.output_dim else nn.Identity()

    def _log(self, message: str):
        if self.debug:
            print(f"[RecurrentTransformer DEBUG] {message}")

    def forward(self, x: torch.Tensor, memory: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input of shape [B, T, D_in]
            memory (torch.Tensor, optional): Cached state from previous chunks
                                             for streaming. Shape [B, T_mem, D_in].
        Returns:
            torch.Tensor: Output of shape [B, T, D_out]
        """
        self._log(f"Input shape: {x.shape}")
        if memory is not None:
            self._log(f"Memory (cache) shape: {memory.shape}")
            # Prepend memory for streaming inference
            x = torch.cat([memory, x], dim=1)
            self._log(f"Concatenated input shape: {x.shape}")
        
        x = self.pos_encoder(x)
        output = self.transformer_encoder(x)
        
        if memory is not None:
            # For streaming, we only return the output corresponding to the new input
            output = output[:, memory.shape[1]:, :]
            self._log(f"Output shape (sliced for streaming): {output.shape}")
            
        return self.output_proj(output)
