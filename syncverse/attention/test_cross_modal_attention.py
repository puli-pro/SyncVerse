"""
SyncVerse - Unit Test for CrossModalAttention

This test verifies that the module correctly processes and fuses dummy
audio and visual feature tensors, paying special attention to the
temporal alignment and final output shape.
"""
import unittest
import torch

from .config import CrossModalAttentionConfig
from .cross_modal_attention import CrossModalAttention

class TestCrossModalAttention(unittest.TestCase):
    """Tests the full CrossModalAttention module."""

    @classmethod
    def setUpClass(cls):
        print("\n--- Setting up CrossModalAttention for testing ---")
        cls.config = CrossModalAttentionConfig(debug=True)
        cls.model = CrossModalAttention(cls.config)
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.model.to(cls.device)
        print(f"Testing on device: {cls.device}")

    def test_forward_pass(self):
        """Tests a forward pass with differing sequence lengths."""
        print("\n--- Running Test: test_forward_pass ---")
        batch_size = 4
        
        # Audio features: e.g., 100 Hz from Wav2Lip-style processing (2 sec)
        t_audio = 200
        # Visual features: e.g., 25 FPS video (2 sec)
        t_visual = 50

        dummy_audio = torch.randn(
            batch_size, t_audio, self.config.audio_dim
        ).to(self.device)
        dummy_visual = torch.randn(
            batch_size, t_visual, self.config.visual_dim
        ).to(self.device)

        # Run forward pass
        output_features = self.model(dummy_audio, dummy_visual)

        # 1. Check output shape
        self.assertEqual(output_features.dim(), 3)
        self.assertEqual(output_features.shape[0], batch_size)
        # Output sequence length should match the VISUAL query
        self.assertEqual(output_features.shape[1], t_visual)
        # Output feature dimension should match the model's internal dimension
        self.assertEqual(output_features.shape[2], self.config.d_model)

        print(f"Forward pass test passed. Output shape: {output_features.shape}")

    def test_with_padding_mask(self):
        """Tests forward pass with a padding mask."""
        print("\n--- Running Test: test_with_padding_mask ---")
        batch_size = 2
        t_audio, t_visual = 150, 40
        
        dummy_audio = torch.randn(batch_size, t_audio, self.config.audio_dim).to(self.device)
        dummy_visual = torch.randn(batch_size, t_visual, self.config.visual_dim).to(self.device)
        
        # Create a mask where the second item in the batch is padded
        mask = torch.ones(batch_size, t_audio, device=self.device, dtype=torch.bool)
        mask[1, 100:] = False # The last 50 steps are padding

        output = self.model(dummy_audio, dummy_visual, audio_padding_mask=mask)
        
        self.assertEqual(output.shape, (batch_size, t_visual, self.config.d_model))
        # Ensure no NaNs or Infs
        self.assertTrue(torch.all(torch.isfinite(output)))
        
        print("Forward pass with padding mask test passed.")

if __name__ == "__main__":
    unittest.main()
