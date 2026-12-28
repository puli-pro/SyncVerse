"""
SyncVerse - Unit Test for HybridSpeechEncoder

This file contains unit tests to verify the functionality of the
HybridSpeechEncoder, particularly focusing on:
- Correct temporal alignment of multi-source audio features.
- The final output shape of the fused features.
"""
import unittest
import torch
from .config import HybridEncoderConfig
from .encoder import HybridSpeechEncoder, TemporalAligner

class TestTemporalAligner(unittest.TestCase):
    """Tests the TemporalAligner utility."""

    def test_alignment(self):
        print("\n--- Running Test: test_alignment ---")
        batch_size, dim = 2, 64
        ref_len, other_len = 100, 80

        features = {
            "ref": torch.randn(batch_size, ref_len, dim),
            "other": torch.randn(batch_size, other_len, dim)
        }
        
        aligner = TemporalAligner()
        aligned = aligner.align(features, reference_key="ref")

        self.assertEqual(aligned["ref"].shape[1], ref_len)
        self.assertEqual(aligned["other"].shape[1], ref_len)
        self.assertEqual(aligned["other"].shape[0], batch_size)
        self.assertEqual(aligned["other"].shape[2], dim)
        print("TemporalAligner test passed.")

class TestHybridSpeechEncoder(unittest.TestCase):
    """Tests the full HybridSpeechEncoder module."""

    @classmethod
    def setUpClass(cls):
        """Set up the model and config once for all tests."""
        print("\n--- Setting up HybridSpeechEncoder for testing ---")
        cls.config = HybridEncoderConfig(debug=True)
        # Reduce model size for faster testing if needed
        cls.config.fusion.num_layers = 1
        cls.config.fusion.num_heads = 2
        
        cls.model = HybridSpeechEncoder(cls.config)
        # Check for GPU availability
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.model.to(cls.device)
        print(f"Testing on device: {cls.device}")

    def test_forward_pass(self):
        """Tests a single forward pass with dummy data."""
        print("\n--- Running Test: test_forward_pass ---")
        batch_size = 2
        # 3 seconds of audio at 16kHz
        audio_len = 16000 * 3
        
        # Dummy audio waveform
        dummy_waveform = torch.randn(batch_size, audio_len).to(self.device)
        
        # Run forward pass
        output_features = self.model(dummy_waveform)

        # 1. Check output shape
        self.assertEqual(output_features.dim(), 3)
        self.assertEqual(output_features.shape[0], batch_size)
        self.assertEqual(output_features.shape[2], self.config.fusion.output_dim)

        # 2. Check sequence length (should match HuBERT's output)
        # HuBERT's stride is 320, so seq_len is roughly audio_len / 320
        expected_seq_len = audio_len // 320
        self.assertAlmostEqual(output_features.shape[1], expected_seq_len, delta=1)
        
        print(f"Forward pass test passed. Output shape: {output_features.shape}")

    def test_forward_with_padding(self):
        """Tests forward pass with a padding mask."""
        print("\n--- Running Test: test_forward_with_padding ---")
        batch_size = 2
        max_audio_len = 16000 * 4
        
        # Create waveforms of different lengths
        wav1 = torch.randn(1, 16000 * 2)
        wav2 = torch.randn(1, max_audio_len)

        # Pad the shorter one
        padded_wav1 = F.pad(wav1, (0, max_audio_len - wav1.shape[1]))
        
        batch_waveform = torch.cat([padded_wav1, wav2], dim=0).to(self.device)

        # Create padding mask (1 for valid tokens, 0 for padding)
        mask = torch.ones_like(batch_waveform).to(self.device)
        mask[0, wav1.shape[1]:] = 0

        # Run forward pass
        output_features = self.model(batch_waveform, padding_mask=mask)
        
        self.assertEqual(output_features.shape[0], batch_size)
        self.assertEqual(output_features.shape[2], self.config.fusion.output_dim)
        print("Forward pass with padding test passed.")


if __name__ == "__main__":
    unittest.main()
