"""
SyncVerse - Unit Test for Output Prediction Heads

This test validates the MultiOutputHead, which implicitly tests both the
SynchronizationHead and SpeechSynthesisHead. It ensures that the output
tensors have the correct shapes and that sync scores are in the valid [0, 1] range.
"""
import unittest
import torch

from .config import HeadsConfig
from .output_heads import MultiOutputHead

class TestOutputHeads(unittest.TestCase):
    """Tests the MultiOutputHead module."""

    @classmethod
    def setUpClass(cls):
        print("\n--- Setting up Output Heads for testing ---")
        cls.config = HeadsConfig(debug=True)
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.model = MultiOutputHead(cls.config).to(cls.device)
        print(f"Testing on device: {cls.device}")

    def test_forward_pass_and_shapes(self):
        """Tests a forward pass and validates the output shapes and ranges."""
        print("\n--- Running Test: test_forward_pass_and_shapes ---")
        batch_size = 4
        seq_len = 75
        input_dim = self.config.input_dim

        dummy_input = torch.randn(batch_size, seq_len, input_dim).to(self.device)
        outputs = self.model(dummy_input)

        # 1. Check if the output is a dictionary with the correct keys
        self.assertIsInstance(outputs, dict)
        self.assertIn("sync_scores", outputs)
        self.assertIn("mel_spectrogram", outputs)

        # 2. Check the shape of the synchronization scores
        sync_scores = outputs["sync_scores"]
        self.assertEqual(sync_scores.shape, (batch_size, seq_len, 1))

        # 3. Check the shape of the Mel-spectrogram output
        mel_output = outputs["mel_spectrogram"]
        self.assertEqual(mel_output.shape, (batch_size, seq_len, self.config.mel_bins))

        print("Output shape tests passed.")

        # 4. Check the range of the synchronization scores (should be [0, 1])
        is_in_range = (sync_scores >= 0.0) & (sync_scores <= 1.0)
        self.assertTrue(torch.all(is_in_range).item())

        print("Sync score range test [0, 1] passed.")

if __name__ == "__main__":
    unittest.main()
