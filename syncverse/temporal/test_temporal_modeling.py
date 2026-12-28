"""
SyncVerse - Unit Test for Temporal Modeling Modules

This test validates the EnhancedTPN and RecurrentTransformerEncoder, ensuring
they process tensors correctly and maintain the expected shapes, both
individually and when chained together.
"""
import unittest
import torch

from .config import TemporalConfig
from .temporal_modeling import EnhancedTPN, RecurrentTransformerEncoder

class TestTemporalModules(unittest.TestCase):
    """Tests the temporal processing pipeline."""

    @classmethod
    def setUpClass(cls):
        print("\n--- Setting up Temporal Modules for testing ---")
        cls.config = TemporalConfig(debug=True)
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        cls.tpn = EnhancedTPN(cls.config).to(cls.device)
        cls.transformer = RecurrentTransformerEncoder(cls.config).to(cls.device)
        
        print(f"Testing on device: {cls.device}")

    def test_enhanced_tpn(self):
        """Tests the EnhancedTPN module forward pass."""
        print("\n--- Running Test: test_enhanced_tpn ---")
        batch_size = 4
        seq_len = 50
        input_dim = self.config.tpn.input_dim

        dummy_input = torch.randn(batch_size, seq_len, input_dim).to(self.device)
        output = self.tpn(dummy_input)

        self.assertEqual(output.shape, (batch_size, seq_len, self.config.tpn.output_dim))
        print(f"TPN test passed. Output shape: {output.shape}")

    def test_recurrent_transformer(self):
        """Tests the RecurrentTransformerEncoder module forward pass."""
        print("\n--- Running Test: test_recurrent_transformer ---")
        batch_size = 4
        seq_len = 50
        input_dim = self.config.transformer.input_dim

        dummy_input = torch.randn(batch_size, seq_len, input_dim).to(self.device)
        output = self.transformer(dummy_input)

        self.assertEqual(output.shape, (batch_size, seq_len, self.config.transformer.output_dim))
        print(f"Transformer test passed. Output shape: {output.shape}")

    def test_combined_pipeline(self):
        """Tests chaining TPN and Transformer."""
        print("\n--- Running Test: test_combined_pipeline ---")
        batch_size = 2
        seq_len = 60
        input_dim = self.config.tpn.input_dim

        dummy_input = torch.randn(batch_size, seq_len, input_dim).to(self.device)
        tpn_output = self.tpn(dummy_input)
        final_output = self.transformer(tpn_output)

        self.assertEqual(final_output.shape, (batch_size, seq_len, self.config.transformer.output_dim))
        print(f"Combined pipeline test passed. Final output shape: {final_output.shape}")

    def test_transformer_streaming(self):
        """Tests the streaming/recurrent capability of the transformer."""
        print("\n--- Running Test: test_transformer_streaming ---")
        batch_size = 1
        chunk_len = 25
        input_dim = self.config.transformer.input_dim

        # Simulate two consecutive chunks of a stream
        chunk1 = torch.randn(batch_size, chunk_len, input_dim).to(self.device)
        chunk2 = torch.randn(batch_size, chunk_len, input_dim).to(self.device)

        # Process first chunk, keeping the output as memory/state
        output1 = self.transformer(chunk1)
        memory = torch.cat([chunk1], dim=1) # The memory is the input itself for this simple setup

        # Process second chunk using memory from the first
        output2 = self.transformer(chunk2, memory=memory)

        # Compare with processing the whole sequence at once
        full_sequence = torch.cat([chunk1, chunk2], dim=1)
        full_output = self.transformer(full_sequence)
        
        # The output for the second chunk from streaming should be very close
        # to the second half of the output from processing the full sequence.
        # Note: Due to positional encodings and attention context, they won't be identical,
        # but this test structure verifies the mechanics.
        self.assertEqual(output2.shape, (batch_size, chunk_len, self.config.transformer.output_dim))
        self.assertTrue(torch.allclose(output2, full_output[:, chunk_len:, :], atol=1e-5))
        
        print("Transformer streaming test passed.")


if __name__ == "__main__":
    unittest.main()
