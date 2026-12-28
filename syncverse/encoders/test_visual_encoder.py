"""
SyncVerse - Unit Test for VisualFeatureExtractor

This test verifies the functionality of the VisualFeatureExtractor module,
ensuring that it can process a batch of dummy video frames and produce
an output tensor of the correct shape.
"""
import unittest
import torch
import os

from .config import VisualEncoderConfig
from .visual_encoder import VisualFeatureExtractor

class TestVisualFeatureExtractor(unittest.TestCase):
    """Tests the full VisualFeatureExtractor module."""

    @classmethod
    def setUpClass(cls):
        """Set up the model and config once for all tests."""
        print("\n--- Setting up VisualFeatureExtractor for testing ---")
        
        # Check for dlib model file
        if not os.path.exists("shape_predictor_68_face_landmarks.dat"):
            raise FileNotFoundError(
                "dlib shape predictor not found. "
                "Download 'shape_predictor_68_face_landmarks.dat' and place it in the root directory."
            )

        cls.config = VisualEncoderConfig(
            debug=True,
            # Let's test with concat fusion
            fusion=dict(method='concat', output_dim=768)
        )
        cls.model = VisualFeatureExtractor(cls.config)
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.model.to(cls.device)
        print(f"Testing on device: {cls.device}")

    def test_forward_pass(self):
        """Tests a single forward pass with a dummy video batch."""
        print("\n--- Running Test: test_forward_pass ---")
        batch_size = 2
        num_frames = 10 # T
        channels, height, width = 3, self.config.img_size, self.config.img_size

        # Create a dummy batch of video frames
        dummy_frames = torch.randn(batch_size, num_frames, channels, height, width).to(self.device)
        
        # Run forward pass
        output_features = self.model(dummy_frames)

        # 1. Check output shape
        self.assertEqual(output_features.dim(), 3)
        self.assertEqual(output_features.shape[0], batch_size)
        self.assertEqual(output_features.shape[1], num_frames)
        self.assertEqual(output_features.shape[2], self.config.fusion.output_dim)

        print(f"Forward pass test passed. Output shape: {output_features.shape}")

    def test_module_disabling(self):
        """Tests that disabling modules works as expected."""
        print("\n--- Running Test: test_module_disabling ---")
        
        # Create a config with landmarks and flow disabled
        config_no_extras = VisualEncoderConfig(
            debug=False,
            landmarks={'enabled': False},
            optical_flow={'enabled': False},
            fusion={'method': 'concat', 'output_dim': 768}
        )
        model_no_extras = VisualFeatureExtractor(config_no_extras).to(self.device)
        
        dummy_frames = torch.randn(2, 5, 3, 224, 224).to(self.device)
        output = model_no_extras(dummy_frames)
        
        # The fusion projector should now take only ViT features as input
        expected_input_dim = config_no_extras.vit.feature_dim
        actual_input_dim = model_no_extras.fusion_module.projector.in_features
        
        self.assertEqual(actual_input_dim, expected_input_dim)
        self.assertEqual(output.shape[-1], config_no_extras.fusion.output_dim)
        print("Module disabling test passed.")


if __name__ == "__main__":
    unittest.main()
