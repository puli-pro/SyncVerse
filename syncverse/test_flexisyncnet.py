"""
SyncVerse - Integration Test for the complete FlexiSyncNet pipeline
"""
import unittest
import torch
from .config import FlexiSyncNetConfig
from .flexisyncnet import FlexiSyncNet

class TestFlexiSyncNet(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        print("\n--- Setting up FlexiSyncNet Integration Test ---")
        # Use a minimal config for faster testing
        cls.config = FlexiSyncNetConfig(debug=True)
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.model = FlexiSyncNet(cls.config).to(cls.device)
        print(f"Testing on device: {cls.device}")

    def test_forward_pass_training(self):
        """Tests the forward pass in training mode (no generation)."""
        print("\n--- Running Test: test_forward_pass_training ---")
        batch_size = 2
        audio_len = 16000 * 5  # 5 seconds
        num_frames = 125  # 5 seconds at 25 fps

        dummy_audio = torch.randn(batch_size, audio_len).to(self.device)
        dummy_video = torch.randn(batch_size, num_frames, 3, 224, 224).to(self.device)

        outputs = self.model(dummy_audio, dummy_video, run_generation=False)

        self.assertIn('sync_scores', outputs)
        self.assertIn('generated_mel_spectrogram', outputs)
        self.assertNotIn('generated_waveform', outputs) # Should not exist in training mode

        # Check shapes (seq_len depends on model architecture)
        self.assertEqual(outputs['sync_scores'].shape[-1], 1)
        self.assertEqual(outputs['generated_mel_spectrogram'].shape[-1], 80)
        
        # Check sync score range
        self.assertTrue((outputs['sync_scores'] >= 0).all())
        self.assertTrue((outputs['sync_scores'] <= 1).all())
        
        print("Training forward pass test successful.")

    def test_forward_pass_inference(self):
        """Tests the forward pass in inference mode (with generation)."""
        print("\n--- Running Test: test_forward_pass_inference ---")
        batch_size = 1
        audio_len = 16000 * 2  # 2 seconds
        num_frames = 50  # 2 seconds at 25 fps

        dummy_audio = torch.randn(batch_size, audio_len).to(self.device)
        dummy_video = torch.randn(batch_size, num_frames, 3, 224, 224).to(self.device)

        with torch.no_grad():
            outputs = self.model(dummy_audio, dummy_video, run_generation=True)

        self.assertIn('sync_scores', outputs)
        self.assertIn('generated_mel_spectrogram', outputs)
        self.assertIn('generated_waveform', outputs)
        self.assertIn('lip_synced_frames', outputs)

        # Check shapes
        self.assertEqual(outputs['generated_waveform'].shape[0], batch_size)
        self.assertEqual(outputs['lip_synced_frames'].shape, dummy_video.shape)
        
        print("Inference forward pass test successful.")

if __name__ == "__main__":
    unittest.main()

