"""
SyncVerse - Evaluation Script

This script loads a trained model checkpoint and runs evaluation on a test set,
computing and reporting all the key metrics.

Example Usage:
python -m syncverse.evaluation.run_eval \
    --checkpoint_path /path/to/checkpoints/best_model.pth \
    --data_root /path/to/test_data
"""
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import numpy as np

# Import project modules
from ..config import FlexiSyncNetConfig
from ..flexisyncnet import FlexiSyncNet
from ..data.dataset import SyncVerseDataset
from ..data.config import DataPipelineConfig
from .metrics import compute_sync_accuracy, compute_mel_loss, compute_inference_performance

def run_evaluation(checkpoint_path: str, data_root: str):
    print("--- Starting SyncVerse Evaluation ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Load Model ---
    config = FlexiSyncNetConfig(debug=False)
    model = FlexiSyncNet(config).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Loaded model from {checkpoint_path} (epoch {checkpoint.get('epoch', 'N/A')})")

    # --- Load Data ---
    data_config = DataPipelineConfig()
    test_dataset = SyncVerseDataset(root=data_root, split='test', config=data_config)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, 
                             num_workers=4, collate_fn=test_dataset.collate_fn)

    # --- Initialize Metrics ---
    all_sync_scores = []
    total_l1_loss = 0
    total_l2_loss = 0
    
    progress_bar = tqdm(test_loader, desc="Evaluating")
    
    # --- Evaluation Loop ---
    with torch.no_grad():
        for batch in progress_bar:
            audio_waveform = batch['audio_waveform'].to(device)
            video_frames = batch['video_frames'].to(device)
            gt_mel_spec = batch['mel_spec'].to(device)

            outputs = model(audio_waveform, video_frames)
            
            all_sync_scores.append(outputs['sync_scores'].cpu())
            
            l1, l2 = compute_mel_loss(
                outputs['generated_mel_spectrogram'], gt_mel_spec
            )
            total_l1_loss += l1
            total_l2_loss += l2

    # --- Report Metrics ---
    print("\n--- Evaluation Results ---")
    # Sync Accuracy
    avg_sync_accuracy = compute_sync_accuracy(torch.cat(all_sync_scores))
    print(f"Sync Accuracy (>0.5): {avg_sync_accuracy:.2f}%")
    
    # Mel Loss
    avg_l1_loss = total_l1_loss / len(test_loader)
    avg_l2_loss = total_l2_loss / len(test_loader)
    print(f"Average Mel L1 Loss: {avg_l1_loss:.4f}")
    print(f"Average Mel L2 Loss: {avg_l2_loss:.4f}")
    
    # --- Performance Metrics ---
    print("\n--- Performance Test ---")
    sample_audio = torch.randn(1, 16000 * 5).to(device) # 5 seconds
    sample_video = torch.randn(1, 125, 3, 224, 224).to(device) # 5 seconds @ 25fps
    
    avg_time, rtf = compute_inference_performance(model, sample_audio, sample_video)
    print(f"Average Inference Time: {avg_time:.2f} ms")
    print(f"Real-Time Factor (RTF): {rtf:.4f} (lower is better)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SyncVerse Evaluation")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to the model checkpoint.")
    parser.add_argument("--data_root", type=str, required=True, help="Path to the root of the test dataset.")
    args = parser.parse_args()
    
    run_evaluation(args.checkpoint_path, args.data_root)
