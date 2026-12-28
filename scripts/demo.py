"""
SyncVerse - Demo Script

This script demonstrates how to use a trained FlexiSyncNet model to generate
a lip-synced video from a single audio and video file.
"""
import torch
import torchaudio
import cv2
import numpy as np
import argparse
import os

from syncverse.config import FlexiSyncNetConfig
from syncverse.flexisyncnet import FlexiSyncNet
from syncverse.utils.video_utils import save_video_from_frames

def load_video_frames(video_path: str, num_frames: int = None, image_size=(224, 224)):
    """Loads video frames from a file."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, image_size)
        frames.append(frame)
    cap.release()
    
    frames = np.stack(frames)
    if num_frames:
        frames = frames[:num_frames]
        
    return torch.FloatTensor(frames).permute(0, 3, 1, 2) / 255.0

def main(args):
    print("--- Running SyncVerse Demo ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Model
    config = FlexiSyncNetConfig()
    model = FlexiSyncNet(config).to(device)
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Loaded model from {args.checkpoint_path}")

    # 2. Load Inputs
    waveform, sample_rate = torchaudio.load(args.input_audio)
    if sample_rate != 16000:
        resampler = torchaudio.transforms.Resample(sample_rate, 16000)
        waveform = resampler(waveform)
    
    video_frames = load_video_frames(args.input_video)

    # 3. Prepare inputs for batch processing
    audio_input = waveform.unsqueeze(0).to(device)
    video_input = video_frames.unsqueeze(0).to(device) # [B, T, C, H, W] -> needs [B,T,C,H,W]
    video_input = video_input.permute(0, 1, 2, 3, 4) # This is likely needed if frames are C,H,W

    # 4. Run Inference
    print("Running model inference...")
    with torch.no_grad():
        outputs = model(audio_input, video_input, run_generation=True)

    # 5. Save Output
    print(f"Saving output video to {args.output_path}...")
    output_frames = (outputs['lip_synced_frames'].squeeze(0).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    output_audio = outputs['generated_waveform'].squeeze(0).cpu()

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    save_video_from_frames(
        args.output_path,
        output_frames,
        output_audio,
        fps=25 # Assuming 25 FPS
    )
    print("--- Demo Finished Successfully ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SyncVerse Demo")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to the model checkpoint.")
    parser.add_argument("--input_audio", type=str, required=True, help="Path to the input audio file (.wav).")
    parser.add_argument("--input_video", type=str, required=True, help="Path to the input video file (.mp4).")
    parser.add_argument("--output_path", type=str, default="results/demo_output.mp4", help="Path to save the output video.")
    args = parser.parse_args()
    main(args)
