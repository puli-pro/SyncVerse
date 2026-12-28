"""
SyncVerse - Video Generation Utility

This script provides a helper function to combine the generated audio waveform
and video frames from the FlexiSyncNet model into a final video file using ffmpeg.
"""
import subprocess
import numpy as np
import cv2
import soundfile as sf
import os
from typing import List

def save_video_from_model_output(
    video_frames: np.ndarray,
    audio_waveform: np.ndarray,
    output_path: str,
    sample_rate: int = 16000,
    fps: int = 25
):
    """
    Saves video frames and an audio waveform to a single video file.

    Args:
        video_frames (np.ndarray): Video frames, shape [T, H, W, C], range [0, 255], BGR format.
        audio_waveform (np.ndarray): Audio waveform, shape [N_samples].
        output_path (str): Path to save the final .mp4 file.
        sample_rate (int): Sample rate of the audio.
        fps (int): Frames per second for the video.
    """
    temp_video_path = "temp_video_only.mp4"
    temp_audio_path = "temp_audio.wav"

    print("--- Starting Video Generation ---")
    # 1. Save video frames to a temporary file
    height, width, _ = video_frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))
    for frame in video_frames:
        video_writer.write(frame)
    video_writer.release()
    print(f"Temporarily saved video to {temp_video_path}")

    # 2. Save audio waveform to a temporary file
    sf.write(temp_audio_path, audio_waveform, sample_rate)
    print(f"Temporarily saved audio to {temp_audio_path}")

    # 3. Combine video and audio using ffmpeg
    command = (
        f"ffmpeg -y -i {temp_video_path} -i {temp_audio_path} "
        f"-c:v copy -c:a aac {output_path}"
    )
    print(f"Running ffmpeg command:\n{command}")
    try:
        subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"Successfully created final video at: {output_path}")
    except subprocess.CalledProcessError as e:
        print("--- FFMPEG ERROR ---")
        print("STDOUT:", e.stdout)
        print("STDERR:", e.stderr)
        print("FFmpeg command failed. Please ensure ffmpeg is installed and in your system's PATH.")
    finally:
        # 4. Clean up temporary files
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)
        print("Cleaned up temporary files.")

# Example Usage (can be run from a separate script)
if __name__ == '__main__':
    # Create dummy data to test the function
    dummy_frames = (np.random.rand(50, 224, 224, 3) * 255).astype(np.uint8)
    dummy_audio = np.random.randn(16000 * 2) # 2 seconds of audio

    save_video_from_model_output(
        video_frames=dummy_frames,
        audio_waveform=dummy_audio,
        output_path="test_output.mp4"
    )
