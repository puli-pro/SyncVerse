"""
SyncVerse - Audio and Video Preprocessing Utilities

This file contains the core functions for processing audio and video data.
These functions are designed to be called by the main Dataset class and
include operations like:
- Loading and resampling audio.
- Extracting Mel spectrograms.
- Detecting and cropping faces from video frames.
- Normalizing and converting data to PyTorch tensors.
"""

import os
import cv2
import dlib
import torch
import numpy as np
import torchaudio
import torchvision.transforms.functional as TF
from PIL import Image
from typing import List, Tuple, Optional

# Initialize the dlib face detector and shape predictor
# You need to download the shape_predictor_68_face_landmarks.dat file
# http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
try:
    if os.path.exists("shape_predictor_68_face_landmarks.dat"):
        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
    else:
        print("[Warning] dlib shape predictor not found. Face detection will be limited.")
        detector, predictor = None, None
except ImportError:
    print("[Warning] dlib is not installed. Face detection will be limited.")
    detector, predictor = None, None

# --- Audio Processing ---

def load_and_resample_audio(audio_path: str, target_sr: int) -> torch.Tensor:
    """Loads an audio file and resamples it to the target sample rate."""
    waveform, sr = torchaudio.load(audio_path)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
    # Convert to mono if it's stereo
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    return waveform

def extract_mel_spectrogram(
    waveform: torch.Tensor,
    sample_rate: int,
    n_mels: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    f_min: int,
    f_max: int,
    preemphasis: float = 0.97
) -> torch.Tensor:
    """Extracts a log Mel spectrogram from a waveform."""
    # Apply pre-emphasis filter
    waveform = torch.cat([waveform[:, :1], waveform[:, 1:] - preemphasis * waveform[:, :-1]], dim=1)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        hop_length=hop_length,
        win_length=win_length,
        f_min=f_min,
        f_max=f_max
    )
    mel_spec = mel_transform(waveform)
    log_mel_spec = torch.log(torch.clamp(mel_spec, min=1e-5))
    return log_mel_spec.squeeze(0) # [n_mels, time_steps]

# --- Video Processing ---

def get_face_bbox(
    image: np.ndarray,
    padding: Tuple[int, int, int, int]
) -> Optional[Tuple[int, int, int, int]]:
    """Detects the largest face and returns its bounding box."""
    if detector is None:
        # Fallback to a simple center crop if dlib is not available
        h, w, _ = image.shape
        return (w//4, h//4, w*3//4, h*3//4)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)
    if not faces:
        return None

    # Find the largest face
    largest_face = max(faces, key=lambda rect: rect.width() * rect.height())
    t_pad, b_pad, l_pad, r_pad = padding
    h, w, _ = image.shape
    
    top = max(0, largest_face.top() - t_pad)
    bottom = min(h, largest_face.bottom() + b_pad)
    left = max(0, largest_face.left() - l_pad)
    right = min(w, largest_face.right() + r_pad)

    return (left, top, right, bottom)


def process_video_frames(
    video_path: str,
    img_size: Tuple[int, int],
    norm_mean: Tuple[float, ...],
    norm_std: Tuple[float, ...],
    face_padding: Tuple[int, ...],
) -> Optional[torch.Tensor]:
    """
    Extracts, crops, resizes, and normalizes frames from a video file.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        return None

    frames = []
    first_frame_bbox = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if first_frame_bbox is None:
            first_frame_bbox = get_face_bbox(frame, face_padding)
            if first_frame_bbox is None:
                print(f"No face detected in the first frame of {video_path}. Skipping.")
                cap.release()
                return None

        left, top, right, bottom = first_frame_bbox
        cropped_frame = frame[top:bottom, left:right]

        # Convert to PIL Image for easier transforms
        pil_img = Image.fromarray(cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2RGB))
        
        # Resize and convert to tensor
        resized_img = TF.resize(pil_img, img_size, interpolation=TF.InterpolationMode.BICUBIC)
        tensor_img = TF.to_tensor(resized_img) # [3, H, W]
        
        # Normalize
        normalized_img = TF.normalize(tensor_img, mean=norm_mean, std=norm_std)
        frames.append(normalized_img)

    cap.release()
    
    if not frames:
        return None

    return torch.stack(frames) # [num_frames, 3, H, W]

# --- Temporal Alignment ---
def align_audio_video(
    mel_spec: torch.Tensor, # [n_mels, T_mel]
    video_frames: torch.Tensor, # [T_vid, 3, H, W]
    fps: int,
    hop_length: int,
    sample_rate: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Aligns the number of video frames to the number of mel spectrogram time steps.
    The ratio should be ~4, since 100 Hz mels / 25 FPS video = 4.
    """
    # Number of mel frames per video frame
    mel_per_video_frame = (sample_rate / hop_length) / fps
    
    # Expected number of video frames based on mel length
    expected_video_frames = int(mel_spec.shape[1] / mel_per_video_frame)
    
    num_video_frames = video_frames.shape[0]

    if num_video_frames > expected_video_frames:
        # Video is longer, truncate it
        video_frames = video_frames[:expected_video_frames]
        num_video_frames = expected_video_frames
    elif num_video_frames < expected_video_frames:
        # Video is shorter, pad the last frame
        diff = expected_video_frames - num_video_frames
        padding = video_frames[-1:].repeat(diff, 1, 1, 1)
        video_frames = torch.cat([video_frames, padding], dim=0)

    # Now, align mel spec length exactly to the video length
    target_mel_len = int(num_video_frames * mel_per_video_frame)
    mel_spec = mel_spec[:, :target_mel_len]

    return mel_spec, video_frames
