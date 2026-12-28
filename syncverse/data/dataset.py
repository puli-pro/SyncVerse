"""
SyncVerse - PyTorch Dataset and DataLoader Implementation

This file contains the main SyncVerseDataset class which handles loading,
preprocessing, and serving of audio-visual data pairs. It also includes
a custom collate function for batching variable-length sequences.
"""
import os
import torch
import random
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Any

from .config import DataConfig
from . import preprocessing as prep

class SyncVerseDataset(Dataset):
    """
    PyTorch Dataset for loading audio-visual data for the SyncVerse model.
    Assumes the wav2lip-preprocessed dataset structure.
    """
    def __init__(self, config: DataConfig, split: str = 'train'):
        super().__init__()
        self.config = config
        self.debug = config.debug
        self.split = split
        
        filelist_path = config.filelist_path_train if split == 'train' else config.filelist_path_val
        self.filelist = self._load_filelist(os.path.join(config.dataset_root, filelist_path))
        
        if self.config.use_cache:
            os.makedirs(self.config.cache_dir, exist_ok=True)

    def _load_filelist(self, path: str) -> List[str]:
        """Loads the list of data samples."""
        with open(path, 'r') as f:
            return [line.strip() for line in f.readlines()]

    def _log(self, message: str):
        if self.debug:
            print(f"[SyncVerseDataset DEBUG] {message}")

    def __len__(self) -> int:
        return len(self.filelist)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Loads and preprocesses a single audio-visual sample.
        """
        item_key = self.filelist[index]
        cache_path = os.path.join(self.config.cache_dir, f"{item_key.replace('/', '_')}.pt")

        if self.config.use_cache and os.path.exists(cache_path):
            try:
                return torch.load(cache_path)
            except Exception as e:
                self._log(f"Cache loading failed for {item_key}: {e}. Reprocessing.")

        audio_path = os.path.join(self.config.dataset_root, 'wavs', f"{item_key}.wav")
        video_path = os.path.join(self.config.dataset_root, 'videos', f"{item_key}.mp4")

        # --- Audio Processing ---
        waveform = prep.load_and_resample_audio(audio_path, self.config.audio.sample_rate)
        mel_spec = prep.extract_mel_spectrogram(
            waveform,
            sample_rate=self.config.audio.sample_rate,
            n_mels=self.config.audio.n_mels,
            n_fft=self.config.audio.n_fft,
            hop_length=self.config.audio.hop_length,
            win_length=self.config.audio.win_length,
            f_min=self.config.audio.f_min,
            f_max=self.config.audio.f_max,
            preemphasis=self.config.audio.preemphasis
        )
        self._log(f"Item {index} | Initial mel shape: {mel_spec.shape}")

        # --- Video Processing ---
        video_frames = prep.process_video_frames(
            video_path,
            img_size=self.config.video.img_size,
            norm_mean=self.config.video.norm_mean,
            norm_std=self.config.video.norm_std,
            face_padding=self.config.video.face_padding
        )
        if video_frames is None:
            self._log(f"Item {index} | Video processing failed. Loading a random sample instead.")
            return self.__getitem__(random.randint(0, len(self) - 1))
        
        self._log(f"Item {index} | Initial video frames shape: {video_frames.shape}")
        
        # --- Temporal Alignment ---
        aligned_mel, aligned_video = prep.align_audio_video(
            mel_spec,
            video_frames,
            fps=self.config.video.fps,
            hop_length=self.config.audio.hop_length,
            sample_rate=self.config.audio.sample_rate
        )
        self._log(f"Item {index} | Aligned mel shape: {aligned_mel.shape}, Aligned video shape: {aligned_video.shape}")
        
        sample = {
            'key': item_key,
            'mel_spec': aligned_mel,      # [n_mels, T_mel]
            'video_frames': aligned_video # [T_vid, 3, H, W]
        }
        
        if self.config.load_waveform:
            # We need to align waveform as well
            expected_audio_len = aligned_mel.shape[1] * self.config.audio.hop_length
            sample['waveform'] = waveform[:, :expected_audio_len]
        
        if self.config.use_cache:
            torch.save(sample, cache_path)

        return sample

def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function to pad sequences to the same length in a batch.
    """
    # Find max lengths
    max_mel_len = max(item['mel_spec'].shape[1] for item in batch)
    max_video_len = max(item['video_frames'].shape[0] for item in batch)

    # Pad each item
    padded_batch = {'keys': [], 'mel_specs': [], 'video_frames': [], 'waveforms': []}
    
    for item in batch:
        padded_batch['keys'].append(item['key'])
        
        # Pad Mel Spectrogram
        mel = item['mel_spec']
        mel_pad_len = max_mel_len - mel.shape[1]
        padded_mel = torch.nn.functional.pad(mel, (0, mel_pad_len), 'constant', 0.)
        padded_batch['mel_specs'].append(padded_mel)
        
        # Pad Video Frames
        video = item['video_frames']
        video_pad_len = max_video_len - video.shape[0]
        # Padding for video: (0,0,0,0,0,0,0,video_pad_len) -> (C,H,W,T)
        padded_video = torch.nn.functional.pad(video, (0,0,0,0,0,0,0,video_pad_len), 'constant', 0.)
        padded_batch['video_frames'].append(padded_video)

        # Pad Waveform if present
        if 'waveform' in item:
            wav = item['waveform']
            # Target length based on max mel length
            target_wav_len = max_mel_len * item['waveform'].shape[1] // item['mel_spec'].shape[1]
            wav_pad_len = target_wav_len - wav.shape[1]
            padded_wav = torch.nn.functional.pad(wav, (0, wav_pad_len), 'constant', 0.)
            padded_batch['waveforms'].append(padded_wav)

    # Stack into batch tensors
    collated = {
        'keys': padded_batch['keys'],
        'mel_spec': torch.stack(padded_batch['mel_specs']),
        'video_frames': torch.stack(padded_batch['video_frames']),
    }
    if padded_batch['waveforms']:
        collated['waveform'] = torch.stack(padded_batch['waveforms'])
        
    return collated
