SyncVerse: Ablation Study Plan
This document outlines the ablation studies to be performed to validate the architectural choices of the SyncVerse framework.

Component to Ablate

Alternative Implementation

Hypothesis

Primary Evaluation Metrics

Results Format

HybridSpeechEncoder

Use HuBERT features only. Remove Mel-spectrogram and Wav2Vec2 inputs.

The model will be less robust to noise and out-of-domain speech. Synchronization will degrade slightly.

LSE-C, LSE-D, Sync Accuracy

Table

CrossModalAttention

Replace with simple concatenation followed by a Linear layer. torch.cat([audio, visual], dim=-1)

The model will be less effective at aligning and fusing modalities, leading to a significant drop in sync accuracy.

LSE-C, LSE-D

Table & Bar Plot

EnhancedTPN

Replace with a single block of Conv1D with a fixed kernel size (e.g., 5).

The model will lose its ability to capture multi-scale temporal patterns, making it less robust to varying speech rates and complex movements.

LSE-D, PSNR

Table

RecurrentTransformer

Replace with a standard 2-layer LSTM. Remove the Transformer.

The model will be less effective at capturing long-range dependencies, potentially leading to sync drift in longer videos.

LSE-D over time

Line Plot

VisualFeatureExtractor

Use ViT features only. Remove landmark and optical flow streams.

The model will be more sensitive to head pose variations and occlusions, leading to lower sync scores in challenging videos.

LSE-C on a challenging subset of the test data.

Table

HiFi-GAN (Vocoder)

Replace with the classic Griffin-Lim algorithm for waveform synthesis.

The synthesized audio quality will drop dramatically, resulting in a much lower Mean Opinion Score (MOS).

MOS, MCD

Table

Methodology: For each study, only the specified component will be changed. The model will be retrained for the same number of epochs on the LRS2 dataset. All models will then be evaluated on the same held-out test set using the specified metrics.