Performance Metrics for SyncVerse Evaluation
To provide a comprehensive evaluation of the SyncVerse framework, we will measure performance across three key dimensions: Audio-Visual Synchronization, Video Quality, and Audio Quality.

1. Audio-Visual Synchronization Metrics
These metrics quantify how accurately the lip movements are aligned with the generated speech.

Lip-Sync Error - Confidence (LSE-C): We use a pre-trained, frozen SyncNet model as an expert evaluator. LSE-C measures the confidence score of this expert on our generated videos. A higher confidence score indicates better synchronization. This is a widely accepted metric in the field.

Lip-Sync Error - Distance (LSE-D): This measures the Euclidean distance between the audio and video embeddings produced by the SyncNet expert. A lower distance signifies better and more tightly coupled synchronization.

Sync Accuracy: This is the frame-wise accuracy calculated from our own model's SynchronizationHead output. It measures the model's internal confidence. We report this on a held-out test set. A higher accuracy is better.

2. Video Quality Metrics
These metrics evaluate the visual fidelity and realism of the generated lip-synced videos compared to the ground truth.

Peak Signal-to-Noise Ratio (PSNR): Measures the pixel-wise reconstruction quality of the generated frames, particularly the mouth region. A higher PSNR is better.

Structural Similarity Index (SSIM): A perceptual metric that measures the similarity in structure, luminance, and contrast between the generated and ground truth video frames. An SSIM score closer to 1.0 is better.

Fréchet Inception Distance (FID): Measures the realism of the generated faces by comparing the distribution of deep features from a pre-trained InceptionV3 network. A lower FID score indicates that the generated faces are more realistic and closer to the distribution of real faces.

Identity Preservation (Cosine Similarity): We use a pre-trained face recognition model (e.g., ArcFace) to extract identity embeddings from both the original and generated frames. A high cosine similarity between these embeddings ensures that the speaker's identity is preserved. A score closer to 1.0 is better.

Lip Landmarks Distance (L-LD): Measures the Euclidean distance between facial landmarks on the lips of the generated video and the ground truth. A lower distance indicates more accurate lip shapes.

3. Audio Quality Metrics
These metrics evaluate the quality of the speech synthesized by the Vocoder module.

Mel-Cepstral Distortion (MCD): Measures the spectral distance between the generated Mel-spectrogram and the ground truth. A lower MCD indicates that the generated audio is spectrally closer to the original.

Mean Opinion Score (MOS): A subjective evaluation where human listeners rate the naturalness and quality of the synthesized audio on a scale of 1 to 5. This is the gold standard for evaluating speech synthesis quality. A higher MOS is better.

Word Error Rate (WER): Measures the accuracy of the spoken content by transcribing the generated audio with an ASR model and comparing it to the ground truth text. A lower WER is better.