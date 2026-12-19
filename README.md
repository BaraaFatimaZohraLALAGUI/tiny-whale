# tiny-whale
Marine mammal sound classification (tinyML exploration).

- Data: Watkins Marine Mammal Sound Database (`mastercoder1999/wmms-parquet`, Hugging Face), with provided train/test split.
- Preprocessing: save per-clip metadata (sample rate, channels, duration, RMS, etc.); resample to 16 kHz, cut 5 s windows, compute log-magnitude STFT.
- Tiny model: train a small PyTorch CNN on STFT windows (contrastive/open-set goal); evaluate on the test set.
- Teacher baseline: embed audio with pretrained Perch v2 via `bacpipe` and run a linear probe on the test set.
- Compare results and write a short report. 
