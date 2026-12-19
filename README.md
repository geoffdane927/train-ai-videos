# TinyVideo Studio

A deliberately small, local-first video-model trainer for low-end Windows PCs. It downloads video candidates from Wikimedia Commons, extracts 64x64 RGB clips, trains a tiny text-conditioned video diffusion model, and generates MP4 previews.

## Target hardware and performance

Designed for modest GPUs such as a GTX 1660 SUPER (6 GB VRAM), with batch size 1 and CUDA FP16 mixed precision. The denoiser uses narrow, factorized depthwise 3D convolutions to reduce compute while still mixing information across time. CUDA convolution benchmarking is enabled.

Generated videos are **64x64 pixels, exactly 30 frames, at 6 fps** (5 seconds). Training clips are sampled at 6 fps too. Older short processed datasets are automatically interpolated to 30 frames for compatibility, although reprocessing original videos gives better temporal detail.

## Changes in this update

- Replaced the expensive full-width 3D residual stack with a smaller factorized spatial/temporal network.
- Added a temporal-motion loss to encourage frame-to-frame motion to follow the training clips.
- Enabled CUDA mixed precision and optimized AdamW where supported.
- Reduced default generation sampling to 20 steps; use 8-40 to trade speed for detail.
- Standardized preprocessing and MP4 export at 30 frames and 6 fps.

## Install (Windows 10/11)

1. Install Python 3.10 or 3.11 (64-bit).
2. Install FFmpeg and ensure it is on PATH.
3. Run install.bat, then start.bat.

The installer attempts to install CUDA-enabled PyTorch for compatible NVIDIA GPUs. CPU mode is available but substantially slower.

## Workflow

1. Search and download a small dataset.
2. Review workspace/downloads/manifest.json and remove anything you do not have rights to use.
3. Preprocess to 64x64, 30-frame clips at 6 fps.
4. Train the model; checkpoints are stored in workspace/checkpoints/.
5. Generate a 30-frame MP4 in workspace/generated/.

## Important limitations

This remains an experimental toy-scale model, not a high-quality general-purpose text-to-video system. Prompt conditioning is a simple hashed bag-of-words, not a semantic language encoder. Temporal loss encourages learned motion but cannot guarantee consistency; training from scratch needs a varied dataset. Existing checkpoints from the previous network layout are incompatible: move or delete workspace/checkpoints/latest.pt and train a fresh checkpoint after updating.

Only use training material you are permitted to download and train on. Review source licenses, attribution, and site terms; the downloader records available metadata.
