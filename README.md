# TinyVideo Studio

A deliberately small, local-first video-model trainer for low-end Windows PCs. It downloads openly licensed/public-domain video candidates from Wikimedia Commons, extracts and resizes clips to 64x64, trains a tiny text-conditioned video diffusion model, and generates short looping previews.

## Target hardware

Designed around modest GPUs such as a GTX 1660 SUPER (6 GB VRAM), with conservative defaults: 64x64 frames, 8 frames per clip, batch size 1, mixed precision when supported, gradient accumulation, and a compact 3D convolutional denoiser. CPU mode is available but training will be very slow.

> This is an experimental toy-scale model, not a replacement for commercial text-to-video systems. Training from scratch needs many varied clips and time; 64x64 output is intentionally tiny.

## Install (Windows 10/11)

1. Install Python 3.10 or 3.11 (64-bit).
2. Install FFmpeg and ensure ffmpeg is on PATH.
3. In this folder run install.bat.
4. Run start.bat, then open the local URL shown in the terminal.

The installer selects a CUDA-enabled PyTorch build for compatible NVIDIA GPUs. If that fails, install the CPU build as described in docs/INSTALL.md.

## Workflow

1. Enter a topic/search phrase and download a small dataset from Wikimedia Commons.
2. Review the downloaded manifest and remove clips you do not want.
3. Preprocess clips to 64x64 RGB frame sequences.
4. Train the tiny model. Checkpoints and previews are stored locally under workspace/.
5. Enter a prompt and generate a short video; export as MP4 or GIF.

Only download and train on material you have rights to use. Respect source licenses, attribution, and site terms. The downloader records source URLs and license metadata where available.

## Notes

- The app never uploads your dataset or prompts.
- Keep dataset sizes small initially (10-30 clips) to avoid filling your drive.
- The first training run is a smoke test; useful results require more data and experimentation.
