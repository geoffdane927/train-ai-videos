# Windows setup

## Requirements
- Windows 10/11 64-bit
- Python 3.10 or 3.11
- FFmpeg installed and available as the ffmpeg command
- NVIDIA GPU with a recent driver for CUDA acceleration (optional)

## Install FFmpeg
Install a Windows FFmpeg build, then add its bin folder to PATH. Open a new terminal and verify:
python --version
ffmpeg -version

## Install the app
From the repository folder, double-click install.bat. It creates a local virtual environment and installs PyTorch with CUDA 12.1 wheels, falling back to CPU PyTorch if that installation fails.

Then double-click start.bat. The interface opens in your browser at a local-only address.

## If CUDA does not work
Activate the environment and check:
.venv\Scripts\activate
python -c "import torch; print(torch.cuda.is_available())"

If it prints False, update your NVIDIA driver. If the GPU is not supported by the installed wheel/driver combination, reinstall a matching PyTorch CUDA build from https://pytorch.org/get-started/locally/ or use CPU mode.

## Storage
All downloads, processed clips, checkpoints and generated videos are stored in workspace/. This folder can become large; delete unwanted downloads and old checkpoints manually.
