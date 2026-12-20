# Lumen Vale — AI Hybrid Rendering Game

A small first-person exploration game built specifically to train and test a faithful AI graphics-enhancement model.

The game renders a compact ray-cast world twice for training:
- **Input:** a lower-resolution, simplified game frame.
- **Target:** the exact same camera and world rendered at 2× resolution with richer material detail, lighting, and shading.

The model learns the difference between those two views. At runtime it upscales the live game image and adds learned detail while preserving scene layout and object placement.

## What this is (and is not)

This is a purpose-built research prototype, not a pretrained photorealism package. The included game renderer creates aligned synthetic training pairs, so you do not need to download videos or use copyrighted game footage. A model trained from scratch will improve sharpness, texture, and lighting consistency, but will not immediately turn every scene into real-world photography. Better results require more training views and future improvements to the teacher renderer.

## Requirements

- Windows 10/11, 64-bit Python 3.10 or 3.11
- NVIDIA GPU recommended; designed around 6 GB VRAM
- About 2 GB free disk space for Python packages and generated training data
- CUDA-enabled PyTorch is installed by the setup script when available; CPU fallback is supported

## Quick start

1. Extract the repository ZIP.
2. Double-click `install.bat`.
3. Double-click `train.bat` to generate paired game views and train the model.
4. Double-click `play.bat` to explore the game with AI enhancement enabled.

You can also run the commands manually:

```powershell
python -m pip install -r requirements.txt
python train.py --samples 800 --epochs 20
python game.py
```

## Controls

- WASD: move
- Mouse: look around
- Shift: move faster
- F: toggle AI enhancement
- Tab: release/capture mouse
- Esc: quit

## Training workflow

`train.py` creates deterministic game scenes and records paired low/high-quality images in `workspace/dataset/`. It then trains a compact 2× residual upscaler. Checkpoints are written to `workspace/checkpoints/best.pt`.

The loss combines pixel reconstruction and edge/gradient matching. This encourages the network to add fine detail without moving edges or changing the world geometry.

Run more training later to continue from the saved checkpoint:

```powershell
python train.py --samples 1200 --epochs 20 --resume
```

## Performance

The live game renders a small frame, runs a compact CNN on CUDA when available, and scales the result to the window. The AI model is optional: the game remains playable with ordinary bilinear upscaling if no checkpoint exists or enhancement is toggled off. Lower the window scale in `settings.py` if performance is poor.

## Project layout

- `game.py`: playable first-person game and live model inference
- `renderer.py`: deterministic ray-cast renderer and high-quality teacher pass
- `model.py`: compact 2× enhancement network
- `train.py`: paired-data generation and training loop
- `settings.py`: resolution, movement, and model settings

All generated data and checkpoints stay locally in `workspace/`. No gameplay is uploaded.
