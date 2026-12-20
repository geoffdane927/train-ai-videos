# Lumen Vale — Hybrid Graphics Restoration Lab

A small game plus a dataset pipeline for training an AI to make low-quality 3D/game imagery look richer while keeping the original scene, camera, geometry and object placement intact.

**The project now supports real non-game datasets**, especially [Apple Hypersim](https://github.com/apple-aiml-research/ml-hypersim). It does not require footage from GTA, racing games, or other realistic games.

## What the training data does

For every source image, the preparation tool creates a registered pair:

- **Target:** a clean, high-quality image from the original 3D scene.
- **Input:** the exact same image, center-cropped to 16:9, downsampled to half resolution, and given controlled blur, compression, and sensor noise.

The pair has identical content and geometry. The model learns faithful 2× reconstruction and appearance restoration rather than inventing a different scene. This is a practical first step toward hybrid rendering; it is not yet a model that can turn arbitrary cartoon geometry into real-world photography.

## Recommended dataset: Hypersim

Hypersim is a photorealistic synthetic indoor-scene dataset rendered from 3D scenes—not a video game. It includes camera views and scene information.

1. Download Hypersim from the [official project page](https://github.com/apple-aiml-research/ml-hypersim) and follow its dataset access/download instructions.
2. Extract the dataset somewhere with plenty of disk space.
3. Run `prepare_hypersim.bat` and provide the extracted dataset folder (or drag the folder onto the BAT file).
4. Run `train.bat`.

The preparer scans recursively for Hypersim `.color.hdf5` frames and common image formats. HDF5 support is included. For HDF5 color frames, linear HDR values are tone-mapped for display before paired images are generated.

You can also use your own collection of rendered images or photographs as the source folder. The source images must be legal for you to use, and they should ideally be actual 3D renders or photographs with varied scenes and materials.

## Quick start (Windows 10/11)

Requirements:
- 64-bit Python 3.10 or 3.11
- NVIDIA GPU recommended; CUDA training is supported
- Several GB of free disk space; Hypersim itself is a large download
- A GTX 1660 SUPER 6 GB can train the compact model with the default batch size, though training time depends heavily on dataset size

1. Extract this repository.
2. Double-click `install.bat`.
3. Download and extract Hypersim.
4. Double-click `prepare_hypersim.bat`, then enter the dataset folder.
5. Double-click `train.bat`.
6. Double-click `play.bat` to test the model in Lumen Vale.

Manual commands:

```powershell
python -m pip install -r requirements.txt
python prepare_dataset.py --source "D:\datasets\hypersim" --limit 3000
python train.py --epochs 25 --batch 8
python game.py
```

To use a normal image directory instead:

```powershell
python prepare_dataset.py --source "D:\my_rendered_scenes" --limit 3000
```

## Dataset preparation options

```powershell
python prepare_dataset.py --help
```

- `--source`: source image folder or one image file (required)
- `--output`: output dataset root (default `workspace/dataset`)
- `--limit`: maximum number of source frames to process (default 3000)
- `--width` / `--height`: target dimensions; must be even (default 192×108)
- `--seed`: repeatable degradation settings

Each pair is saved with the same filename under:
- `workspace/dataset/input/` — degraded half-resolution input
- `workspace/dataset/target/` — clean target

A `manifest.jsonl` records the source and degradation parameters. Existing pairs are not overwritten.

## Training and validation

The training script automatically holds out 10% of pairs for validation. It saves the best validation checkpoint to `workspace/checkpoints/best.pt`, not simply the last epoch.

```powershell
python train.py --epochs 25 --batch 8
python train.py --epochs 15 --batch 8 --resume
```

Use `--skip-data` only if you have already prepared pairs. The trainer does not silently generate the old procedural ray-caster dataset anymore.

## The game

Lumen Vale remains a small first-person test environment. It loads the trained 2× model when available; otherwise it uses ordinary scaling.

Controls:
- WASD: move
- Mouse: look
- Shift: run
- F: toggle enhancement
- Tab: release/capture mouse
- Esc: quit

## Important limitations

- Hypersim is mainly indoor scenes. Outdoor terrain, vegetation, roads, vehicles and varied weather will need additional datasets.
- This first pipeline makes aligned restoration pairs by degrading the same photorealistic source image. It teaches detail recovery and texture/edge restoration, not full semantic translation from arbitrary low-poly assets to photorealism.
- A later stage should render the same underlying 3D assets through a deliberately simple renderer and a physically based renderer. That would create the ideal low-quality-render / photorealistic-render pairs.
- The model is a compact experimental CNN, not a diffusion model. Expect modest enhancement, not instant photorealism.
- Dataset downloads are not bundled in this repository. You download them yourself and keep them locally.

All generated data and checkpoints stay in `workspace/`. No images are uploaded by the training scripts.
