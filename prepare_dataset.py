import argparse
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def discover(source):
    source = Path(source)
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Source path does not exist: {source}")
    files = []
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in IMAGE_EXTS:
            files.append(path)
        elif suffix in {".hdf5", ".h5"} and ".color." in path.name.lower():
            files.append(path)
    return sorted(files)


def read_hypersim_hdf5(path):
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("HDF5 support requires h5py. Run install.bat again.") from exc

    with h5py.File(path, "r") as handle:
        if "dataset" in handle:
            data = np.asarray(handle["dataset"])
        else:
            candidates = []
            handle.visititems(lambda name, obj: candidates.append(name)
                              if isinstance(obj, h5py.Dataset) and obj.ndim >= 3 else None)
            if not candidates:
                raise ValueError("No image dataset found in HDF5 file")
            data = np.asarray(handle[candidates[0]])

    data = np.squeeze(data)
    if data.ndim != 3:
        raise ValueError(f"Expected an HxWxC image, got shape {data.shape}")
    if data.shape[0] in (3, 4) and data.shape[-1] not in (3, 4):
        data = np.transpose(data, (1, 2, 0))
    if data.shape[-1] == 4:
        data = data[..., :3]
    if data.shape[-1] != 3:
        raise ValueError(f"Expected RGB image, got shape {data.shape}")

    was_integer = np.issubdtype(data.dtype, np.integer)
    integer_max = np.iinfo(data.dtype).max if was_integer else None
    data = data.astype(np.float32)
    if was_integer:
        # Integer HDF5 images are already display-encoded; normalize without HDR tone mapping.
        data /= float(integer_max)
    else:
        # Hypersim color frames are linear HDR. A Reinhard + gamma display transform
        # makes them suitable as RGB targets while retaining their scene detail.
        data = np.maximum(data, 0.0)
        if data.max(initial=0) > 1.0:
            data = data / (1.0 + data)
        data = np.power(np.clip(data, 0.0, 1.0), 1.0 / 2.2)
    return Image.fromarray(np.clip(data * 255.0, 0, 255).astype(np.uint8), "RGB")


def read_source(path):
    if path.suffix.lower() in {".hdf5", ".h5"}:
        return read_hypersim_hdf5(path)
    with Image.open(path) as image:
        return image.convert("RGB")


def crop_aspect(image, width, height):
    wanted = width / height
    current = image.width / image.height
    if current > wanted:
        new_width = int(round(image.height * wanted))
        left = (image.width - new_width) // 2
        image = image.crop((left, 0, left + new_width, image.height))
    else:
        new_height = int(round(image.width / wanted))
        top = (image.height - new_height) // 2
        image = image.crop((0, top, image.width, top + new_height))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def make_degraded(target, rng):
    low_size = (target.width // 2, target.height // 2)
    low = target.resize(low_size, Image.Resampling.BICUBIC)
    blur_radius = rng.choice([0.0, 0.15, 0.3, 0.45, 0.6])
    if blur_radius:
        low = low.filter(ImageFilter.GaussianBlur(blur_radius))

    # Simulate a range of low-quality render/capture pipelines.
    quality = rng.randint(42, 88)
    buffer = io.BytesIO()
    low.save(buffer, format="JPEG", quality=quality, optimize=True)
    buffer.seek(0)
    low = Image.open(buffer).convert("RGB")

    arr = np.asarray(low, dtype=np.float32)
    if rng.random() < 0.65:
        noise_sigma = rng.uniform(0.0, 2.2)
        noise = np.random.default_rng(rng.randrange(2**32)).normal(
            0.0, noise_sigma, size=arr.shape
        )
        arr = np.clip(arr + noise, 0, 255)
    return Image.fromarray(arr.astype(np.uint8)), {
        "jpeg_quality": quality,
        "blur_radius": blur_radius,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Create exactly aligned degraded-input / clean-target pairs from 3D renders or photos."
    )
    parser.add_argument("--source", required=True, help="Dataset directory or one source image")
    parser.add_argument("--output", default="workspace/dataset")
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--height", type=int, default=108)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.width < 32 or args.height < 32 or args.width % 2 or args.height % 2:
        parser.error("width and height must be even and at least 32")
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    sources = discover(args.source)
    if not sources:
        raise SystemExit("No supported images found. Hypersim HDF5 frames must end in .color.hdf5.")
    sources = sources[:args.limit]

    root = Path(args.output)
    input_dir, target_dir = root / "input", root / "target"
    input_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.jsonl"
    rng = random.Random(args.seed)
    made, skipped, failed = 0, 0, 0

    with manifest.open("a", encoding="utf-8") as log:
        for index, source in enumerate(sources, 1):
            relative = str(source)
            digest = hashlib.sha1(relative.encode("utf-8")).hexdigest()[:12]
            name = f"hyp_{digest}.png"
            input_path, target_path = input_dir / name, target_dir / name
            if input_path.exists() and target_path.exists():
                skipped += 1
                continue
            try:
                image = read_source(source)
                target = crop_aspect(image, args.width, args.height)
                degraded, params = make_degraded(target, rng)
                target.save(target_path, optimize=True)
                degraded.save(input_path, optimize=True)
                record = {
                    "pair": name,
                    "source": relative,
                    "target_size": [args.width, args.height],
                    "input_size": [args.width // 2, args.height // 2],
                    **params,
                }
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                made += 1
            except Exception as exc:
                failed += 1
                print(f"[skip] {source}: {exc}")
            if index % 100 == 0 or index == len(sources):
                print(f"Scanned {index}/{len(sources)} | created {made} | existing {skipped} | failed {failed}")

    if made == 0 and skipped == 0:
        raise SystemExit("No pairs were created. Check the source path and file formats.")
    print(f"\nFinished. New pairs: {made}; already present: {skipped}; failed: {failed}")
    print(f"Dataset: {root.resolve()}")
    print("Next: python train.py --epochs 25 --batch 8")


if __name__ == "__main__":
    main()
