import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from renderer import render_scene, random_view
from model import HybridEnhancer
from settings import DATASET_DIR, CHECKPOINT_DIR

class PairedViews(Dataset):
    def __init__(self, root):
        self.root = Path(root)
        self.inputs = sorted((self.root / "input").glob("*.png"))
        if not self.inputs:
            raise RuntimeError("No training pairs found. Run data generation first.")
    def __len__(self):
        return len(self.inputs)
    def __getitem__(self, index):
        name = self.inputs[index].name
        low = np.asarray(Image.open(self.inputs[index]).convert("RGB"), dtype=np.float32) / 255.0
        high = np.asarray(Image.open(self.root / "target" / name).convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(low).permute(2,0,1), torch.from_numpy(high).permute(2,0,1)

def make_pairs(count, seed=42):
    root = Path(DATASET_DIR)
    (root / "input").mkdir(parents=True, exist_ok=True)
    (root / "target").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    existing = len(list((root / "input").glob("*.png")))
    made = 0
    for i in range(count):
        x, y, a = random_view(rng)
        # Small camera variation and a stable seed make a genuinely aligned pair.
        pair_seed = seed * 100000 + existing + i
        low = render_scene(x, y, a, 96, 54, quality=0, seed=pair_seed)
        high = render_scene(x, y, a, 192, 108, quality=1, seed=pair_seed)
        name = f"view_{existing+i:06d}.png"
        Image.fromarray(low).save(root / "input" / name, optimize=True)
        Image.fromarray(high).save(root / "target" / name, optimize=True)
        made += 1
        if made % 50 == 0:
            print(f"Generated {made}/{count} aligned game views")
    print(f"Created {made} pairs in {root}")

def edge_loss(pred, target):
    px = pred[:,:,:,1:] - pred[:,:,:,:-1]
    py = pred[:,:,1:,:] - pred[:,:,:-1,:]
    tx = target[:,:,:,1:] - target[:,:,:,:-1]
    ty = target[:,:,1:,:] - target[:,:,:-1,:]
    return F.l1_loss(px, tx) + F.l1_loss(py, ty)

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print("Training on", torch.cuda.get_device_name(0))
    else:
        print("Training on CPU (this will be slower)")
    dataset = PairedViews(DATASET_DIR)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=0,
                        pin_memory=device.type == "cuda")
    model = HybridEnhancer().to(device)
    checkpoint_dir = Path(CHECKPOINT_DIR)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / "best.pt"
    start = 0
    if args.resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        start = int(saved.get("epoch", 0))
        print(f"Resuming at epoch {start}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best = float("inf")
    for epoch in range(start, start + args.epochs):
        model.train()
        running = 0.0
        for step, (low, high) in enumerate(loader, 1):
            low, high = low.to(device, non_blocking=True), high.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=device.type == "cuda"):
                pred = model(low)
                loss = F.l1_loss(pred, high) + 0.22 * edge_loss(pred, high)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
        average = running / max(1, len(loader))
        print(f"Epoch {epoch+1}: loss={average:.5f}")
        torch.save({"model": model.state_dict(), "epoch": epoch+1,
                    "loss": average, "scale": 2}, checkpoint)
        if average < best:
            best = average
    print(f"Saved model: {checkpoint}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-data", action="store_true")
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if not args.skip_data:
        make_pairs(max(1, args.samples))
    train(args)

if __name__ == "__main__":
    main()
