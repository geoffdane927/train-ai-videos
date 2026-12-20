import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

from model import HybridEnhancer
from settings import DATASET_DIR, CHECKPOINT_DIR


class PairedViews(Dataset):
    def __init__(self, root):
        self.root = Path(root)
        input_dir, target_dir = self.root / "input", self.root / "target"
        self.inputs = sorted(
            p for p in input_dir.glob("*.png") if (target_dir / p.name).exists()
        )
        if not self.inputs:
            raise RuntimeError(
                f"No aligned pairs found in {input_dir} and {target_dir}. "
                "Run prepare_hypersim.bat or prepare_dataset.py first."
            )

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        name = self.inputs[index].name
        low = np.asarray(Image.open(self.inputs[index]).convert("RGB"), dtype=np.float32) / 255.0
        high = np.asarray(Image.open(self.root / "target" / name).convert("RGB"), dtype=np.float32) / 255.0
        if high.shape[0] != low.shape[0] * 2 or high.shape[1] != low.shape[1] * 2:
            raise RuntimeError(f"Pair {name} is not exactly 2x. Re-prepare the dataset at even dimensions.")
        return torch.from_numpy(low).permute(2, 0, 1), torch.from_numpy(high).permute(2, 0, 1)


def edge_loss(pred, target):
    px, py = pred[:, :, :, 1:] - pred[:, :, :, :-1], pred[:, :, 1:, :] - pred[:, :, :-1, :]
    tx, ty = target[:, :, :, 1:] - target[:, :, :, :-1], target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(px, tx) + F.l1_loss(py, ty)


def main():
    parser = argparse.ArgumentParser(description="Train the hybrid 2x image restoration model.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-data", action="store_true", help="Accepted for compatibility; data is prepared separately.")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or not 0.01 <= args.val_fraction < 0.5:
        parser.error("epochs/batch must be positive and val-fraction must be between 0.01 and 0.5")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print("Training on", torch.cuda.get_device_name(0))
    else:
        print("Training on CPU; expect substantially longer training times.")

    dataset = PairedViews(DATASET_DIR)
    if len(dataset) < 2:
        raise RuntimeError("At least two aligned image pairs are required.")
    val_count = max(1, int(len(dataset) * args.val_fraction))
    train_count = len(dataset) - val_count
    train_set, val_set = random_split(
        dataset, [train_count, val_count],
        generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True,
                              num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=args.batch, shuffle=False,
                            num_workers=0, pin_memory=device.type == "cuda")

    model = HybridEnhancer().to(device)
    checkpoint_dir = Path(CHECKPOINT_DIR)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / "best.pt"
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    start_epoch, best_val = 0, float("inf")

    if args.resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        if "optimizer" in saved:
            optimizer.load_state_dict(saved["optimizer"])
        start_epoch = int(saved.get("epoch", 0))
        best_val = float(saved.get("val_loss", float("inf")))
        print(f"Resuming from epoch {start_epoch}; best validation loss {best_val:.5f}")

    def forward_loss(low, high):
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=device.type == "cuda"):
            prediction = model(low)
            loss = F.l1_loss(prediction, high) + 0.2 * edge_loss(prediction, high)
        return loss

    for epoch in range(start_epoch, start_epoch + args.epochs):
        model.train()
        train_total = 0.0
        for low, high in train_loader:
            low = low.to(device, non_blocking=True)
            high = high.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = forward_loss(low, high)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_total += loss.item()

        model.eval()
        val_total = 0.0
        with torch.inference_mode():
            for low, high in val_loader:
                low = low.to(device, non_blocking=True)
                high = high.to(device, non_blocking=True)
                val_total += forward_loss(low, high).item()

        train_loss = train_total / max(1, len(train_loader))
        val_loss = val_total / max(1, len(val_loader))
        print(f"Epoch {epoch + 1}: train={train_loss:.5f}  val={val_loss:.5f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "scale": 2,
            }, checkpoint)
            print(f"  Saved new best checkpoint: {checkpoint}")

    print(f"Training finished. Best validation loss: {best_val:.5f}")
    print(f"Checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
