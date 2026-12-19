import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .data import ClipDataset
from .model import TinyVideoDenoiser

def train(epochs=20, batch=1, lr=0.0002, status=None):
    os.makedirs("workspace/checkpoints", exist_ok=True)
    ds = ClipDataset(target_frames=30)
    if len(ds) < 1:
        return "No processed clips. Download and preprocess first."
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    model = TinyVideoDenoiser().to(device)
    checkpoint = "workspace/checkpoints/latest.pt"
    start_epoch = 0
    if os.path.exists(checkpoint):
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        try:
            model.load_state_dict(saved["model"])
            start_epoch = int(saved.get("epoch", 0))
        except RuntimeError:
            return ("The saved checkpoint uses the older network layout. "
                    "Move workspace/checkpoints/latest.pt elsewhere, then train again.")
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4,
                                fused=(device == "cuda"))
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    loader = DataLoader(ds, batch_size=max(1, int(batch)), shuffle=True,
                        num_workers=0, pin_memory=(device == "cuda"))
    steps = 1000
    betas = torch.linspace(0.0001, 0.02, steps, device=device)
    alpha_bar = torch.cumprod(1.0 - betas, 0)
    amp = device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    model.train()
    global_step = 0
    for ep in range(int(epochs)):
        total = 0.0
        for clips, cond in loader:
            clips = clips.to(device, non_blocking=True)
            cond = cond.to(device, non_blocking=True)
            t = torch.randint(0, steps, (clips.size(0),), device=device)
            noise = torch.randn_like(clips)
            abar = alpha_bar[t].view(-1, 1, 1, 1, 1)
            noisy = abar.sqrt() * clips + (1 - abar).sqrt() * noise
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                pred = model(noisy, t.float() / steps, cond)
                noise_loss = F.mse_loss(pred, noise)
                clean_est = (noisy - (1 - abar).sqrt() * pred) / (abar.sqrt() + 1e-5)
                pred_motion = clean_est[:, :, 1:] - clean_est[:, :, :-1]
                true_motion = clips[:, :, 1:] - clips[:, :, :-1]
                temporal_loss = F.l1_loss(pred_motion, true_motion)
                loss = noise_loss + 0.05 * abar.mean() * temporal_loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach())
            global_step += 1
            if global_step % 5 == 0 and status:
                status(f"Epoch {start_epoch + ep + 1}/{start_epoch + epochs} | step {global_step} | loss {float(loss.detach()):.4f}")
        torch.save({"model": model.state_dict(), "epoch": start_epoch + ep + 1,
                    "steps": global_step, "frames": 30, "width": 24}, checkpoint)
        if status:
            status(f"Finished epoch {start_epoch + ep + 1}/{start_epoch + epochs} — loss {total / max(1, len(loader)):.4f}")
    return f"Training complete. {global_step} steps this run on {device}. Checkpoint: {checkpoint}"
