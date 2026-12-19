import os
import torch
from .model import TinyVideoDenoiser, prompt_vector

def generate(prompt, seconds=5, steps=20, seed=7):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = "workspace/checkpoints/latest.pt"
    if not os.path.exists(path):
        raise FileNotFoundError("Train a model first; checkpoint not found.")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TinyVideoDenoiser().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        model = model.to(memory_format=torch.channels_last_3d)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    frames = 30
    x = torch.randn((1, 3, frames, 64, 64), device=device, generator=generator)
    if device == "cuda":
        x = x.contiguous(memory_format=torch.channels_last_3d)
    cond = prompt_vector(prompt).unsqueeze(0).to(device)
    betas = torch.linspace(0.0001, 0.02, 1000, device=device)
    alpha_bar = torch.cumprod(1.0 - betas, 0)
    times = torch.linspace(999, 0, max(2, int(steps)), device=device).long()
    with torch.inference_mode():
        for j, timestep in enumerate(times):
            t = int(timestep.item())
            abar = alpha_bar[t]
            prev_t = int(times[j + 1].item()) if j + 1 < len(times) else -1
            prev_abar = alpha_bar[prev_t] if prev_t >= 0 else torch.tensor(1.0, device=device)
            t_input = torch.full((1,), t / 1000.0, device=device)
            if device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    eps = model(x, t_input, cond)
            else:
                eps = model(x, t_input, cond)
            x0 = (x - (1 - abar).sqrt() * eps) / (abar.sqrt() + 1e-6)
            x = prev_abar.sqrt() * x0 + (1 - prev_abar).sqrt() * eps
            if device == "cuda":
                x = x.contiguous(memory_format=torch.channels_last_3d)
    arr = ((x[0].permute(1, 2, 3, 0).float().cpu().numpy() + 1) * 127.5).clip(0, 255).astype("uint8")
    os.makedirs("workspace/generated", exist_ok=True)
    from imageio.v2 import get_writer
    out = "workspace/generated/video.mp4"
    with get_writer(out, fps=6, codec="libx264", macro_block_size=1) as w:
        for frame in arr:
            w.append_data(frame)
    return out
