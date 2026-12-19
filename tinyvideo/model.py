import hashlib
import torch
from torch import nn
import torch.nn.functional as F

def sinusoidal(t, dim):
    half = dim // 2
    freqs = torch.exp(-torch.arange(half, device=t.device).float() *
                      (torch.log(torch.tensor(10000.0, device=t.device)) / max(half - 1, 1)))
    x = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([x.sin(), x.cos()], dim=1)

def prompt_vector(prompt, dim=128):
    v = torch.zeros(dim)
    for word in (prompt.lower().split() or ["video"]):
        digest = hashlib.blake2b(word.encode("utf8"), digest_size=16).digest()
        for i, b in enumerate(digest):
            v[(b + i * 7) % dim] += 1.0 if i % 2 else -1.0
    return v / (v.norm() + 1e-6)

class FastVideoBlock(nn.Module):
    """Factorized depthwise 3D block: cheap spatial and temporal mixing."""
    def __init__(self, channels):
        super().__init__()
        self.spatial = nn.Conv3d(channels, channels, (1, 3, 3),
                                 padding=(0, 1, 1), groups=channels, bias=False)
        self.temporal = nn.Conv3d(channels, channels, (3, 1, 1),
                                  padding=(1, 0, 0), groups=channels, bias=False)
        self.mix = nn.Sequential(
            nn.Conv3d(channels, channels, 1), nn.GroupNorm(4, channels), nn.SiLU(),
            nn.Conv3d(channels, channels, 1), nn.GroupNorm(4, channels))
    def forward(self, x):
        h = self.temporal(self.spatial(x))
        return F.silu(x + self.mix(h) * 0.5)

class TinyVideoDenoiser(nn.Module):
    def __init__(self, width=24, cond_dim=128):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(64, width * 2), nn.SiLU(), nn.Linear(width * 2, width))
        self.text = nn.Sequential(nn.Linear(cond_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.inp = nn.Conv3d(3, width, 3, padding=1)
        self.blocks = nn.Sequential(FastVideoBlock(width), FastVideoBlock(width))
        self.out = nn.Sequential(nn.GroupNorm(4, width), nn.SiLU(), nn.Conv3d(width, 3, 3, padding=1))
    def forward(self, x, t, cond):
        e = self.time(sinusoidal(t * 1000.0, 64)) + self.text(cond)
        return self.out(self.blocks(self.inp(x) + e[:, :, None, None, None]))
