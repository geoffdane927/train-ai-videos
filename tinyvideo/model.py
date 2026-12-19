import torch
from torch import nn

def sinusoidal(t, dim):
    half = dim // 2
    freqs = torch.exp(-torch.arange(half, device=t.device).float() * (torch.log(torch.tensor(10000.0, device=t.device)) / max(half-1, 1)))
    x = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([x.sin(), x.cos()], dim=1)

def prompt_vector(prompt, dim=128):
    # Stable, dependency-free bag-of-word hash embedding; no external text encoder.
    import hashlib
    v = torch.zeros(dim)
    words = prompt.lower().split() or ["video"]
    for word in words:
        digest = hashlib.blake2b(word.encode("utf8"), digest_size=16).digest()
        for i, b in enumerate(digest):
            v[(b + i * 7) % dim] += 1.0 if i % 2 else -1.0
    return v / (v.norm() + 1e-6)

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(c,c,3,padding=1), nn.GroupNorm(4,c), nn.SiLU(),
                                  nn.Conv3d(c,c,3,padding=1), nn.GroupNorm(4,c))
    def forward(self,x):
        return torch.nn.functional.silu(x + self.net(x) * 0.5)

class TinyVideoDenoiser(nn.Module):
    def __init__(self, width=32, cond_dim=128):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(64,width*2), nn.SiLU(), nn.Linear(width*2,width))
        self.text = nn.Sequential(nn.Linear(cond_dim,width), nn.SiLU(), nn.Linear(width,width))
        self.inp = nn.Conv3d(3,width,3,padding=1)
        self.blocks = nn.Sequential(Block(width), Block(width), Block(width))
        self.out = nn.Sequential(nn.GroupNorm(4,width), nn.SiLU(), nn.Conv3d(width,3,3,padding=1))
    def forward(self,x,t,cond):
        e = self.time(sinusoidal(t * 1000.0,64)) + self.text(cond)
        h = self.inp(x) + e[:,:,None,None,None]
        return self.out(self.blocks(h))
