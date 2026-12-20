import torch
from torch import nn
import torch.nn.functional as F

class ResidualUnit(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(4, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
    def forward(self, x):
        return F.silu(x + self.body(x) * 0.2)

class HybridEnhancer(nn.Module):
    """Faithful 2x upscaler: bilinear structure plus a learned residual detail pass."""
    def __init__(self, width=32):
        super().__init__()
        self.head = nn.Conv2d(3, width, 3, padding=1)
        self.body = nn.Sequential(ResidualUnit(width), ResidualUnit(width),
                                  ResidualUnit(width), ResidualUnit(width))
        self.tail = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x):
        base = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        features = self.body(self.head(x))
        detail = self.tail(F.interpolate(features, scale_factor=2, mode="bilinear",
                                          align_corners=False))
        return torch.clamp(base + detail * 0.35, 0.0, 1.0)
