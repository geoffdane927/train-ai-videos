import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

class ClipDataset(Dataset):
    def __init__(self, root="workspace/processed", target_frames=30):
        self.files = sorted(glob.glob(os.path.join(root, "*.npz")))
        self.target_frames = int(target_frames)
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        with np.load(self.files[i]) as z:
            frames = torch.from_numpy(z["frames"].astype("float32") / 127.5 - 1.0)
            caption = str(z["caption"].item()) if "caption" in z else "video"
        frames = frames.permute(3, 0, 1, 2).unsqueeze(0)
        if frames.shape[2] != self.target_frames:
            frames = F.interpolate(frames, size=(self.target_frames, 64, 64),
                                   mode="trilinear", align_corners=False)
        from .model import prompt_vector
        return frames.squeeze(0), prompt_vector(caption)
