import os, glob, numpy as np, torch
from torch.utils.data import Dataset

class ClipDataset(Dataset):
    def __init__(self, root="workspace/processed"):
        self.files = sorted(glob.glob(os.path.join(root,"*.npz")))
    def __len__(self): return len(self.files)
    def __getitem__(self,i):
        z=np.load(self.files[i])
        frames=torch.from_numpy(z["frames"].astype("float32")/127.5-1.0).permute(3,0,1,2)
        caption=str(z["caption"].item()) if "caption" in z else "video"
        from .model import prompt_vector
        return frames, prompt_vector(caption)
