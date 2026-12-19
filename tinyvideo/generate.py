import os, torch, numpy as np
from PIL import Image
from .model import TinyVideoDenoiser, prompt_vector

def generate(prompt, seconds=2, steps=40, seed=7):
    device="cuda" if torch.cuda.is_available() else "cpu"
    path="workspace/checkpoints/latest.pt"
    if not os.path.exists(path): raise FileNotFoundError("Train a model first; checkpoint not found.")
    ckpt=torch.load(path,map_location=device,weights_only=False)
    model=TinyVideoDenoiser().to(device); model.load_state_dict(ckpt["model"]); model.eval()
    frames=8
    x=torch.randn(1,3,frames,64,64,device=device)
    cond=prompt_vector(prompt).unsqueeze(0).to(device)
    # Short DDIM-like deterministic reverse process.
    schedule=torch.linspace(0.999,0.02,int(steps),device=device)
    with torch.no_grad():
        for i in reversed(range(len(schedule))):
            t=torch.full((1,),float(i)/max(1,len(schedule)),device=device)
            eps=model(x,t,cond)
            x=(x-((1-schedule[i]).sqrt()*eps))/(schedule[i].sqrt()+1e-5)
            x=x.clamp(-3,3)
    arr=((x[0].permute(1,2,3,0).cpu().numpy()+1)*127.5).clip(0,255).astype("uint8")
    os.makedirs("workspace/generated",exist_ok=True)
    from imageio.v2 import get_writer
    out="workspace/generated/video.mp4"
    with get_writer(out,fps=4,codec="libx264",macro_block_size=1) as w:
        for frame in arr: w.append_data(frame)
    return out
