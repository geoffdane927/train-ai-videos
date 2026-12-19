import os, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .data import ClipDataset
from .model import TinyVideoDenoiser

def train(epochs=20, batch=1, lr=0.0002, status=None):
    os.makedirs("workspace/checkpoints",exist_ok=True)
    ds=ClipDataset()
    if len(ds)<1: return "No processed clips. Download and preprocess first."
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=TinyVideoDenoiser().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=float(lr),weight_decay=1e-4)
    loader=DataLoader(ds,batch_size=max(1,int(batch)),shuffle=True,num_workers=0,pin_memory=device=="cuda")
    steps=1000
    amp=device=="cuda"
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    model.train(); global_step=0
    for ep in range(int(epochs)):
        total=0.0
        for clips,cond in loader:
            clips=clips.to(device); cond=cond.to(device)
            t=torch.randint(0,steps,(clips.size(0),),device=device)
            noise=torch.randn_like(clips)
            alpha=torch.linspace(0.999,0.02,steps,device=device)
            abar=torch.cumprod(alpha,0)[t].view(-1,1,1,1,1)
            noisy=abar.sqrt()*clips+(1-abar).sqrt()*noise
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp):
                pred=model(noisy,t.float()/steps,cond)
                loss=F.mse_loss(pred,noise)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt); scaler.update()
            total+=loss.item(); global_step+=1
            if global_step%10==0 and status: status(f"Epoch {ep+1}/{epochs} | step {global_step} | loss {loss.item():.4f}")
        torch.save({"model":model.state_dict(),"epoch":ep+1,"steps":global_step}, "workspace/checkpoints/latest.pt")
        if status: status(f"Finished epoch {ep+1}/{epochs} — loss {total/max(1,len(loader)):.4f}")
    return f"Training complete. {global_step} steps on {device}. Checkpoint: workspace/checkpoints/latest.pt"
