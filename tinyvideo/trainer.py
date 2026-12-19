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
    checkpoint="workspace/checkpoints/latest.pt"
    start_epoch=0
    if os.path.exists(checkpoint):
        saved=torch.load(checkpoint,map_location=device,weights_only=False)
        model.load_state_dict(saved["model"])
        start_epoch=int(saved.get("epoch",0))
    opt=torch.optim.AdamW(model.parameters(),lr=float(lr),weight_decay=1e-4)
    loader=DataLoader(ds,batch_size=max(1,int(batch)),shuffle=True,num_workers=0,pin_memory=device=="cuda")
    steps=1000
    betas=torch.linspace(0.0001,0.02,steps,device=device)
    alphas=1.0-betas
    alpha_bar=torch.cumprod(alphas,0)
    amp=device=="cuda"
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    model.train(); global_step=0
    for ep in range(int(epochs)):
        total=0.0
        for clips,cond in loader:
            clips=clips.to(device); cond=cond.to(device)
            t=torch.randint(0,steps,(clips.size(0),),device=device)
            noise=torch.randn_like(clips)
            abar=alpha_bar[t].view(-1,1,1,1,1)
            noisy=abar.sqrt()*clips+(1-abar).sqrt()*noise
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp):
                pred=model(noisy,t.float()/steps,cond)
                loss=F.mse_loss(pred,noise)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt); scaler.update()
            total+=loss.item(); global_step+=1
            if global_step%10==0 and status: status(f"Epoch {start_epoch+ep+1}/{start_epoch+epochs} | step {global_step} | loss {loss.item():.4f}")
        torch.save({"model":model.state_dict(),"epoch":start_epoch+ep+1,"steps":global_step},checkpoint)
        if status: status(f"Finished epoch {start_epoch+ep+1}/{start_epoch+epochs} — loss {total/max(1,len(loader)):.4f}")
    return f"Training complete. {global_step} steps this run on {device}. Checkpoint: {checkpoint}"
