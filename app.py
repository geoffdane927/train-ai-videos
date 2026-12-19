import os
from pathlib import Path
import gradio as gr
from tinyvideo.downloader import search_and_download, preprocess
from tinyvideo.trainer import train
from tinyvideo.generate import generate

Path("workspace").mkdir(exist_ok=True)

def download(query, limit):
    try: return search_and_download(query, int(limit))
    except Exception as e: return f"Download failed: {e}"

def prepare():
    try: return preprocess()
    except FileNotFoundError: return "FFmpeg was not found. Install FFmpeg and add it to PATH."
    except Exception as e: return f"Preprocessing failed: {e}"

def fit(epochs, batch, lr):
    try: return train(epochs, batch, lr)
    except Exception as e: return f"Training failed: {type(e).__name__}: {e}"

def make(prompt, steps, seed):
    try:
        path=generate(prompt,steps=steps,seed=seed)
        return path, f"Saved to {path}"
    except Exception as e: return None, f"Generation failed: {type(e).__name__}: {e}"

with gr.Blocks(title="TinyVideo Studio",theme=gr.themes.Soft()) as demo:
    gr.Markdown("# TinyVideo Studio\nTrain a tiny local video model and generate 64x64 clips. Everything runs on this PC.")
    with gr.Row():
        gr.Markdown("**Device:** " + ("CUDA GPU detected" if __import__("torch").cuda.is_available() else "CPU mode") + "  |  **Resolution:** 64x64  |  **Clip length:** 8 frames")
    with gr.Tab("1 - Dataset"):
        gr.Markdown("Downloads video files from Wikimedia Commons search. Check each file's license and attribution before training.")
        query=gr.Textbox(label="What videos should I find?",value="ocean waves")
        limit=gr.Slider(1,30,value=8,step=1,label="Maximum videos")
        dl=gr.Button("Download training videos",variant="primary")
        dlout=gr.Textbox(label="Download status",lines=3)
        dl.click(download,[query,limit],dlout)
        prep=gr.Button("Convert downloads to 64x64 clips",variant="primary")
        prepout=gr.Textbox(label="Preprocessing status",lines=3)
        prep.click(prepare,outputs=prepout)
        gr.Markdown("Files are stored in workspace/downloads and workspace/processed. The source manifest records available license metadata.")
    with gr.Tab("2 - Train"):
        gr.Markdown("Start small. A few clips only demonstrate that the pipeline works; they will not teach a general video concept.")
        epochs=gr.Slider(1,100,value=10,step=1,label="Epochs")
        batch=gr.Radio([1,2],value=1,label="Batch size (1 recommended for 6 GB VRAM)")
        lr=gr.Dropdown([0.0001,0.0002,0.0003],value=0.0002,label="Learning rate")
        go=gr.Button("Train / continue model",variant="primary")
        trainout=gr.Textbox(label="Training log",lines=6)
        go.click(fit,[epochs,batch,lr],trainout)
    with gr.Tab("3 - Generate"):
        prompt=gr.Textbox(label="Describe your video",value="a small boat moving across calm water")
        steps=gr.Slider(10,80,value=40,step=5,label="Generation steps")
        seed=gr.Number(value=7,precision=0,label="Seed")
        gen=gr.Button("Generate video",variant="primary")
        video=gr.Video(label="Generated 64x64 video")
        genout=gr.Textbox(label="Output")
        gen.click(make,[prompt,steps,seed],[video,genout])
    gr.Markdown("---\n**Performance tip:** close browsers and other GPU-heavy apps while training. CPU mode is supported but substantially slower. This is an experimental from-scratch model; quality is limited by its tiny size and dataset.")
demo.queue().launch(server_name="127.0.0.1",inbrowser=True)
