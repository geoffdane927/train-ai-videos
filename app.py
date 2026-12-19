from pathlib import Path
import gradio as gr
import torch
from tinyvideo.downloader import search_and_download, preprocess
from tinyvideo.trainer import train
from tinyvideo.generate import generate

Path("workspace").mkdir(exist_ok=True)

def download(query, limit):
    try:
        return search_and_download(query, int(limit))
    except Exception as e:
        return f"Download failed: {e}"

def prepare():
    try:
        return preprocess(frames=30, size=64)
    except FileNotFoundError:
        return "FFmpeg was not found. Install FFmpeg and add it to PATH."
    except Exception as e:
        return f"Preprocessing failed: {e}"

def fit(epochs, batch, lr):
    try:
        return train(epochs, batch, lr)
    except Exception as e:
        return f"Training failed: {type(e).__name__}: {e}"

def make(prompt, steps, seed):
    try:
        path = generate(prompt, steps=steps, seed=seed)
        return path, f"Saved to {path} (30 frames, 6 fps)."
    except Exception as e:
        return None, f"Generation failed: {type(e).__name__}: {e}"

with gr.Blocks(title="TinyVideo Studio", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# TinyVideo Studio\nTrain a small local video model and generate 64x64 clips.")
    device = "CUDA GPU detected" if torch.cuda.is_available() else "CPU mode"
    gr.Markdown(f"**Device:** {device}  |  **Resolution:** 64x64  |  **Video:** 30 frames at 6 fps (5 seconds)")
    with gr.Tab("1 - Dataset"):
        gr.Markdown("Downloads video candidates from Wikimedia Commons. Review each file's license and attribution before training.")
        query = gr.Textbox(label="What videos should I find?", value="ocean waves")
        limit = gr.Slider(1, 30, value=8, step=1, label="Maximum videos")
        dl = gr.Button("Download training videos", variant="primary")
        dlout = gr.Textbox(label="Download status", lines=3)
        dl.click(download, [query, limit], dlout)
        prep = gr.Button("Convert downloads to 64x64, 30-frame clips", variant="primary")
        prepout = gr.Textbox(label="Preprocessing status", lines=3)
        prep.click(prepare, outputs=prepout)
        gr.Markdown("Data is stored in workspace/downloads and workspace/processed. Existing short clips are interpolated to 30 frames for compatibility; reprocess source videos for better motion detail.")
    with gr.Tab("2 - Train"):
        gr.Markdown("The compact network uses factorized 3D convolutions and a temporal-motion loss. Batch size 1 is recommended for 6GB GPUs.")
        epochs = gr.Slider(1, 100, value=10, step=1, label="Epochs")
        batch = gr.Radio([1, 2], value=1, label="Batch size (1 recommended)")
        lr = gr.Dropdown([0.0001, 0.0002, 0.0003], value=0.0002, label="Learning rate")
        go = gr.Button("Train / continue model", variant="primary")
        trainout = gr.Textbox(label="Training log", lines=6)
        go.click(fit, [epochs, batch, lr], trainout)
    with gr.Tab("3 - Generate"):
        prompt = gr.Textbox(label="Describe your video", value="a small boat moving across calm water")
        steps = gr.Slider(8, 40, value=20, step=2, label="Sampling steps (fewer is faster)")
        seed = gr.Number(value=7, precision=0, label="Seed")
        gen = gr.Button("Generate 30-frame video", variant="primary")
        video = gr.Video(label="Generated 64x64 video")
        genout = gr.Textbox(label="Output")
        gen.click(make, [prompt, steps, seed], [video, genout])
    gr.Markdown("---\n**Performance:** smaller factorized convolutions reduce 3D convolution cost; CUDA mixed precision is enabled on NVIDIA GPUs. CPU mode remains slow. This is an experimental from-scratch model and needs a varied dataset.")
demo.queue().launch(server_name="127.0.0.1", inbrowser=True)
