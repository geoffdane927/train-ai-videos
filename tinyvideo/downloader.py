import re
import json
import requests
import subprocess
from pathlib import Path
from PIL import Image
import numpy as np

API = "https://commons.wikimedia.org/w/api.php"
HEAD = {"User-Agent": "TinyVideoStudio/0.2 (local research app)"}

def search_and_download(query, limit=12, status=None):
    raw = Path("workspace/downloads")
    raw.mkdir(parents=True, exist_ok=True)
    params = {"action": "query", "format": "json", "generator": "search",
              "gsrsearch": f"{query} filetype:video", "gsrnamespace": 6,
              "gsrlimit": min(int(limit), 30), "prop": "imageinfo",
              "iiprop": "url|extmetadata"}
    r = requests.get(API, params=params, headers=HEAD, timeout=30)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    manifest = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        url = info.get("url", "")
        if not url.lower().split("?")[0].endswith((".mp4", ".webm", ".ogv", ".mov")):
            continue
        name = re.sub(r"[^a-zA-Z0-9_-]", "_", page.get("title", "video"))[:70]
        dest = raw / (name + Path(url.split("?")[0]).suffix.lower())
        if not dest.exists():
            try:
                with requests.get(url, headers=HEAD, stream=True, timeout=90) as dl:
                    dl.raise_for_status()
                    with open(dest, "wb") as f:
                        for chunk in dl.iter_content(1024 * 256):
                            if chunk:
                                f.write(chunk)
            except Exception:
                if dest.exists():
                    dest.unlink()
                continue
        meta = info.get("extmetadata", {})
        manifest.append({"title": page.get("title"), "file": str(dest), "url": url,
                         "license": meta.get("LicenseShortName", {}).get("value", "Unknown"),
                         "artist": meta.get("Artist", {}).get("value", "Unknown"),
                         "description": meta.get("ImageDescription", {}).get("value", "")[:500]})
        if status:
            status(f"Downloaded {len(manifest)}: {page.get('title')}")
    (raw / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return f"Downloaded {len(manifest)} video files. Review workspace/downloads/manifest.json and remove anything you cannot use."

def preprocess(frames=30, size=64, status=None):
    raw = Path("workspace/downloads")
    out = Path("workspace/processed")
    out.mkdir(parents=True, exist_ok=True)
    manifest = raw / "manifest.json"
    if not manifest.exists():
        return "No downloads yet."
    items = json.loads(manifest.read_text(encoding="utf8"))
    made = 0
    for item in items:
        src = item["file"]
        stem = Path(src).stem
        dest = out / (stem + ".npz")
        if dest.exists():
            continue
        tmp = out / (stem + "_frames")
        tmp.mkdir(exist_ok=True)
        cmd = ["ffmpeg", "-v", "error", "-i", src, "-vf",
               f"fps=6,scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}",
               "-frames:v", str(frames), str(tmp / "%04d.jpg"), "-y"]
        try:
            subprocess.run(cmd, check=True, timeout=240)
            imgs = sorted(tmp.glob("*.jpg"))
            if len(imgs) < frames:
                continue
            indices = np.linspace(0, len(imgs) - 1, frames).astype(int)
            arr = np.stack([np.asarray(Image.open(imgs[i]).convert("RGB").resize((size, size)))
                            for i in indices])
            caption = re.sub("<[^>]+>", " ", item.get("description") or item.get("title") or "video")
            np.savez_compressed(dest, frames=arr, caption=np.array(caption[:300]))
            made += 1
            if status:
                status(f"Processed {made}: {stem}")
        except Exception as e:
            if status:
                status(f"Skipped {stem}: {e}")
    return f"Prepared {made} clips at {size}x{size}, 30 frames sampled at 6 fps."
