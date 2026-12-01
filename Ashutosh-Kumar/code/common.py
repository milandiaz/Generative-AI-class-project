# Owner: All (shared by the team) — config, paths, video reading, clip loading.
"""Shared helpers: config, paths, video reading, clip loading and model input."""
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
# Pipeline outputs (manifest, poses, generated clips, QC) live in ../results/outputs.
# Paths stored in real_clips.csv and provenance.jsonl ("outputs/...") are relative to ROOT.
ROOT = HERE.parent / "results"
OUT = ROOT / "outputs"

# Every output folder the pipeline writes to.
PATHS = {
    "manifest": OUT / "manifest",
    "real_clips": OUT / "clips" / "real",
    "pose": OUT / "pose",
    "backgrounds": OUT / "backgrounds",
    "synthetic": OUT / "synthetic",
    "runs": OUT / "runs",
    "results": OUT / "results",
    "figures": OUT / "figures",
    "models": OUT / "models",
}

NAME_RE = re.compile(r"person(\d+)_([a-z]+)_(d\d)", re.IGNORECASE)


def load_config():
    with open(HERE / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path):
    """A path from the manifest or provenance (relative to ROOT, any slash style) -> absolute path."""
    return ROOT / str(path).replace("\\", "/")


def ensure_dirs():
    for p in PATHS.values():
        p.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def parse_kth_name(filename):
    """person01_jogging_d3_uncomp.avi -> ('p01', 'jogging', 'd3')"""
    m = NAME_RE.search(filename)
    if not m:
        return None
    return f"p{int(m.group(1)):02d}", m.group(2).lower(), m.group(3).lower()


def read_video_gray(path, size=None):
    """Read every frame of a video as greyscale uint8, shape (N, H, W)."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if size is not None:
            gray = cv2.resize(gray, (size[1], size[0]), interpolation=cv2.INTER_AREA)
        frames.append(gray)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return np.stack(frames) if frames else np.zeros((0, 1, 1), np.uint8), fps


def sample_frames(frames, num_frames, stride):
    """Take num_frames frames with the given stride from the middle of a longer video."""
    span = (num_frames - 1) * stride + 1
    if len(frames) >= span:
        start = (len(frames) - span) // 2
        idx = np.arange(num_frames) * stride + start
    else:
        idx = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
    return frames[idx]


def load_manifest(name="real_clips.csv"):
    return pd.read_csv(PATHS["manifest"] / name)


def classes_from_manifest(df=None):
    df = load_manifest() if df is None else df
    return list(df.drop_duplicates("label").sort_values("label")["action"])


def load_clip(path):
    """Load a cached clip (T, H, W) uint8 greyscale."""
    return np.load(path)


def center_crop_time(frames, num_frames):
    if len(frames) <= num_frames:
        return frames
    start = (len(frames) - num_frames) // 2
    return frames[start:start + num_frames]


def to_model_input(frames, image_size=224):
    """(T, H, W) uint8 greyscale -> (T, 3, S, S) float tensor normalised for VideoMAE."""
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(np.ascontiguousarray(frames)).float().div(255.0)
    x = x.unsqueeze(1).repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


def frames_to_gray_small(frames_rgb, height, width):
    """List/array of RGB frames (any size) -> (T, height, width) uint8 greyscale, like KTH."""
    out = []
    for f in frames_rgb:
        f = np.asarray(f)
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        out.append(cv2.resize(g, (width, height), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def write_mp4(path, frames, fps=6.25):
    """Write (T, H, W) greyscale or (T, H, W, 3) RGB frames to a browser-playable H.264 mp4."""
    import imageio.v2 as imageio
    frames = np.asarray(frames)
    if frames.ndim == 3:
        frames = np.repeat(frames[..., None], 3, axis=3)
    imageio.mimwrite(str(path), list(frames), fps=fps, codec="libx264", quality=8,
                     macro_block_size=8, ffmpeg_log_level="error")


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
