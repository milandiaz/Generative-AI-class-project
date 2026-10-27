#!/usr/bin/env python3
"""Download only the files needed for the Kinetics-400 VideoMAE model."""
import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from videomae_common import MODEL_ROOT, write_json

REPO_ID = "MCG-NJU/videomae-base-finetuned-kinetics"
FILENAMES = ["config.json", "preprocessor_config.json", "model.safetensors"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    args = parser.parse_args()
    model_root = args.model_root.resolve()
    model_root.mkdir(parents=True, exist_ok=True)
    if all((model_root / name).is_file() for name in FILENAMES):
        print(f"Reusing existing model: {model_root}")
    else:
        print(f"Downloading {REPO_ID} to {model_root}", flush=True)
        snapshot_download(
            repo_id=REPO_ID,
            local_dir=str(model_root),
            allow_patterns=FILENAMES,
            max_workers=2,
        )
    missing = [name for name in FILENAMES if not (model_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Model download incomplete; missing files: {missing}")
    if (model_root / "model.safetensors").stat().st_size < 10_000_000:
        raise RuntimeError("Downloaded model.safetensors appears incomplete")
    write_json(model_root / "model_source.json", {
        "repo_id": REPO_ID,
        "selected_files": FILENAMES,
        "license": "cc-by-nc-4.0",
    })
    for name in FILENAMES:
        path = model_root / name
        print(f"OK: {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
