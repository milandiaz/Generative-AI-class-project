"""Download official MediaPipe Pose Landmarker task bundles without altering input data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

MODEL_URLS = {
    name: (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        f"pose_landmarker_{name}/float16/1/pose_landmarker_{name}.task"
    )
    for name in ("lite", "full", "heavy")
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def output_dir(root: Path, model: str) -> Path:
    return root / "data" / "preprocessing" / f"kth_mediapipe_{model}_v1"


def model_dir(root: Path) -> Path:
    return root / "data" / "models" / "mediapipe"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(model: str, model_root: Path) -> Path:
    if model not in MODEL_URLS:
        raise ValueError(f"Unsupported model: {model}")
    target = model_root / f"pose_landmarker_{model}.task"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 1_000_000:
        print(f"Using existing model: {target}", flush=True)
        return target

    url = MODEL_URLS[model]
    temporary = target.with_suffix(".task.part")
    if temporary.exists():
        temporary.unlink()  # Only a partial file from a previous interrupted download.
    print(f"Downloading {model} model from Google: {url}", flush=True)
    try:
        request = Request(url, headers={"User-Agent": "SynthPose-Research/1.0"})
        with urlopen(request, timeout=120) as remote, temporary.open("wb") as local:
            while True:
                chunk = remote.read(1024 * 1024)
                if not chunk:
                    break
                local.write(chunk)
        if temporary.stat().st_size <= 1_000_000:
            raise RuntimeError("Downloaded model is unexpectedly small. Check network access.")
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    details = {
        "model": model,
        "url": url,
        "file_name": target.name,
        "file_size_bytes": target.stat().st_size,
        "sha256": sha256_file(target),
    }
    (target.parent / "model_info.json").write_text(
        json.dumps(details, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Model downloaded: {target}", flush=True)
    print(f"SHA256: {details['sha256']}", flush=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_URLS, default="full")
    parser.add_argument("--project-root", type=Path, default=project_root())
    parser.add_argument("--model-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()
    directory = (args.model_dir or model_dir(root)).expanduser().resolve()
    ensure_model(args.model, directory)


if __name__ == "__main__":
    main()
