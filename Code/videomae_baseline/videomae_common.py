"""Shared data loading and evaluation helpers for SynthPose VideoMAE baselines.

This module never writes to Dataset/ or data/preprocessing/.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

CLASSES = ("walking", "jogging", "running")
LABEL2ID = {name: i for i, name in enumerate(CLASSES)}
ID2LABEL = {i: name for i, name in enumerate(CLASSES)}
SPLITS = ("train", "val", "test")
FRAMES_PER_CLIP = 16
EXPECTED_SPLIT_COUNTS = {"train": 384, "val": 384, "test": 432}
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data/preprocessing/kth_action3_v1"
MODEL_ROOT = REPO_ROOT / "data/models/videomae/kinetics400_base"
OUTPUT_ROOT = REPO_ROOT / "data/work/videomae_real_only"
CLIP_REGEX = re.compile(r"^(person\d{2})_(walking|jogging|running)_d\d+_r\d+$")


@dataclass(frozen=True)
class ClipRecord:
    path: Path
    clip_id: str
    split: str
    action: str
    label: int
    person_id: str


def scan_dataset(data_root: Path, *, strict: bool = True) -> tuple[dict[str, list[ClipRecord]], dict]:
    """Inspect clips, check exact frame count and cross-split person leakage."""
    root = data_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing prepared dataset: {root}")
    found: dict[str, list[ClipRecord]] = {}
    person_sets: dict[str, set[str]] = {}
    expected_names = {f"{index:02d}.jpg" for index in range(FRAMES_PER_CLIP)}
    for split in SPLITS:
        rows: list[ClipRecord] = []
        persons: set[str] = set()
        for action in CLASSES:
            parent = root / split / action
            if not parent.is_dir():
                raise FileNotFoundError(f"Missing class directory: {parent}")
            for clip_dir in sorted(parent.iterdir()):
                if not clip_dir.is_dir():
                    continue
                match = CLIP_REGEX.fullmatch(clip_dir.name)
                if not match or match.group(2) != action:
                    raise ValueError(f"Invalid clip directory name: {clip_dir}")
                jpg_names = {p.name for p in clip_dir.glob("*.jpg")}
                if jpg_names != expected_names:
                    raise ValueError(
                        f"Expected exactly 00.jpg-15.jpg in {clip_dir}, "
                        f"missing={sorted(expected_names - jpg_names)[:5]}, "
                        f"extra={sorted(jpg_names - expected_names)[:5]}"
                    )
                person = match.group(1)
                persons.add(person)
                rows.append(ClipRecord(clip_dir, clip_dir.name, split, action, LABEL2ID[action], person))
        if not rows:
            raise ValueError(f"No clips found in {root / split}")
        found[split] = rows
        person_sets[split] = persons

    intersections = {
        f"{left}_vs_{right}": sorted(person_sets[left] & person_sets[right])
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    if any(intersections.values()):
        raise ValueError(f"Person leakage detected: {intersections}")
    counts = {split: len(found[split]) for split in SPLITS}
    if strict and counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Unexpected clip counts: {counts}; expected {EXPECTED_SPLIT_COUNTS}")

    report: dict[str, Any] = {
        "dataset_path": str(root),
        "classes": list(CLASSES),
        "label2id": LABEL2ID,
        "frames_per_clip": FRAMES_PER_CLIP,
        "clips_by_split": counts,
        "clips_by_split_and_class": {
            split: dict(sorted(Counter(r.action for r in found[split]).items())) for split in SPLITS
        },
        "persons_by_split": {split: sorted(person_sets[split]) for split in SPLITS},
        "person_leakage": intersections,
        "checked_exactly_16_frames": True,
    }
    return found, report


def letterbox_to_square(image: Image.Image, size: int = 224) -> Image.Image:
    """Preserve full image content and aspect ratio, then black-pad to size x size."""
    image = image.convert("RGB")
    width, height = image.size
    scale = min(size / width, size / height)
    new_width = min(size, max(1, round(width * scale)))
    new_height = min(size, max(1, round(height * scale)))
    image = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), color=(0, 0, 0))
    canvas.paste(image, ((size - new_width) // 2, (size - new_height) // 2))
    return canvas


class KTHClipDataset:
    def __init__(self, records: list[ClipRecord], processor, image_size: int = 224):
        self.records = list(records)
        self.processor = processor
        self.image_size = int(image_size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch

        record = self.records[index]
        video = []
        for i in range(FRAMES_PER_CLIP):
            path = record.path / f"{i:02d}.jpg"
            try:
                with Image.open(path) as im:
                    video.append(np.asarray(letterbox_to_square(im, self.image_size)).copy())
            except Exception as exc:
                raise RuntimeError(f"Unable to read {path}: {exc}") from exc
        # Every video uses identical deterministic preprocessing in A/B and across splits.
        values = self.processor(
            video,
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False,
        )["pixel_values"][0]
        if tuple(values.shape) != (FRAMES_PER_CLIP, 3, self.image_size, self.image_size):
            raise RuntimeError(f"Unexpected model input shape: {tuple(values.shape)}")
        return {
            "pixel_values": values.to(dtype=torch.float32),
            "labels": torch.tensor(record.label, dtype=torch.long),
            "clip_id": record.clip_id,
            "person_id": record.person_id,
        }


def select_smoke_rows(records: list[ClipRecord], per_class: int = 2) -> list[ClipRecord]:
    result = []
    for action in CLASSES:
        candidates = [r for r in records if r.action == action]
        if len(candidates) < per_class:
            raise ValueError(f"Insufficient smoke-test clips for {action}")
        result += candidates[:per_class]
    return sorted(result, key=lambda item: item.clip_id)


def classification_metrics(labels: list[int], predictions: list[int]) -> dict:
    if len(labels) != len(predictions) or not labels:
        raise ValueError("Prediction/label lengths mismatch or empty evaluation set")
    order = list(range(len(CLASSES)))
    report = classification_report(
        labels, predictions, labels=order, target_names=CLASSES,
        output_dict=True, zero_division=0,
    )
    return {
        "num_clips": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=order, average="macro", zero_division=0)),
        "confusion_matrix_labels": list(CLASSES),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=order).tolist(),
        "classification_report": report,
    }


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def model_path_or_error(model_root: Path) -> Path:
    root = model_root.resolve()
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        if not (root / name).is_file():
            raise FileNotFoundError(
                f"Missing {root / name}. Run download_videomae.py first."
            )
    return root


def best_model_dir(mode: str, root: Path = OUTPUT_ROOT, smoke: bool = False) -> Path:
    if mode not in ("A", "B"):
        raise ValueError("mode must be A or B")
    name = "baseline_A_frozen" if mode == "A" else "baseline_B_finetuned"
    return root / (("smoke_" + name) if smoke else name)
