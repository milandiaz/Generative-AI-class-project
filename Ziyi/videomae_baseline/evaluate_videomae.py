#!/usr/bin/env python3
"""Evaluate a trained VideoMAE baseline on a held-out KTH split.

This script never updates weights. Only run --split test when all model choices
and hyperparameters have been finalized using train and validation data.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

from videomae_common import (
    CLASSES, DATA_ROOT, OUTPUT_ROOT, KTHClipDataset,
    best_model_dir, classification_metrics, scan_dataset, write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("A", "B"), required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 <= args.num_workers <= 16:
        parser.error("batch-size must be positive; num-workers must be 0-16")

    run_dir = best_model_dir(args.mode, args.output_root.resolve(), smoke=False)
    best = run_dir / "best_model"
    if not (best / "model.safetensors").is_file():
        raise FileNotFoundError(f"No trained best_model found: {best}")
    config_path = run_dir / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing training configuration: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("smoke_test"):
        raise RuntimeError("Cannot evaluate a smoke-test run as a final model")
    if config.get("classes") != list(CLASSES):
        raise RuntimeError("Class mapping differs from training configuration")
    if Path(config["data_root"]).resolve() != args.data_root.resolve():
        raise RuntimeError("Dataset path differs from training; use --data-root to match")

    all_records, _ = scan_dataset(args.data_root, strict=True)
    dataset = KTHClipDataset(all_records[args.split],
        VideoMAEImageProcessor.from_pretrained(str(best), local_files_only=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError("CUDA not available; pass --allow-cpu for slow CPU evaluation")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    model = VideoMAEForVideoClassification.from_pretrained(
        str(best), local_files_only=True, use_safetensors=True
    ).to(device)
    model.eval()
    rows = []
    labels, predictions = [], []
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Evaluate {args.mode} {args.split}"):
            pixels = batch["pixel_values"].to(device, non_blocking=True)
            context = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                       if device.type == "cuda" and torch.cuda.is_bf16_supported() else nullcontext())
            with context:
                logits = model(pixel_values=pixels).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            actual = batch["labels"].tolist()
            for i, label in enumerate(actual):
                pred = int(np.argmax(probs[i]))
                rows.append({
                    "clip_id": batch["clip_id"][i],
                    "person_id": batch["person_id"][i],
                    "true_label": CLASSES[label],
                    "predicted_label": CLASSES[pred],
                    "correct": int(label == pred),
                    **{f"p_{name}": float(probs[i, j]) for j, name in enumerate(CLASSES)},
                })
                labels.append(label)
                predictions.append(pred)

    metrics = classification_metrics(labels, predictions)
    metrics.update({"mode": args.mode, "split": args.split, "model_path": str(best),
                    "selected_by_validation": True})
    dest = run_dir / f"evaluation_{args.split}"
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "metrics.json", metrics)
    with (dest / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (dest / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true/predicted", *CLASSES])
        for name, counts in zip(CLASSES, metrics["confusion_matrix"]):
            writer.writerow([name, *counts])

    matrix = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    img = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"VideoMAE baseline {args.mode} - {args.split}")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(dest / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    print(json.dumps({
        "mode": args.mode,
        "split": args.split,
        "num_clips": metrics["num_clips"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "output": str(dest),
    }, indent=2))


if __name__ == "__main__":
    main()
