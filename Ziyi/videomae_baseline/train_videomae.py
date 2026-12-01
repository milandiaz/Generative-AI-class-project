#!/usr/bin/env python3
"""Train the two real-only VideoMAE baselines on prepared 16-frame KTH clips.

A: freeze the entire encoder + normalization and train only the new classifier.
B: full fine-tuning, starting independently from the same pretrained checkpoint.
Never reads the test split during training. Use evaluate_videomae.py afterward.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

from videomae_common import (
    CLASSES, DATA_ROOT, ID2LABEL, LABEL2ID, MODEL_ROOT, OUTPUT_ROOT,
    KTHClipDataset, best_model_dir, classification_metrics, model_path_or_error,
    scan_dataset, select_smoke_rows, write_json,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
HISTORY_FIELDS = (
    "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
    "val_macro_f1", "learning_rate", "best_epoch", "is_best",
)


def set_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_if_supported(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def create_model(model_path: Path, mode: str, seed: int):
    # Reset RNG immediately before each model construction so the replacement
    # classification head has an identical initialization in both experiments.
    set_random_seed(seed)
    model = VideoMAEForVideoClassification.from_pretrained(
        str(model_path),
        num_labels=len(CLASSES),
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        ignore_mismatched_sizes=True,
        local_files_only=True,
        use_safetensors=True,
    )
    if mode == "A":
        model.requires_grad_(False)
        model.classifier.requires_grad_(True)
    elif mode == "B":
        model.requires_grad_(True)
    else:
        raise ValueError("mode must be A or B")
    if model.config.num_frames != 16:
        raise ValueError(f"Expected 16-frame VideoMAE checkpoint, got {model.config.num_frames}")
    if int(model.config.image_size) != 224:
        raise ValueError(f"Expected 224x224 VideoMAE checkpoint, got {model.config.image_size}")
    return model


def eval_loop(model, data_loader, device):
    model.eval()
    total_loss = 0.0
    n = 0
    labels: list[int] = []
    predictions: list[int] = []
    with torch.inference_mode():
        for batch in tqdm(data_loader, desc="Validation", leave=False):
            pixels = batch["pixel_values"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            with autocast_if_supported(device):
                logits = model(pixel_values=pixels).logits
                loss = F.cross_entropy(logits.float(), y)
            total_loss += float(loss.item()) * len(y)
            n += len(y)
            labels += y.detach().cpu().tolist()
            predictions += logits.argmax(dim=-1).detach().cpu().tolist()
    result = classification_metrics(labels, predictions)
    result["loss"] = total_loss / n
    return result


def train_epoch(model, loader, optimizer, device, mode: str, accumulation: int):
    model.train()
    if mode == "A":
        # Explicitly keep the frozen feature extractor in inference mode.
        model.videomae.eval()
        if getattr(model, "fc_norm", None) is not None:
            model.fc_norm.eval()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    n = 0
    correct = 0
    n_batches = len(loader)
    for step, batch in enumerate(tqdm(loader, desc="Training", leave=False)):
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        y = batch["labels"].to(device, non_blocking=True)
        with autocast_if_supported(device):
            logits = model(pixel_values=pixels).logits
            loss = F.cross_entropy(logits.float(), y)
        (loss / accumulation).backward()
        if (step + 1) % accumulation == 0 or (step + 1) == n_batches:
            # Account for a final accumulation group shorter than the requested size.
            remainder = (step + 1) % accumulation
            if remainder and (step + 1) == n_batches:
                correction = accumulation / remainder
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.mul_(correction)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        count = len(y)
        running_loss += float(loss.detach().item()) * count
        n += count
        correct += int((logits.detach().argmax(dim=-1) == y).sum().item())
    return {"train_loss": running_loss / n, "train_accuracy": correct / n}


def save_checkpoint(run_dir, *, epoch, model, optimizer, best_f1, best_acc,
                    best_epoch, stale, sample_generator):
    target = run_dir / "last_checkpoint.pt"
    temporary = run_dir / "last_checkpoint.partial.pt"
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_f1": best_f1,
        "best_acc": best_acc,
        "best_epoch": best_epoch,
        "stale": stale,
        "torch_rng": torch.get_rng_state(),
        "sampler_rng": sample_generator.get_state(),
    }, temporary)
    os.replace(temporary, target)


def load_checkpoint(run_dir, model, optimizer, device, sample_generator):
    path = run_dir / "last_checkpoint.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Cannot resume; missing {path}")
    # Trusted file: this file is written locally by this script, not downloaded.
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    torch.set_rng_state(checkpoint["torch_rng"].cpu())
    sample_generator.set_state(checkpoint["sampler_rng"].cpu())
    return checkpoint


def write_history(path, rows):
    temporary = path.with_suffix(".partial.csv")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("A", "B"),
                        help="A = frozen encoder; B = end-to-end fine-tuning")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Only for debugging; full training on CPU is very slow")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.patience < 1:
        parser.error("epochs, batch-size and patience must be positive")
    if args.accumulation_steps < 1 or not 0 <= args.num_workers <= 16:
        parser.error("accumulation-steps must be positive; num-workers must be 0-16")
    if args.smoke_test and args.resume:
        parser.error("Use --resume only for full training")

    model_path = model_path_or_error(args.model_root)
    records, dataset_report = scan_dataset(args.data_root, strict=True)
    if args.smoke_test:
        for split in ("train", "val"):
            records[split] = select_smoke_rows(records[split], 2)
        epochs = 1
    else:
        epochs = args.epochs

    run_dir = best_model_dir(args.mode, args.output_root.resolve(), args.smoke_test)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "last_checkpoint.pt").exists() and not args.resume:
        raise RuntimeError(
            f"Existing training state in {run_dir}. Use --resume for a full run; "
            "do not overwrite an existing run."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError("CUDA GPU not found. Check your GPU/PyTorch installation, "
                           "or use --allow-cpu only for a short smoke test.")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        print(f"Using GPU: {torch.cuda.get_device_name(0)}", flush=True)
    else:
        print("WARNING: Running on CPU (debugging only)", flush=True)

    set_random_seed(args.seed)
    processor = VideoMAEImageProcessor.from_pretrained(str(model_path), local_files_only=True)
    train_dataset = KTHClipDataset(records["train"], processor)
    val_dataset = KTHClipDataset(records["val"], processor)
    sample_generator = torch.Generator().manual_seed(args.seed)
    kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, generator=sample_generator, **kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **kwargs)

    model = create_model(model_path, args.mode, args.seed).to(device)
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    print(f"Mode {args.mode}: {trainable_count:,} trainable / {total_count:,} total parameters", flush=True)
    if args.mode == "A" and trainable_count > 100_000:
        raise RuntimeError("Frozen baseline unexpectedly has >100k trainable parameters")
    if args.mode == "B" and trainable_count < 1_000_000:
        raise RuntimeError("Full baseline unexpectedly has <1m trainable parameters")

    lr = args.lr if args.lr is not None else (1e-3 if args.mode == "A" else 2e-5)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr, weight_decay=args.weight_decay,
    )
    config_path = run_dir / "run_config.json"
    run_config = {
        "mode": args.mode,
        "description": "Classifier head only (frozen VideoMAE)" if args.mode == "A" else "Full VideoMAE fine-tuning",
        "pretrained_model": "MCG-NJU/videomae-base-finetuned-kinetics",
        "local_model": str(model_path),
        "data_root": str(args.data_root.resolve()),
        "dataset_report": dataset_report,
        "train_clips": len(train_dataset),
        "val_clips": len(val_dataset),
        "classes": list(CLASSES), "label2id": LABEL2ID,
        "frames_per_clip": 16,
        "preprocessing": "Aspect-preserving 224x224 black letterbox; HF pretrained normalization; no random augmentations",
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "epochs_requested": epochs,
        "learning_rate": lr, "weight_decay": args.weight_decay,
        "patience": args.patience, "seed": args.seed,
        "torch_version": torch.__version__,
        "device": str(device),
        "mixed_precision": "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32",
        "trainable_parameters": trainable_count,
        "total_parameters": total_count,
        "smoke_test": args.smoke_test,
        "test_used_during_training": False,
    }
    if args.resume:
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        immutable = ["mode", "classes", "frames_per_clip", "preprocessing", "seed", "batch_size",
                     "accumulation_steps", "learning_rate", "weight_decay", "train_clips", "val_clips"]
        mismatch = [key for key in immutable if saved_config.get(key) != run_config.get(key)]
        if mismatch:
            raise RuntimeError(f"Resume settings differ from original training: {mismatch}")
        checkpoint = load_checkpoint(run_dir, model, optimizer, device, sample_generator)
        start_epoch = int(checkpoint["epoch"]) + 1
        best_f1 = float(checkpoint["best_f1"])
        best_acc = float(checkpoint["best_acc"])
        best_epoch = int(checkpoint["best_epoch"])
        stale = int(checkpoint["stale"])
        history_file = run_dir / "history.csv"
        with history_file.open("r", encoding="utf-8", newline="") as stream:
            history = [row for row in csv.DictReader(stream) if int(row["epoch"]) < start_epoch]
        print(f"Resuming from epoch {start_epoch}", flush=True)
    else:
        write_json(config_path, run_config)
        start_epoch = 1
        best_f1, best_acc, best_epoch, stale = -1.0, -1.0, 0, 0
        history = []

    for epoch in range(start_epoch, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs} | mode={args.mode} | train={len(train_dataset)} val={len(val_dataset)}", flush=True)
        train_stats = train_epoch(model, train_loader, optimizer, device, args.mode, args.accumulation_steps)
        val_stats = eval_loop(model, val_loader, device)
        val_f1 = val_stats["macro_f1"]
        val_acc = val_stats["accuracy"]
        improved = val_f1 > best_f1 + 1e-8 or (abs(val_f1 - best_f1) <= 1e-8 and val_acc > best_acc + 1e-8)
        if improved:
            best_f1, best_acc, best_epoch, stale = val_f1, val_acc, epoch, 0
            destination = run_dir / "best_model"
            destination.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(destination), safe_serialization=True)
            processor.save_pretrained(str(destination))
            write_json(run_dir / "best_validation.json", {
                "best_epoch": best_epoch, "validation": val_stats,
                "selection_metric": "macro_f1, tie-breaker accuracy",
                "test_used": False,
            })
        else:
            stale += 1
        row = {
            "epoch": epoch,
            "train_loss": round(train_stats["train_loss"], 8),
            "train_accuracy": round(train_stats["train_accuracy"], 8),
            "val_loss": round(val_stats["loss"], 8),
            "val_accuracy": round(val_acc, 8),
            "val_macro_f1": round(val_f1, 8),
            "learning_rate": lr,
            "best_epoch": best_epoch,
            "is_best": improved,
        }
        history.append(row)
        write_history(run_dir / "history.csv", history)
        save_checkpoint(run_dir, epoch=epoch, model=model, optimizer=optimizer,
                        best_f1=best_f1, best_acc=best_acc, best_epoch=best_epoch,
                        stale=stale, sample_generator=sample_generator)
        print(f"Train loss {train_stats['train_loss']:.4f}, acc {train_stats['train_accuracy']:.4f} | "
              f"Val acc {val_acc:.4f}, macro-F1 {val_f1:.4f} | best epoch {best_epoch}", flush=True)
        if stale >= args.patience:
            print(f"Early stopping: no validation improvement in {stale} epochs", flush=True)
            break

    summary = {
        "mode": args.mode,
        "smoke_test": args.smoke_test,
        "epochs_finished": int(history[-1]["epoch"]) if history else start_epoch - 1,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_accuracy": best_acc,
        "best_checkpoint": str(run_dir / "best_model"),
        "test_evaluated": False,
    }
    write_json(run_dir / "training_summary.json", summary)
    print(f"\nFinished. Best validation model: {run_dir / 'best_model'}")
    print(f"Training history: {run_dir / 'history.csv'}")
    print("Test has NOT been evaluated. Run evaluate_videomae.py after training.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except torch.cuda.OutOfMemoryError as exc:
        sys.exit("CUDA OOM. Try --batch-size 2 and --accumulation-steps 2 for a NEW run; "
                 "or resume with the original batch size after freeing GPU memory. " + str(exc))
