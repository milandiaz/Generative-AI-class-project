#!/usr/bin/env python3
"""Compare final held-out test metrics for Baselines A and B.

Does not touch model weights or test predictions.
"""
import argparse
import csv
import json
from pathlib import Path

from videomae_common import OUTPUT_ROOT, best_model_dir, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    rows = []
    configs = []
    for mode in ("A", "B"):
        run = best_model_dir(mode, root)
        eval_path = run / "evaluation_test/metrics.json"
        conf_path = run / "run_config.json"
        if not eval_path.is_file() or not conf_path.is_file():
            raise FileNotFoundError(f"Train and evaluate baseline {mode} first: {eval_path}")
        metrics = json.loads(eval_path.read_text(encoding="utf-8"))
        config = json.loads(conf_path.read_text(encoding="utf-8"))
        configs.append(config)
        if metrics.get("split") != "test" or metrics.get("num_clips") != 432:
            raise RuntimeError(f"Unexpected evaluation split or count for mode {mode}")
        rows.append({
            "baseline": mode,
            "method": "Frozen backbone" if mode == "A" else "Full fine-tuning",
            "num_clips": metrics["num_clips"],
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
        })
    for key in ("data_root", "classes", "frames_per_clip", "preprocessing", "seed"):
        if configs[0][key] != configs[1][key]:
            raise RuntimeError(f"Different experiment settings for A and B: {key}")
    for config in configs:
        effective = config["batch_size"] * config["accumulation_steps"]
        config["effective_batch_size"] = effective
    if configs[0]["effective_batch_size"] != configs[1]["effective_batch_size"]:
        print("WARNING: A and B have different effective batch sizes.")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "AB_test_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "A": rows[0],
        "B": rows[1],
        "B_minus_A_accuracy": rows[1]["accuracy"] - rows[0]["accuracy"],
        "B_minus_A_macro_f1": rows[1]["macro_f1"] - rows[0]["macro_f1"],
        "same_test_split": True,
    }
    write_json(root / "AB_test_comparison.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
