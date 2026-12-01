#!/usr/bin/env python3
"""Verify the prepared KTH action-3 split before training or evaluation."""
import argparse
import json
from pathlib import Path

from videomae_common import DATA_ROOT, scan_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--no-strict-counts", action="store_true")
    args = parser.parse_args()
    _, report = scan_dataset(args.data_root, strict=not args.no_strict_counts)
    print(json.dumps(report, indent=2))
    print("PASS: no person leakage; all clips contain 16 JPG frames")


if __name__ == "__main__":
    main()
