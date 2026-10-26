"""Export approximate COCO/OpenPose-18 pose images from saved MediaPipe NPZ clips.

This is for visual inspection and testing only: confirm AnimateDiff's exact pose-
conditioning representation with your teammates before training or generation.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from download_model import output_dir, project_root

# COCO/OpenPose-18 order: nose, neck, right arm, left arm, right leg,
# left leg, eyes and ears. Mapping from MediaPipe BlazePose-33.
MAPPING = (0, None, 12, 14, 16, 11, 13, 15, 24, 26, 28, 23, 25, 27, 5, 2, 8, 7)
EDGES = (
    (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
)
COLORS = (
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0),
    (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85),
    (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
    (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255),
    (255, 0, 170),
)


def transform_pose(landmarks: np.ndarray) -> np.ndarray:
    """(33,5) normalized MediaPipe -> (18,3) XY + visibility."""
    out = np.full((18, 3), np.nan, dtype=np.float32)
    for i, source_index in enumerate(MAPPING):
        if source_index is not None:
            out[i] = landmarks[source_index, (0, 1, 3)]
    left, right = landmarks[11, (0, 1, 3)], landmarks[12, (0, 1, 3)]
    if np.isfinite(left).all() and np.isfinite(right).all():
        out[1, :2] = (left[:2] + right[:2]) / 2
        out[1, 2] = min(float(left[2]), float(right[2]))
    return out


def draw_map(landmarks: np.ndarray, original_size: tuple[int, int],
             size: int = 512, visibility_threshold: float = 0.35) -> np.ndarray:
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    width, height = int(original_size[0]), int(original_size[1])
    if width <= 0 or height <= 0:
        return canvas
    pose = transform_pose(landmarks)
    factor = min(size / width, size / height)
    fit_width, fit_height = width * factor, height * factor
    offset_x, offset_y = (size - fit_width) / 2, (size - fit_height) / 2
    xy = np.column_stack((offset_x + pose[:, 0] * fit_width, offset_y + pose[:, 1] * fit_height))
    valid = (
        np.isfinite(pose).all(axis=1) & (pose[:, 2] >= visibility_threshold)
        & (pose[:, 0] >= 0) & (pose[:, 0] <= 1)
        & (pose[:, 1] >= 0) & (pose[:, 1] <= 1)
    )
    for i, (a, b) in enumerate(EDGES):
        if valid[a] and valid[b]:
            cv2.line(canvas, tuple(np.rint(xy[a]).astype(int)), tuple(np.rint(xy[b]).astype(int)),
                     COLORS[i % len(COLORS)][::-1], max(2, size // 128), cv2.LINE_AA)
    for joint in range(18):
        if valid[joint]:
            cv2.circle(canvas, tuple(np.rint(xy[joint]).astype(int)), max(3, size // 128),
                       (255, 255, 255), -1, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lite", "full", "heavy"), default="full")
    parser.add_argument("--project-root", type=Path, default=project_root())
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--visibility-threshold", type=float, default=0.35)
    parser.add_argument("--force", action="store_true", help="Replace existing GENERATED pose-map images")
    args = parser.parse_args()
    if not (128 <= args.size <= 2048):
        parser.error("--size must be between 128 and 2048")
    if not 0 <= args.visibility_threshold <= 1:
        parser.error("--visibility-threshold must be between 0 and 1")
    root = args.project_root.expanduser().resolve()
    output_root = (args.output_root or output_dir(root, args.model)).expanduser().resolve()
    keypoints_dir = output_root / "keypoints"
    clips = sorted(keypoints_dir.glob("*/*/*.npz"))
    if not clips:
        parser.error(f"No keypoints to export: {keypoints_dir}. Run pose extraction first.")
    total, created, skipped = 0, 0, 0
    for i, npz_path in enumerate(clips, start=1):
        destination = output_root / "pose_maps" / npz_path.relative_to(keypoints_dir).with_suffix("")
        with np.load(npz_path, allow_pickle=False) as record:
            poses = record["landmarks_image"]
            names = record["frame_names"]
            sizes = record["image_sizes"]
            for frame_i in range(len(names)):
                target = destination / (Path(str(names[frame_i])).stem + ".png")
                total += 1
                if target.exists() and not args.force:
                    skipped += 1
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                pose_image = draw_map(poses[frame_i], tuple(sizes[frame_i]),
                                      args.size, args.visibility_threshold)
                temporary = target.with_suffix(".tmp.png")
                if not cv2.imwrite(str(temporary), pose_image):
                    raise RuntimeError(f"Cannot write {temporary}")
                os.replace(temporary, target)
                created += 1
        if i % 100 == 0:
            print(f"Processed {i}/{len(clips)} keypoint clips", flush=True)
    summary = {
        "note": "Approximate OpenPose-18 rendering from MediaPipe 33 landmarks, NOT guaranteed drop-in for every ControlNet/AnimateDiff setup",
        "size": args.size,
        "visibility_threshold": args.visibility_threshold,
        "clips": len(clips), "total_maps": total,
        "created_maps": created, "reused_maps": skipped,
    }
    metadata_dir = output_root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "pose_map_export.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE: exported={created}, existing={skipped}; folder={output_root / 'pose_maps'}")


if __name__ == "__main__":
    main()
