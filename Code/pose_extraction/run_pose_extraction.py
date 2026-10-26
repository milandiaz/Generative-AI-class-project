"""Extract MediaPipe body poses from pre-extracted KTH frame clips.

Reads Dataset/frames/<split>/<action>/<clip>/<frame>.jpg without changing it.
Writes a separate data/preprocessing/kth_mediapipe_<model>_v1/ result directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Keep CPU resource use reasonable on shared workstations.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

from download_model import ensure_model, model_dir, output_dir, project_root, sha256_file

SCRIPT_VERSION = "1.1.0"
SPLITS = ("train", "val", "test")
SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png"}
FRAME_HEADERS = [
    "split", "action", "person_id", "scene_id", "repetition_id", "clip_id",
    "frame_index", "frame_name", "source_frame", "pose_detected",
    "mean_body_visibility", "min_arm_visibility", "arms_reliable", "error",
]
CLIP_HEADERS = [
    "split", "action", "person_id", "scene_id", "repetition_id", "clip_id",
    "num_frames", "detected_frames", "detection_rate", "reliable_arm_frames",
    "reliable_arm_rate", "mean_body_visibility", "keypoints_file", "preview_file",
]

# Edges used only for visualization; model landmarks are saved unchanged.
BODY_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19),
    (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20),
    (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25),
    (25, 27), (27, 29), (29, 31), (24, 26), (26, 28), (28, 30),
    (30, 32),
)
ARM_INDICES = (11, 12, 13, 14, 15, 16)
CLIP_RE = re.compile(r"^person(?P<person>\d+)_(?P<action>[a-z]+)_d(?P<scene>\d+)_r(?P<rep>\d+)$")


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def atomic_csv(path: Path, records: list[dict], headers: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.csv")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    os.replace(temp, path)


def discover_clips(input_root: Path) -> list[dict]:
    clips = []
    for split in SPLITS:
        base = input_root / split
        if not base.is_dir():
            continue
        for action_dir in sorted(path for path in base.iterdir() if path.is_dir()):
            for clip_dir in sorted(path for path in action_dir.iterdir() if path.is_dir()):
                images = sorted(
                    (f for f in clip_dir.iterdir()
                     if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGES),
                    key=lambda f: f.name,
                )
                if not images:
                    continue
                match = CLIP_RE.match(clip_dir.name)
                if not match or match.group("action") != action_dir.name:
                    raise ValueError(f"Unexpected KTH clip directory: {clip_dir}")
                clips.append({
                    "split": split, "action": action_dir.name,
                    "person_id": int(match.group("person")),
                    "scene_id": int(match.group("scene")),
                    "repetition_id": int(match.group("rep")),
                    "clip_id": clip_dir.name, "directory": clip_dir,
                    "images": images,
                })
    if not clips:
        raise FileNotFoundError(f"No KTH clips found below: {input_root}")

    # Safety check: the same subject must not appear in multiple splits.
    seen = defaultdict(set)
    for clip in clips:
        seen[clip["person_id"]].add(clip["split"])
    overlap = {pid: sorted(parts) for pid, parts in seen.items() if len(parts) > 1}
    if overlap:
        raise ValueError(f"Person-level train/val/test leakage detected: {overlap}")
    return clips


def make_signature(clip: dict) -> str:
    digest = hashlib.sha256()
    for f in clip["images"]:
        info = f.stat()
        digest.update(f"{f.name}|{info.st_size}|{info.st_mtime_ns}\n".encode("utf-8"))
    return digest.hexdigest()


def rel_to(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def to_landmarks(items: list) -> np.ndarray:
    result = np.full((33, 5), np.nan, dtype=np.float32)
    for i, item in enumerate(items[:33]):
        for j, key in enumerate(("x", "y", "z", "visibility", "presence")):
            value = getattr(item, key, None)
            if value is not None:
                result[i, j] = float(value)
    return result


def stats(image_landmarks: np.ndarray, visibility_threshold: float) -> tuple[float | None, float | None, bool]:
    visible = image_landmarks[11:33, 3]
    mean = float(np.nanmean(visible)) if np.isfinite(visible).any() else None
    arms = image_landmarks[list(ARM_INDICES), :]
    arms_finite = bool(np.isfinite(arms[:, (0, 1, 3)]).all())
    arm_min = float(np.min(arms[:, 3])) if arms_finite else None
    in_view = bool(np.all((arms[:, :2] >= 0.0) & (arms[:, :2] <= 1.0))) if arms_finite else False
    reliable = bool(arms_finite and in_view and arm_min >= visibility_threshold)
    return mean, arm_min, reliable


def draw_overlay(image: np.ndarray, pose: np.ndarray, detected: bool, frame_label: str,
                 visibility_threshold: float, output_size=(320, 240)) -> np.ndarray:
    width, height = output_size
    view = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    if detected:
        # Normalized XY remains valid after resizing the image.
        coords = pose[:, :2]
        valid = (
            np.isfinite(coords).all(axis=1)
            & np.isfinite(pose[:, 3])
            & (pose[:, 3] >= visibility_threshold)
            & (coords[:, 0] >= 0) & (coords[:, 0] <= 1)
            & (coords[:, 1] >= 0) & (coords[:, 1] <= 1)
        )
        xy = np.column_stack((coords[:, 0] * (width - 1), coords[:, 1] * (height - 1)))
        for a, b in BODY_EDGES:
            if valid[a] and valid[b]:
                cv2.line(view, tuple(xy[a].astype(int)), tuple(xy[b].astype(int)), (0, 230, 255), 2, cv2.LINE_AA)
        for i in range(33):
            if valid[i]:
                color = (50, 50, 255) if i in ARM_INDICES else (50, 250, 50)
                cv2.circle(view, tuple(xy[i].astype(int)), 3, color, -1, cv2.LINE_AA)
    text_color = (50, 230, 70) if detected else (50, 50, 255)
    cv2.rectangle(view, (0, 0), (width, 22), (0, 0, 0), -1)
    cv2.putText(view, frame_label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.47, text_color, 1, cv2.LINE_AA)
    return view


def make_montage(images: list[np.ndarray]) -> np.ndarray:
    if not images:
        return np.zeros((240, 320, 3), dtype=np.uint8)
    tile_h, tile_w = images[0].shape[:2]
    cols, rows = 4, (len(images) + 3) // 4
    canvas = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    for i, im in enumerate(images):
        y, x = divmod(i, cols)
        canvas[y * tile_h:(y + 1) * tile_h, x * tile_w:(x + 1) * tile_w] = im
    return canvas


def save_jpeg(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.jpg")
    if not cv2.imwrite(str(temp), image, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"Could not write preview: {temp}")
    os.replace(temp, path)


def save_video(path: Path, images: list[np.ndarray], fps: float = 4.0) -> None:
    if not images:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.mp4")
    height, width = images[0].shape[:2]
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not create MP4 preview; check OpenCV FFmpeg support")
    try:
        for frame in images:
            writer.write(frame)
    finally:
        writer.release()
    os.replace(temp, path)


def clip_paths(output_root: Path, clip: dict) -> tuple[Path, Path, Path, Path]:
    group = Path(clip["split"]) / clip["action"]
    clip_id = clip["clip_id"]
    return (
        output_root / "keypoints" / group / f"{clip_id}.npz",
        output_root / "visualizations" / group / f"{clip_id}_montage.jpg",
        output_root / "metadata" / "per_clip" / group / f"{clip_id}.json",
        output_root / "visualizations" / group / f"{clip_id}_preview.mp4",
    )


def clip_is_complete(clip: dict, output_root: Path, configuration: str, want_video: bool) -> bool:
    npz_path, preview_path, record_path, video_path = clip_paths(output_root, clip)
    if not (npz_path.exists() and preview_path.exists() and record_path.exists()):
        return False
    if want_video and not video_path.exists():
        return False
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        return record.get("config_signature") == configuration and record.get("input_signature") == make_signature(clip)
    except (OSError, ValueError):
        return False


def run_clip(clip: dict, detector, mp, output_root: Path, root: Path, configuration: str,
             visibility_threshold: float, input_scale: int, save_preview_videos: bool) -> dict:
    npz_path, preview_path, record_path, video_path = clip_paths(output_root, clip)
    image_points, world_points, present, sizes = [], [], [], []
    preview_images, frames = [], []
    group = {name: clip[name] for name in ("split", "action", "person_id", "scene_id", "repetition_id", "clip_id")}
    for index, frame_path in enumerate(clip["images"]):
        image_lm = np.full((33, 5), np.nan, dtype=np.float32)
        world_lm = np.full((33, 5), np.nan, dtype=np.float32)
        found, mean, arm_min, arms_reliable, error = False, None, None, False, ""
        image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if image is None:
            error = "cannot_read_frame"
            image = np.zeros((120, 160, 3), dtype=np.uint8)
        else:
            try:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                if input_scale != 1:
                    rgb = cv2.resize(rgb, None, fx=input_scale, fy=input_scale, interpolation=cv2.INTER_CUBIC)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                result = detector.detect(mp_image)
                if result.pose_landmarks:
                    found = True
                    image_lm = to_landmarks(result.pose_landmarks[0])
                    if result.pose_world_landmarks:
                        world_lm = to_landmarks(result.pose_world_landmarks[0])
                    mean, arm_min, arms_reliable = stats(image_lm, visibility_threshold)
            except Exception as exception:
                error = f"{type(exception).__name__}: {str(exception)[:180]}"

        h, w = image.shape[:2]
        image_points.append(image_lm)
        world_points.append(world_lm)
        present.append(found)
        sizes.append((w, h))
        label = f"{frame_path.name}: {'POSE' if found else 'NO POSE'}"
        preview_images.append(draw_overlay(image, image_lm, found, label, visibility_threshold))
        frames.append({
            **group, "frame_index": index, "frame_name": frame_path.name,
            "source_frame": rel_to(frame_path, root), "pose_detected": int(found),
            "mean_body_visibility": round(mean, 5) if mean is not None else "",
            "min_arm_visibility": round(arm_min, 5) if arm_min is not None else "",
            "arms_reliable": int(arms_reliable), "error": error,
        })

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    temp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        str(temp_npz),
        landmarks_image=np.stack(image_points),  # (N, 33, 5): x, y, z, visibility, presence
        landmarks_world=np.stack(world_points),  # (N, 33, 5), XYZ in meters if provided
        pose_detected=np.asarray(present, dtype=np.bool_),
        image_sizes=np.asarray(sizes, dtype=np.int32),  # (N, 2): width, height
        frame_names=np.asarray([p.name for p in clip["images"]]),
        source_frames=np.asarray([rel_to(p, root) for p in clip["images"]]),
    )
    os.replace(temp_npz, npz_path)
    save_jpeg(preview_path, make_montage(preview_images))
    if save_preview_videos:
        save_video(video_path, preview_images)

    total = len(frames)
    detected = sum(int(item["pose_detected"]) for item in frames)
    reliable = sum(int(item["arms_reliable"]) for item in frames)
    visibility_values = [float(item["mean_body_visibility"]) for item in frames if item["mean_body_visibility"] != ""]
    record = {
        **group,
        "config_signature": configuration,
        "input_signature": make_signature(clip),
        "num_frames": total,
        "detected_frames": detected,
        "detection_rate": round(detected / total, 5),
        "reliable_arm_frames": reliable,
        "reliable_arm_rate": round(reliable / total, 5),
        "mean_body_visibility": round(sum(visibility_values) / len(visibility_values), 5) if visibility_values else "",
        "keypoints_file": rel_to(npz_path, root),
        "preview_file": rel_to(preview_path, root),
        "frames": frames,
    }
    # Write the checkpoint last, so interrupted runs do not appear complete.
    atomic_json(record_path, record)
    return record


def rebuild_metadata(all_clips: list[dict], input_root: Path, output_root: Path, root: Path,
                     config: dict, config_signature: str) -> dict:
    frame_records, clip_records = [], []
    breakdown: dict[str, dict[str, int]] = defaultdict(lambda: {"clips": 0, "frames": 0, "detected": 0, "arms_reliable": 0})
    for clip in all_clips:
        npz_path, preview_path, record_path, _ = clip_paths(output_root, clip)
        if not (npz_path.exists() and preview_path.exists() and record_path.exists()):
            continue
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if record.get("config_signature") != config_signature or record.get("input_signature") != make_signature(clip):
            continue
        clip_records.append({k: record.get(k, "") for k in CLIP_HEADERS})
        frame_records.extend(record.get("frames", []))
        stat = breakdown[f"{clip['split']}/{clip['action']}"]
        stat["clips"] += 1
        stat["frames"] += record["num_frames"]
        stat["detected"] += record["detected_frames"]
        stat["arms_reliable"] += record["reliable_arm_frames"]

    metadata = output_root / "metadata"
    atomic_csv(metadata / "frames.csv", frame_records, FRAME_HEADERS)
    atomic_csv(metadata / "clips.csv", clip_records, CLIP_HEADERS)
    total = len(frame_records)
    total_detected = sum(int(r["pose_detected"]) for r in frame_records)
    total_reliable = sum(int(r["arms_reliable"]) for r in frame_records)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_root": rel_to(input_root, root),
        "output_root": rel_to(output_root, root),
        "expected_clips": len(all_clips),
        "expected_frames": sum(len(c["images"]) for c in all_clips),
        "completed_clips": len(clip_records),
        "completed_frames": total,
        "pose_detected_frames": total_detected,
        "pose_detection_rate": round(total_detected / total, 5) if total else None,
        "reliable_arm_frames": total_reliable,
        "reliable_arm_rate": round(total_reliable / total, 5) if total else None,
        "by_split_action": dict(sorted(breakdown.items())),
        "config": config,
    }
    atomic_json(metadata / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("test", "all"), default="test", help="test = one clip per action from train; all = every clip")
    parser.add_argument("--model", choices=("lite", "full", "heavy"), default="full")
    parser.add_argument("--project-root", type=Path, default=project_root())
    parser.add_argument("--input-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--visibility-threshold", type=float, default=0.35)
    parser.add_argument("--detection-confidence", type=float, default=0.5)
    parser.add_argument("--presence-confidence", type=float, default=0.5)
    parser.add_argument("--input-scale", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--save-preview-videos", action="store_true", help="Save MP4 preview clips (additional disk use)")
    parser.add_argument("--force", action="store_true", help="Reprocess clips and replace existing GENERATED outputs")
    args = parser.parse_args()
    if not (0 <= args.visibility_threshold <= 1 and 0 <= args.detection_confidence <= 1 and 0 <= args.presence_confidence <= 1):
        parser.error("Confidence thresholds must lie between 0 and 1")

    root = args.project_root.expanduser().resolve()
    inputs = (args.input_root or root / "Dataset" / "frames").expanduser().resolve()
    outputs = (args.output_root or output_dir(root, args.model)).expanduser().resolve()
    if not inputs.exists():
        parser.error(f"Frames folder is missing: {inputs}")
    if inputs == outputs or inputs in outputs.parents or outputs in inputs.parents:
        parser.error("Input and output folders must be separate")
    all_clips = discover_clips(inputs)
    wanted = (
        [next(c for c in all_clips if c["split"] == "train" and c["action"] == action)
         for action in sorted({c["action"] for c in all_clips if c["split"] == "train"})]
        if args.stage == "test" else all_clips
    )
    print(f"Input clips: {len(all_clips)}; selected for {args.stage}: {len(wanted)}", flush=True)
    print(f"Output (only generated files): {outputs}", flush=True)

    # Downloading the model is the only part that needs internet access.
    models = (args.model_dir or model_dir(root)).expanduser().resolve()
    model_path = ensure_model(args.model, models)
    config = {
        "script_version": SCRIPT_VERSION, "model": args.model,
        "input_root": str(inputs),
        "model_sha256": sha256_file(model_path),
        "model_path": rel_to(model_path, root),
        "visibility_threshold": args.visibility_threshold,
        "detection_confidence": args.detection_confidence,
        "presence_confidence": args.presence_confidence,
        "input_scale": args.input_scale,
        "running_mode": "IMAGE (independent frames; no synthetic timestamps)",
        "coordinate_columns": ["x", "y", "z", "visibility", "presence"],
        "landmarks_per_frame": 33,
        "pose_detected_definition": "MediaPipe returned at least one pose",
        "arms_reliable_definition": "Shoulders, elbows and wrists: visible >= threshold and in image bounds",
    }
    config_signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()

    # Import late, so basic file checks are possible without installing MediaPipe.
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=args.detection_confidence,
        min_pose_presence_confidence=args.presence_confidence,
    )
    completed, skipped = 0, 0
    with vision.PoseLandmarker.create_from_options(options) as detector:
        for i, clip in enumerate(wanted, start=1):
            if not args.force and clip_is_complete(clip, outputs, config_signature, args.save_preview_videos):
                skipped += 1
                continue
            record = run_clip(
                clip, detector, mp, outputs, root, config_signature,
                args.visibility_threshold, args.input_scale, args.save_preview_videos,
            )
            completed += 1
            print(
                f"[{i}/{len(wanted)}] {clip['split']}/{clip['action']}/{clip['clip_id']} "
                f"detected {record['detected_frames']}/{record['num_frames']} "
                f"(reliable arms {record['reliable_arm_frames']})",
                flush=True,
            )
            # Durable summary after each clip, so the operation can be resumed.
            if completed % 25 == 0:
                print(f"Checkpoint: {completed} new clips; {skipped} reused", flush=True)

    summary = rebuild_metadata(all_clips, inputs, outputs, root, config, config_signature)
    print(
        f"DONE: new={completed}, reused={skipped}; "
        f"completed clips={summary['completed_clips']}/{summary['expected_clips']}; "
        f"detected frames={summary['pose_detected_frames']}/{summary['completed_frames']}",
        flush=True,
    )
    print(f"Summary: {outputs / 'metadata' / 'summary.json'}")
    print(f"Previews: {outputs / 'visualizations'}")
    if args.stage == "test":
        print("Review the three montages before running --stage all.")


if __name__ == "__main__":
    main()
