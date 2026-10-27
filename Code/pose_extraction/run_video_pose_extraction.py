"""Extract MediaPipe body poses directly from synthesized MP4 clips.

No intermediate JPG extraction is necessary. Existing team files are never modified.
Each video gets a new VIDEO-mode tracker, and outputs are checkpointed per video.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

from download_model import ensure_model, model_dir, project_root, sha256_file

VERSION = "1.0.0"
FILENAME_PATTERN = re.compile(
    r"^animatediff_(?P<generation_id>\d+)_person(?P<person_id>\d+)_"
    r"(?P<action>[a-z]+)_d(?P<scene_id>\d+)_w(?P<window_id>\d+)$"
)
SPLITS = ("train", "val", "test")
ARM_IDS = (11, 12, 13, 14, 15, 16)
BODY_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19),
    (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20),
    (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25),
    (25, 27), (27, 29), (27, 31), (29, 31), (24, 26), (26, 28),
    (28, 30), (28, 32), (30, 32),
]
CLIP_COLUMNS = [
    "file", "action", "person_id", "source_split", "scene_id", "window_id",
    "generation_id", "fps", "width", "height", "frames", "detected_frames",
    "detection_rate", "reliable_arm_frames", "reliable_arm_rate",
    "keypoints_file", "montage_file", "overlay_video_file",
]
FRAME_COLUMNS = [
    "file", "action", "person_id", "source_split", "frame_index",
    "timestamp_ms", "pose_detected", "arm_reliable", "mean_visibility", "min_arm_visibility",
]


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(path: Path, records: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def split_mapping(root: Path) -> dict[int, str]:
    """Match synthetic filename person IDs to the existing source KTH split."""
    frames_root = root / "Dataset" / "frames"
    mapping: dict[int, str] = {}
    for split in SPLITS:
        base = frames_root / split
        if not base.is_dir():
            continue
        for action_dir in sorted(base.iterdir()):
            if not action_dir.is_dir():
                continue
            for clip_dir in action_dir.iterdir():
                if not clip_dir.is_dir():
                    continue
                match = re.match(r"^person(\d+)_", clip_dir.name)
                if not match:
                    continue
                person = int(match.group(1))
                previous = mapping.get(person)
                if previous is not None and previous != split:
                    raise ValueError(
                        f"Source person {person} appears in both {previous} and {split}"
                    )
                mapping[person] = split
    return mapping


def discover_videos(folder: Path, mapping: dict[int, str]) -> list[dict]:
    videos = []
    for path in sorted(folder.glob("*.mp4")):
        match = FILENAME_PATTERN.fullmatch(path.stem)
        if not match:
            raise ValueError(f"Unexpected generated filename: {path.name}")
        parts = {key: (int(value) if key != "action" else value)
                 for key, value in match.groupdict().items()}
        person = parts["person_id"]
        videos.append({
            "path": path, "source_split": mapping.get(person, "unknown"), **parts
        })
    if not videos:
        raise FileNotFoundError(f"No MP4 files found in: {folder}")
    return videos


def signature(clip: dict, config_sha: str) -> str:
    f = clip["path"].stat()
    return hashlib.sha256(
        f"{clip['path']}|{f.st_size}|{f.st_mtime_ns}|{config_sha}".encode("utf-8")
    ).hexdigest()


def output_paths(root: Path, clip: dict) -> dict[str, Path]:
    category = Path(clip["source_split"]) / clip["action"]
    stem = clip["path"].stem
    return {
        "keypoints": root / "keypoints" / category / f"{stem}.npz",
        "montage": root / "visualizations" / category / f"{stem}_montage.jpg",
        "overlay": root / "visualizations" / category / f"{stem}_overlay.mp4",
        "record": root / "metadata" / "records" / f"{stem}.json",
    }


def completed(paths: dict[str, Path], sig: str, need_video: bool) -> bool:
    if not all(paths[k].is_file() for k in ("keypoints", "montage", "record")):
        return False
    if need_video and not paths["overlay"].is_file():
        return False
    try:
        return json.loads(paths["record"].read_text(encoding="utf-8"))["signature"] == sig
    except (OSError, ValueError, KeyError):
        return False


def keypoint_array(landmarks: list) -> np.ndarray:
    arr = np.full((33, 5), np.nan, dtype=np.float32)
    for i, lm in enumerate(landmarks[:33]):
        for j, attr in enumerate(("x", "y", "z", "visibility", "presence")):
            value = getattr(lm, attr, None)
            if value is not None:
                arr[i, j] = float(value)
    return arr


def body_stats(points: np.ndarray, threshold: float) -> tuple[float | None, float | None, bool]:
    vis = points[11:, 3]
    mean = float(np.nanmean(vis)) if np.isfinite(vis).any() else None
    arms = points[list(ARM_IDS)]
    valid = bool(np.isfinite(arms[:, [0, 1, 3]]).all())
    min_arm = float(np.min(arms[:, 3])) if valid else None
    in_frame = bool(np.all((arms[:, :2] >= 0) & (arms[:, :2] <= 1))) if valid else False
    reliable = bool(valid and in_frame and min_arm >= threshold)
    return mean, min_arm, reliable


def draw_pose(frame: np.ndarray, points: np.ndarray) -> np.ndarray:
    result = frame.copy()
    height, width = result.shape[:2]
    locations = []
    for point in points:
        x, y, visibility = float(point[0]), float(point[1]), float(point[3])
        if np.isfinite([x, y, visibility]).all() and visibility >= 0.20 \
                and 0 <= x <= 1 and 0 <= y <= 1:
            locations.append((int(round(x * (width - 1))), int(round(y * (height - 1)))))
        else:
            locations.append(None)
    for left, right in BODY_EDGES:
        if locations[left] is not None and locations[right] is not None:
            cv2.line(result, locations[left], locations[right], (0, 215, 255), 2, cv2.LINE_AA)
    for i, loc in enumerate(locations):
        if loc is not None:
            color = (0, 255, 0) if i in ARM_IDS else (255, 180, 0)
            cv2.circle(result, loc, 3, color, -1, cv2.LINE_AA)
    return result


def montage(previews: list[np.ndarray], text: str) -> np.ndarray:
    tile_width, tile_height = 256, 192
    canvas = np.full((4 * tile_height + 40, 4 * tile_width, 3), 24, np.uint8)
    cv2.putText(canvas, text[:80], (12, 27), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (245, 245, 245), 1, cv2.LINE_AA)
    for i, frame in enumerate(previews[:16]):
        thumb = cv2.resize(frame, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
        y = 40 + (i // 4) * tile_height
        x = (i % 4) * tile_width
        canvas[y:y + tile_height, x:x + tile_width] = thumb
        cv2.putText(canvas, str(i), (x + 5, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


@contextmanager
def video_detector(model_path: Path, args: argparse.Namespace):
    import mediapipe as mp
    from mediapipe.tasks import python as tasks_python
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(
        base_options=tasks_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=args.detection_confidence,
        min_pose_presence_confidence=args.presence_confidence,
        min_tracking_confidence=args.tracking_confidence,
    )
    # New tracker for each independent video; timestamps restart at 0.
    with vision.PoseLandmarker.create_from_options(options) as detector:
        yield mp, detector


def process_one(clip: dict, output: Path, model_path: Path, config_sha: str,
                args: argparse.Namespace, save_video: bool) -> dict:
    paths = output_paths(output, clip)
    sig = signature(clip, config_sha)
    if not args.force and completed(paths, sig, save_video):
        return json.loads(paths["record"].read_text(encoding="utf-8"))

    src = clip["path"]
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {src}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps < 1:
        cap.release()
        raise RuntimeError(f"Invalid FPS in {src}: {fps}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Invalid resolution in {src}: {width}x{height}")

    for key in ("keypoints", "montage", "overlay", "record"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
    video_tmp = paths["overlay"].with_suffix(".tmp.mp4")
    writer = None
    if save_video:
        writer = cv2.VideoWriter(str(video_tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("OpenCV could not create an MP4 preview. Check codec support.")

    timestamps, image_points, world_points, detected, arms, previews, records = [], [], [], [], [], [], []
    try:
        with video_detector(model_path, args) as (mp, detector):
            frame_index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                # Actual presentation timestamps are evenly spaced for these CFR clips.
                t_ms = int(round(1000.0 * frame_index / fps))
                if timestamps and t_ms <= timestamps[-1]:
                    t_ms = timestamps[-1] + 1
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), t_ms
                )
                is_detected = bool(result.pose_landmarks)
                xy = keypoint_array(result.pose_landmarks[0]) if is_detected else keypoint_array([])
                xyz = (keypoint_array(result.pose_world_landmarks[0])
                       if result.pose_world_landmarks else keypoint_array([]))
                mean, minimum, reliable = body_stats(xy, args.visibility_threshold)
                timestamps.append(t_ms)
                image_points.append(xy)
                world_points.append(xyz)
                detected.append(is_detected)
                arms.append(reliable)
                overlay = draw_pose(frame, xy)
                if len(previews) < 16:
                    previews.append(overlay)
                if writer is not None:
                    writer.write(overlay)
                records.append({
                    "file": src.name, "action": clip["action"],
                    "person_id": clip["person_id"], "source_split": clip["source_split"],
                    "frame_index": frame_index, "timestamp_ms": t_ms,
                    "pose_detected": int(is_detected), "arm_reliable": int(reliable),
                    "mean_visibility": mean, "min_arm_visibility": minimum,
                })
                frame_index += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if not timestamps:
        raise RuntimeError(f"No video frames decoded: {src}")

    npz_tmp = paths["keypoints"].with_suffix(".tmp.npz")
    np.savez_compressed(
        str(npz_tmp),
        image_landmarks=np.asarray(image_points, dtype=np.float32),
        world_landmarks=np.asarray(world_points, dtype=np.float32),
        timestamp_ms=np.asarray(timestamps, dtype=np.int64),
        pose_detected=np.asarray(detected, dtype=np.bool_),
        arms_reliable=np.asarray(arms, dtype=np.bool_),
    )
    os.replace(npz_tmp, paths["keypoints"])
    montage_tmp = paths["montage"].with_suffix(".tmp.jpg")
    if not cv2.imwrite(str(montage_tmp), montage(previews, src.stem)):
        raise RuntimeError(f"Cannot write montage: {montage_tmp}")
    os.replace(montage_tmp, paths["montage"])
    if writer is not None:
        os.replace(video_tmp, paths["overlay"])

    summary = {
        "file": src.name, "action": clip["action"], "person_id": clip["person_id"],
        "source_split": clip["source_split"], "scene_id": clip["scene_id"],
        "window_id": clip["window_id"], "generation_id": clip["generation_id"],
        "fps": fps, "width": width, "height": height,
        "frames": len(timestamps), "detected_frames": sum(detected),
        "detection_rate": sum(detected) / len(timestamps),
        "reliable_arm_frames": sum(arms),
        "reliable_arm_rate": sum(arms) / len(timestamps),
        "keypoints_file": relative(paths["keypoints"], output),
        "montage_file": relative(paths["montage"], output),
        "overlay_video_file": (relative(paths["overlay"], output)
                               if paths["overlay"].is_file() else ""),
    }
    atomic_json(paths["record"], {"signature": sig, "summary": summary, "frames": records})
    return {"signature": sig, "summary": summary, "frames": records}


def build_summary(videos: list[dict], output: Path, config_sha: str) -> dict:
    video_rows, frame_rows = [], []
    from collections import Counter
    class_count, source_split_count = Counter(), Counter()
    for item in videos:
        record_path = output_paths(output, item)["record"]
        if not record_path.is_file():
            continue
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record["signature"] != signature(item, config_sha):
                continue
        except (OSError, ValueError, KeyError):
            continue
        row = record["summary"]
        video_rows.append(row)
        frame_rows.extend(record["frames"])
        class_count[row["action"]] += 1
        source_split_count[row["source_split"]] += 1

    atomic_csv(output / "metadata" / "videos.csv", video_rows, CLIP_COLUMNS)
    atomic_csv(output / "metadata" / "frames.csv", frame_rows, FRAME_COLUMNS)
    summary = {
        "total_videos_found": len(videos), "completed_videos": len(video_rows),
        "completed_frames": sum(int(r["frames"]) for r in video_rows),
        "detected_frames": sum(int(r["detected_frames"]) for r in video_rows),
        "reliable_arm_frames": sum(int(r["reliable_arm_frames"]) for r in video_rows),
        "by_action": dict(sorted(class_count.items())),
        "by_source_split": dict(sorted(source_split_count.items())),
        "note": "source_split uses KTH person IDs; it does not validate generative provenance.",
    }
    if summary["completed_frames"]:
        summary["pose_detection_rate"] = summary["detected_frames"] / summary["completed_frames"]
        summary["reliable_arm_rate"] = summary["reliable_arm_frames"] / summary["completed_frames"]
    atomic_json(output / "metadata" / "summary.json", summary)
    return summary


def main() -> None:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("test", "all"), default="test")
    parser.add_argument("--video", type=Path, help="Process one specific MP4, overriding --stage")
    parser.add_argument("--input-dir", type=Path, default=root / "data/synthetic/animatediff_v1/videos")
    parser.add_argument("--output-dir", type=Path, default=root / "data/preprocessing/animatediff_mediapipe_full_v1")
    parser.add_argument("--model", choices=("lite", "full", "heavy"), default="full")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--save-overlay-videos", action="store_true", help="Save MP4 overlays for all videos")
    parser.add_argument("--detection-confidence", type=float, default=0.5)
    parser.add_argument("--presence-confidence", type=float, default=0.5)
    parser.add_argument("--tracking-confidence", type=float, default=0.5)
    parser.add_argument("--visibility-threshold", type=float, default=0.5)
    parser.add_argument("--force", action="store_true", help="Recompute previously completed videos")
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    input_dir = args.input_dir.expanduser().resolve()
    split_by_person = split_mapping(root)
    videos = discover_videos(input_dir, split_by_person)
    if args.video:
        requested = args.video.expanduser().resolve()
        selected = [v for v in videos if v["path"].resolve() == requested]
        if not selected:
            parser.error(f"--video must be one of the MP4 files in {input_dir}: {requested}")
    else:
        selected = videos[:1] if args.stage == "test" else videos
    save_video = args.save_overlay_videos or args.stage == "test" or bool(args.video)

    model_path = ensure_model(args.model, args.model_dir or model_dir(root))
    configuration = {
        "version": VERSION, "model": args.model, "model_sha256": sha256_file(model_path),
        "running_mode": "VIDEO", "num_poses": 1,
        "detection_confidence": args.detection_confidence,
        "presence_confidence": args.presence_confidence,
        "tracking_confidence": args.tracking_confidence,
        "visibility_threshold": args.visibility_threshold,
        "input_dir": str(input_dir),
        "landmark_fields": ["x", "y", "z", "visibility", "presence"],
        "landmarks_per_frame": 33,
    }
    config_sha = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode("utf-8")).hexdigest()
    print(f"Selected {len(selected)} of {len(videos)} videos. Output: {output}", flush=True)
    failures = []
    for i, clip in enumerate(selected, 1):
        try:
            paths = output_paths(output, clip)
            if not args.force and completed(paths, signature(clip, config_sha), save_video):
                print(f"[{i}/{len(selected)}] REUSED {clip['path'].name}", flush=True)
                continue
            record = process_one(clip, output, model_path, config_sha, args, save_video)
            summary = record["summary"]
            print(f"[{i}/{len(selected)}] {clip['path'].name}: "
                  f"pose {summary['detected_frames']}/{summary['frames']}, "
                  f"arms reliable {summary['reliable_arm_frames']}", flush=True)
            if args.stage == "test" or args.video:
                print(f"Montage: {paths['montage']}")
                print(f"Overlay MP4: {paths['overlay']}")
        except Exception as exc:
            print(f"ERROR {clip['path'].name}: {exc}", flush=True)
            failures.append((clip["path"].name, str(exc)))
            if args.stage == "test" or args.video:
                raise
    stats = build_summary(videos, output, config_sha)
    print("Metadata:", output / "metadata" / "summary.json", flush=True)
    print("Completed:", stats["completed_videos"], "/", stats["total_videos_found"], flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} videos failed; rerun after addressing errors.")


if __name__ == "__main__":
    main()
