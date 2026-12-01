#!/usr/bin/env python3
"""Prepare KTH walking/jogging/running 16-frame clips for VideoMAE.

This script only ADDS files under data/preprocessing/kth_action3_v1/.
It imports but never edits the existing Code/extract_frames.py.

Run from any directory:
    python Code/videomae_baseline/prepare_kth_action3.py --check-inputs
    python Code/videomae_baseline/prepare_kth_action3.py --smoke-test
    python Code/videomae_baseline/prepare_kth_action3.py
    python Code/videomae_baseline/prepare_kth_action3.py --verify-only
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

ACTIONS = ("walking", "jogging", "running")
FRAMES_PER_CLIP = 16
EXPECTED_SOURCE_VIDEOS = 300
EXPECTED_CLIPS = 1200
FIELDS = (
    "split", "action", "person_id", "scene", "video_id", "repetition", "clip_id",
    "start_frame", "end_frame", "sampled_frame_ids", "frame_directory", "status", "error",
)


def load_existing_extractor(root: Path):
    source_file = root / "Code" / "extract_frames.py"
    if not source_file.is_file():
        raise FileNotFoundError(f"Missing teammate extractor: {source_file}")
    spec = importlib.util.spec_from_file_location("team_extract_frames_readonly", source_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load teammate's parser: {source_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # A temporary in-memory setting, never written to Code/extract_frames.py.
    module.CLASSES = set(ACTIONS)
    return module


def create_tasks(extractor, annotation_file: Path, output_root: Path):
    sequences = extractor.parse_sequences(str(annotation_file))
    tasks = []
    for video_id, spans in sorted(sequences.items()):
        match = re.fullmatch(r"person(\d+)_(walking|jogging|running)_d(\d+)", video_id)
        if match is None:
            raise ValueError(f"Unexpected annotation video ID: {video_id}")
        person, action, scene = match.groups()
        person_id = int(person)
        if person_id not in range(1, 26):
            raise ValueError(f"Unexpected KTH person ID: {video_id}")
        split = extractor.split_for(person_id)
        for repetition, (start, end) in enumerate(spans):
            if start < 1 or end < start:
                raise ValueError(f"Invalid annotated frame range {start}-{end}: {video_id}")
            sample_ids = extractor.pick_frames(start, end, "clip")
            if len(sample_ids) != FRAMES_PER_CLIP or any(x < start or x > end for x in sample_ids):
                raise ValueError(f"Invalid sampled frames for {video_id}_r{repetition}")
            clip_id = f"{video_id}_r{repetition}"
            tasks.append({
                "split": split, "action": action, "person_id": f"person{person_id:02d}",
                "scene": f"d{scene}", "video_id": video_id, "repetition": repetition,
                "clip_id": clip_id, "start_frame": start, "end_frame": end,
                "sampled_frame_ids": sample_ids,
                "frame_directory": output_root / split / action / clip_id,
            })
    return tasks


def avi_path(input_root: Path, action: str, video_id: str) -> Path | None:
    folder = input_root / action
    for ext in ("_uncomp.avi", ".avi", "_uncomp.AVI", ".AVI"):
        candidate = folder / f"{video_id}{ext}"
        if candidate.is_file():
            return candidate
    return None


def completed_clip(folder: Path) -> bool:
    return all(
        (folder / f"{index:02d}.jpg").is_file()
        and (folder / f"{index:02d}.jpg").stat().st_size > 0
        for index in range(FRAMES_PER_CLIP)
    )


def selected_frames_from_video(path: Path, frame_ids: set[int]):
    """Stream-decode the AVI; retain requested frames only, not the whole video."""
    if not frame_ids:
        return {}
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"OpenCV could not open AVI: {path}")
    found = {}
    frame_no = 0
    until = max(frame_ids)
    try:
        while frame_no < until:
            ok, image = cap.read()
            if not ok:
                break
            frame_no += 1
            if frame_no in frame_ids:
                found[frame_no] = image
    finally:
        cap.release()
    missing = sorted(frame_ids.difference(found))
    if missing:
        raise RuntimeError(
            f"AVI stopped at decoded frame {frame_no}; missing requested frame(s) {missing[:8]}"
        )
    return found


def write_clip(folder: Path, sampled_ids: list[int], frames: dict):
    folder.mkdir(parents=True, exist_ok=True)
    for index, frame_no in enumerate(sampled_ids):
        destination = folder / f"{index:02d}.jpg"
        if destination.is_file() and destination.stat().st_size > 0:
            continue
        temporary = folder / f".{index:02d}.partial.jpg"
        if not cv2.imwrite(str(temporary), frames[frame_no]):
            raise RuntimeError(f"Could not save image: {temporary}")
        temporary.replace(destination)
    if not completed_clip(folder):
        raise RuntimeError(f"Clip is incomplete after writing: {folder}")


def make_preview(clip_dir: Path, destination: Path):
    """Save a 4x4 contact sheet for inspecting the 16 sampled frames."""
    import numpy as np
    cells = []
    for index in range(FRAMES_PER_CLIP):
        im = cv2.imread(str(clip_dir / f"{index:02d}.jpg"))
        if im is None:
            raise RuntimeError(f"Cannot read preview input in {clip_dir}")
        im = cv2.resize(im, (160, 120), interpolation=cv2.INTER_AREA)
        cv2.putText(im, f"{index:02d}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cells.append(im)
    sheet = np.vstack([np.hstack(cells[r * 4:(r + 1) * 4]) for r in range(4)])
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), sheet):
        raise RuntimeError(f"Cannot write montage {destination}")


def write_manifest(rows: list[dict], path: Path, root: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            item = row.copy()
            frame_dir = item["frame_directory"]
            try:
                item["frame_directory"] = str(frame_dir.relative_to(root))
            except ValueError:
                item["frame_directory"] = str(frame_dir)
            item["sampled_frame_ids"] = " ".join(map(str, row["sampled_frame_ids"]))
            writer.writerow(item)


def summarize(rows: list[dict], mode: str, output_root: Path, root: Path):
    complete = [r for r in rows if r["status"] in ("written", "reused")]
    report = {
        "mode": mode,
        "classes": list(ACTIONS),
        "frames_per_clip": FRAMES_PER_CLIP,
        "source_videos_considered": len(set(r["video_id"] for r in rows)),
        "clips_expected": len(rows),
        "clips_complete": len(complete),
        "clips_failed": len(rows) - len(complete),
        "clips_by_split": dict(sorted(Counter(r["split"] for r in complete).items())),
        "clips_by_action": dict(sorted(Counter(r["action"] for r in complete).items())),
        "clips_reused": sum(r["status"] == "reused" for r in rows),
        "clips_written_this_run": sum(r["status"] == "written" for r in rows),
        "failure_examples": [{"clip_id": r["clip_id"], "error": r["error"]}
                             for r in rows if r["status"] not in ("written", "reused")][:15],
        "output_root": str(output_root),
    }
    dest = output_root / "metadata" / ("summary_smoke.json" if mode == "smoke_test" else "summary.json")
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print(f"Summary file: {dest}", flush=True)
    return report


def check_inputs(tasks: list[dict], input_root: Path):
    by_video = {(r["action"], r["video_id"]) for r in tasks}
    missing = [(action, vid) for action, vid in sorted(by_video)
               if avi_path(input_root, action, vid) is None]
    print(f"Annotated videos: {len(by_video)} (expected {EXPECTED_SOURCE_VIDEOS})")
    print(f"Annotated clips:  {len(tasks)} (expected {EXPECTED_CLIPS})")
    print(f"Missing AVI files: {len(missing)}")
    if missing:
        print("First missing files:")
        for action, vid in missing[:12]:
            print(f"  {input_root / action / (vid + '_uncomp.avi')}")
    return not missing and len(by_video) == EXPECTED_SOURCE_VIDEOS and len(tasks) == EXPECTED_CLIPS


def verify_outputs(tasks: list[dict], output_root: Path):
    complete = [r for r in tasks if completed_clip(r["frame_directory"])]
    incomplete = [r["clip_id"] for r in tasks if not completed_clip(r["frame_directory"])]
    splits = defaultdict(set)
    for r in complete:
        splits[r["split"]].add(r["person_id"])
    leakage = []
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        for p in sorted(splits[left] & splits[right]):
            leakage.append((left, right, p))
    count = sum(1 for p in output_root.rglob("*.jpg")
                if p.parent.name.startswith("person") and p.stem.isdigit()) if output_root.is_dir() else 0
    result = {
        "clips_complete": len(complete),
        "clips_expected": len(tasks),
        "frames_in_clip_dirs": count,
        "expected_frames": len(tasks) * FRAMES_PER_CLIP,
        "clips_by_split": dict(sorted(Counter(r["split"] for r in complete).items())),
        "person_ids_by_split": {k: sorted(v) for k, v in sorted(splits.items())},
        "person_leakage": leakage,
        "incomplete_clips_example": incomplete[:15],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (not incomplete and not leakage and count == len(tasks) * FRAMES_PER_CLIP)


def main():
    root_default = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=root_default)
    parser.add_argument("--input-root", type=Path, default=None)
    parser.add_argument("--sequence-file", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-inputs", action="store_true")
    group.add_argument("--smoke-test", action="store_true")
    group.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    input_root = (args.input_root or (repo_root / "data/raw/kth")).resolve()
    annotation_file = (args.sequence_file or (repo_root / "Dataset/00sequences.txt")).resolve()
    output_root = (args.output_root or (repo_root / "data/preprocessing/kth_action3_v1")).resolve()
    if not annotation_file.is_file():
        parser.error(f"Official sequence file not found: {annotation_file}")
    extractor = load_existing_extractor(repo_root)
    tasks = create_tasks(extractor, annotation_file, output_root)
    if len(tasks) != EXPECTED_CLIPS:
        parser.error(f"Parsed {len(tasks)} clips instead of {EXPECTED_CLIPS}. Check sequence file.")

    if args.check_inputs:
        return 0 if check_inputs(tasks, input_root) else 2
    if args.verify_only:
        return 0 if verify_outputs(tasks, output_root) else 2
    if args.smoke_test:
        sample = []
        for action in ACTIONS:
            choices = [r for r in tasks if r["action"] == action and r["split"] == "train"
                       and r["scene"] == "d1" and r["repetition"] == 0]
            if not choices:
                parser.error(f"No eligible TRAIN test clip for {action}")
            sample.append(min(choices, key=lambda r: r["video_id"]))
        tasks = sample

    by_video = defaultdict(list)
    for task in tasks:
        by_video[task["video_id"]].append(task)
    rows = []
    for position, (video_id, group_tasks) in enumerate(sorted(by_video.items()), start=1):
        action = group_tasks[0]["action"]
        source_video = avi_path(input_root, action, video_id)
        todo = [r for r in group_tasks if not completed_clip(r["frame_directory"])]
        if source_video is None and todo:
            error = f"Missing AVI: {input_root / action / (video_id + '_uncomp.avi')}"
            for task in todo:
                task.update(status="missing_video", error=error)
            print(f"[{position}/{len(by_video)}] MISSING: {video_id}", flush=True)
        else:
            try:
                requested = set()
                for task in todo:
                    requested.update(task["sampled_frame_ids"])
                frames = selected_frames_from_video(source_video, requested) if requested else {}
                for task in group_tasks:
                    if completed_clip(task["frame_directory"]):
                        task.update(status="reused", error="")
                    else:
                        try:
                            write_clip(task["frame_directory"], task["sampled_frame_ids"], frames)
                            task.update(status="written", error="")
                        except Exception as e:
                            task.update(status="failed", error=str(e))
                print(f"[{position}/{len(by_video)}] OK: {video_id}: {len(group_tasks)} clips", flush=True)
            except Exception as e:
                for task in group_tasks:
                    if "status" not in task:
                        task.update(status="failed", error=str(e))
                print(f"[{position}/{len(by_video)}] ERROR: {video_id}: {e}", file=sys.stderr, flush=True)
        for task in group_tasks:
            if "status" not in task:
                task.update(status="reused", error="")
            rows.append(task)

    metadata_root = output_root / "metadata"
    metadata_root.mkdir(parents=True, exist_ok=True)
    mode = "smoke_test" if args.smoke_test else "all"
    filename = "clips_smoke.csv" if args.smoke_test else "clips.csv"
    write_manifest(rows, metadata_root / filename, repo_root)
    report = summarize(rows, mode, output_root, repo_root)
    if args.smoke_test and report["clips_failed"] == 0:
        for task in rows:
            preview = metadata_root / "previews" / f"{task['clip_id']}_montage.jpg"
            make_preview(task["frame_directory"], preview)
            print(f"Preview: {preview}")
    if report["clips_failed"]:
        print("Some clips failed; inspect metadata/clips*.csv and source videos.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
