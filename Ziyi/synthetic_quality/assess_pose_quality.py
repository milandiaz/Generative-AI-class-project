#!/usr/bin/env python3
"""Screen synthetic action videos for pose-related anomalies from saved MediaPipe NPZs.

Does not infer poses, retrain models, alter videos, or automatically exclude clips.
Low/Medium/High are REVIEW PRIORITIES, not verified image-quality labels.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

VERSION = "1.0.0"
SPLITS = {"train", "val", "test", "unknown"}
PERSON_SPLITS = {
    "train": {11, 12, 13, 14, 15, 16, 17, 18},
    "val": {1, 4, 19, 20, 21, 23, 24, 25},
    "test": {2, 3, 5, 6, 7, 8, 9, 10, 22},
}
LEG = np.array([23, 24, 25, 26, 27, 28], dtype=int)
TORSO = np.array([11, 12, 23, 24], dtype=int)
LEG_BONES = [(23, 25), (25, 27), (24, 26), (26, 28)]
FILENAME = re.compile(r"^animatediff_(\d+)_person(\d+)_(walking|jogging|running)_d(\d+)_w(\d+)$")

METRIC_FIELDS = [
    "video", "action", "person_id", "source_split", "generation_id",
    "frame_count", "detected_frames", "pose_detection_rate",
    "leg_keypoint_coverage", "leg_frame_coverage", "torso_keypoint_coverage",
    "mean_leg_visibility", "temporal_pairs", "temporal_coverage",
    "leg_motion_median", "leg_motion_p95", "bone_length_cv",
    "npz_path", "overlay_mp4", "source_mp4",
]
REVIEW_FIELDS = ["priority", "risk_score", "flags", "recommended_action"] + METRIC_FIELDS
FRAME_FIELDS = ["video", "frame_index", "timestamp_ms", "pose_detected", "leg_visible_count", "torso_visible_count", "leg_coverage", "transition_motion"]


def root_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def csv_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return round(f, 6) if math.isfinite(f) else ""
    if isinstance(value, (list, tuple)):
        return "; ".join(map(str, value))
    if value is None:
        return ""
    return value


def save_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field)) for field in fields})
    os.replace(tmp, path)


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def portable_path(path: Path, project: Path) -> str:
    try:
        return path.relative_to(project).as_posix()
    except ValueError:
        return str(path)


def safe_float(value: Any) -> float | None:
    try:
        v = float(value)
    except (ValueError, TypeError):
        return None
    return v if math.isfinite(v) else None


def quantile(rows: list[dict], key: str, q: float) -> float | None:
    vals = [safe_float(r.get(key)) for r in rows]
    vals = [v for v in vals if v is not None]
    if len(vals) < 15:
        return None
    return float(np.quantile(vals, q))


def index_npz(input_dir: Path) -> list[dict]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Pose directory not found: {input_dir}")
    items: list[dict] = []
    for file in sorted(input_dir.rglob("*.npz")):
        rel = file.relative_to(input_dir)
        if len(rel.parts) != 3:
            raise ValueError(f"Unexpected NPZ path depth, expected <split>/<action>/<video>.npz: {file}")
        split, action, filename = rel.parts
        if split not in SPLITS:
            raise ValueError(f"Unexpected source split '{split}' for {file}")
        match = FILENAME.fullmatch(file.stem)
        if not match:
            raise ValueError(f"Unrecognized synthetic clip name: {filename}")
        if action != match.group(3):
            raise ValueError(f"Directory/action label mismatch: {file}")
        person_number = int(match.group(2))
        if split in PERSON_SPLITS and person_number not in PERSON_SPLITS[split]:
            raise ValueError(f"Person split mismatch for {file}: person{person_number:02d} is not in {split}")
        items.append({
            "npz_path": file,
            "video": file.stem + ".mp4", "action": action,
            "source_split": split, "person_id": f"person{person_number:02d}",
            "generation_id": int(match.group(1)),
        })
    if not items:
        raise FileNotFoundError(f"No .npz files found in {input_dir}")
    if len(set(row["video"] for row in items)) != len(items):
        raise ValueError("Duplicate synthetic video names found in NPZ files")
    return items


def audit_inputs(items: list[dict], model_root: Path, video_root: Path) -> dict:
    n_missing_video = 0
    n_missing_overlay = 0
    by_action = Counter()
    by_split = Counter()
    for item in items:
        overlay = model_root / "visualizations" / item["source_split"] / item["action"] / (Path(item["video"]).stem + "_overlay.mp4")
        video = video_root / item["video"]
        n_missing_overlay += int(not overlay.is_file())
        n_missing_video += int(not video.is_file())
        by_action[item["action"]] += 1
        by_split[item["source_split"]] += 1
    found_videos = sorted(video_root.glob("*.mp4")) if video_root.is_dir() else []
    synthetic_names = {p.name for p in found_videos}
    npz_names = {item["video"] for item in items}
    return {
        "npz_count": len(items), "mp4_count": len(found_videos),
        "missing_npz_for_mp4": sorted(synthetic_names - npz_names),
        "missing_original_video_for_npz": n_missing_video,
        "missing_overlay_videos": n_missing_overlay,
        "by_action": dict(sorted(by_action.items())),
        "by_source_split": dict(sorted(by_split.items())),
        "note": "A source_split is inferred from the KTH person mapping used in the earlier pose-extraction run.",
    }


def valid_points(points: np.ndarray, min_visibility: float) -> np.ndarray:
    x, y, vis = points[..., 0], points[..., 1], points[..., 3]
    return (np.isfinite(x) & np.isfinite(y) & np.isfinite(vis)
            & (x >= 0.0) & (x <= 1.0) & (y >= 0.0) & (y <= 1.0)
            & (vis >= min_visibility))


def normalized_torso(points: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame pelvis-centered body coordinates, divided by torso length.

    Only frames with valid shoulders and hips have reliable normalization.
    """
    frames = len(points)
    centers = np.full((frames, 2), np.nan, dtype=np.float64)
    scales = np.full(frames, np.nan, dtype=np.float64)
    torso_good = valid[:, TORSO].all(axis=1)
    for t in np.flatnonzero(torso_good):
        xy = points[t, :, :2]
        shoulder = (xy[11] + xy[12]) / 2.0
        hip = (xy[23] + xy[24]) / 2.0
        s = float(np.linalg.norm(shoulder - hip))
        if math.isfinite(s) and s >= 0.03:
            scales[t] = s
            centers[t] = hip
    return centers, scales


def evaluate_one(item: dict, input_root: Path, video_root: Path,
                 visibility: float) -> tuple[dict, list[dict]]:
    path = item["npz_path"]
    with np.load(path, allow_pickle=False) as archive:
        required = {"image_landmarks", "pose_detected", "timestamp_ms"}
        if not required.issubset(set(archive.files)):
            raise ValueError(f"Missing NPZ keys {required - set(archive.files)} in {path}")
        image = np.asarray(archive["image_landmarks"], dtype=np.float64)
        detected = np.asarray(archive["pose_detected"], dtype=bool)
        stamps = np.asarray(archive["timestamp_ms"], dtype=np.int64)
    if image.ndim != 3 or image.shape[1:] != (33, 5):
        raise ValueError(f"Bad landmark array shape {image.shape} in {path}, expected (frames,33,5)")
    n = image.shape[0]
    if n == 0 or detected.shape != (n,) or stamps.shape != (n,):
        raise ValueError(f"Inconsistent frame counts in {path}")
    if (np.diff(stamps) <= 0).any():
        raise ValueError(f"Non-increasing timestamps in {path}")
    good = valid_points(image, visibility) & detected[:, None]
    leg_good = good[:, LEG]
    torso_good = good[:, TORSO]
    leg_valid_count = leg_good.sum(axis=1)
    torso_valid_count = torso_good.sum(axis=1)
    center, scale = normalized_torso(image, good)
    with np.errstate(invalid="ignore", divide="ignore"):
        normalized = (image[..., :2] - center[:, None, :]) / scale[:, None, None]

    transition = np.full(n, np.nan, dtype=np.float64)
    # Ignore transitions with fewer than 3 reliable leg joints in BOTH frames.
    for i in range(1, n):
        if not (math.isfinite(scale[i]) and math.isfinite(scale[i - 1])):
            continue
        common = leg_good[i] & leg_good[i - 1]
        if np.count_nonzero(common) < 3:
            continue
        diffs = np.linalg.norm(normalized[i, LEG[common]] - normalized[i - 1, LEG[common]], axis=1)
        finite_diffs = diffs[np.isfinite(diffs)]
        if finite_diffs.size >= 3:
            transition[i] = float(np.median(finite_diffs))
    motion = transition[np.isfinite(transition)]

    cvs: list[float] = []
    for a, b in LEG_BONES:
        feasible = good[:, a] & good[:, b] & np.isfinite(scale)
        if feasible.sum() < 4:
            continue
        lengths = np.linalg.norm(normalized[feasible, a] - normalized[feasible, b], axis=1)
        lengths = lengths[np.isfinite(lengths)]
        if len(lengths) >= 4 and float(np.mean(lengths)) > 1e-4:
            cvs.append(float(np.std(lengths) / np.mean(lengths)))

    vis_values = image[..., 3][:, LEG]
    good_visibility = vis_values[detected[:, None].repeat(len(LEG), axis=1) & np.isfinite(vis_values)]
    leg_mean_visibility = float(np.mean(good_visibility)) if len(good_visibility) else None
    model_root = input_root.parent
    overlay = model_root / "visualizations" / item["source_split"] / item["action"] / (path.stem + "_overlay.mp4")
    original = video_root / item["video"]
    project = input_root.parents[3]
    entry = {
        **{k: item[k] for k in ("video", "action", "person_id", "source_split", "generation_id")},
        "frame_count": n, "detected_frames": int(detected.sum()),
        "pose_detection_rate": float(np.mean(detected)),
        "leg_keypoint_coverage": float(np.mean(leg_good)),
        "leg_frame_coverage": float(np.mean(leg_valid_count >= 4)),
        "torso_keypoint_coverage": float(np.mean(torso_good)),
        "mean_leg_visibility": leg_mean_visibility,
        "temporal_pairs": int(len(motion)),
        "temporal_coverage": float(len(motion) / max(n - 1, 1)),
        "leg_motion_median": float(np.median(motion)) if len(motion) else None,
        "leg_motion_p95": float(np.percentile(motion, 95)) if len(motion) else None,
        "bone_length_cv": float(np.median(cvs)) if len(cvs) else None,
        "npz_path": portable_path(path, project),
        "overlay_mp4": portable_path(overlay, project) if overlay.is_file() else "",
        "source_mp4": portable_path(original, project) if original.is_file() else "",
    }
    frame_rows: list[dict] = []
    for i in range(n):
        frame_rows.append({
            "video": item["video"], "frame_index": i, "timestamp_ms": int(stamps[i]),
            "pose_detected": int(detected[i]), "leg_visible_count": int(leg_valid_count[i]),
            "torso_visible_count": int(torso_valid_count[i]),
            "leg_coverage": float(leg_valid_count[i] / len(LEG)),
            "transition_motion": safe_float(transition[i]),
        })
    return entry, frame_rows


def calibrate(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["action"]].append(row)
    out: dict = {}
    for action, group in sorted(groups.items()):
        # Within-action quantiles are used for manual-review ranking, not rejection.
        out[action] = {
            "num_videos": len(group),
            "leg_coverage_p10": quantile(group, "leg_keypoint_coverage", 0.10),
            "torso_coverage_p10": quantile(group, "torso_keypoint_coverage", 0.10),
            "motion_p95_p90": quantile(group, "leg_motion_p95", 0.90),
            "bone_cv_p90": quantile(group, "bone_length_cv", 0.90),
        }
    return out


def flag_review(row: dict, thresholds: dict) -> dict:
    signals: list[str] = []
    score = 0
    rate = float(row["pose_detection_rate"])
    legs = float(row["leg_keypoint_coverage"])
    temporal = float(row["temporal_coverage"])
    if rate < 0.75:
        signals.append("many_missing_pose_frames")
        score += 3
    elif rate < 1.0:
        signals.append("some_missing_pose_frames")
        score += 1
    if legs < 0.40:
        signals.append("very_low_leg_coverage")
        score += 3
    elif legs < 0.70:
        signals.append("low_leg_coverage")
        score += 1
    if temporal < 0.40:
        signals.append("insufficient_reliable_temporal_pairs")
        score += 2

    ref = thresholds.get(row["action"], {})
    comparisons = (
        ("leg_keypoint_coverage", "leg_coverage_p10", "below_action_leg_coverage_p10", "lower"),
        ("torso_keypoint_coverage", "torso_coverage_p10", "below_action_torso_coverage_p10", "lower"),
        ("leg_motion_p95", "motion_p95_p90", "above_action_motion_p90", "higher"),
        ("bone_length_cv", "bone_cv_p90", "above_action_bone_cv_p90", "higher"),
    )
    for column, cutoff_name, label, direction in comparisons:
        actual = safe_float(row.get(column))
        cutoff = safe_float(ref.get(cutoff_name))
        if actual is None or cutoff is None:
            continue
        # Don't flag degenerate zero-valued metrics from quantile equality.
        if direction == "lower" and actual < cutoff - 1e-8:
            signals.append(label)
            score += 1
        elif direction == "higher" and actual > cutoff + 1e-8:
            signals.append(label)
            score += 1
    if score >= 4:
        priority = "high"
    elif score:
        priority = "medium"
    else:
        priority = "low"
    return {
        **row,
        "priority": priority, "risk_score": score,
        "flags": signals,
        "recommended_action": "manual_review" if score else "routine_spot_check",
    }


def priority_sort(row: dict) -> tuple[int, int, str]:
    ranks = {"high": 0, "medium": 1, "low": 2}
    return ranks[row["priority"]], -int(row["risk_score"]), row["video"]


def build_gallery(rows: list[dict], out_dir: Path, n: int, project: Path) -> None:
    selected = rows[:n]
    snippets = []
    for r in selected:
        path = project / r["overlay_mp4"] if r["overlay_mp4"] else None
        if path and path.is_file():
            rel = Path(os.path.relpath(path, out_dir)).as_posix()
            viewer = (f'<video controls preload="metadata" src="{html.escape(rel, quote=True)}"></video>'
                      f'<p><a href="{html.escape(rel, quote=True)}">Open overlay MP4</a></p>')
        else:
            viewer = '<div class="missing">Overlay MP4 not found</div>'
        subtitle = (f"{r['action']} / {r['source_split']} / {r['person_id']} | "
                    f"Detected {100*r['pose_detection_rate']:.0f}% | "
                    f"Leg coverage {100*r['leg_keypoint_coverage']:.0f}%")
        flags = ", ".join(r["flags"]) if r["flags"] else "No pose-based flags; spot-check only"
        original_path = project / r["source_mp4"] if r["source_mp4"] else None
        if original_path and original_path.is_file():
            original_rel = Path(os.path.relpath(original_path, out_dir)).as_posix()
            original_viewer = (f'<video controls preload="metadata" src="{html.escape(original_rel, quote=True)}"></video>'
                               f'<p><a href="{html.escape(original_rel, quote=True)}">Open original MP4</a></p>')
        else:
            original_viewer = '<div class="missing">Original synthetic MP4 not found</div>'
        snippets.append(
            f'<article><div class="header"><strong>{html.escape(r["video"])}</strong>'
            f'<span class="priority {r["priority"]}">{r["priority"].upper()} / score {r["risk_score"]}</span></div>'
            f'<p>{html.escape(subtitle)}</p>'
            f'<div class="pair"><div><small>Overlay</small>{viewer}</div><div><small>Original generated video</small>{original_viewer}</div></div>'
            f'<p class="reason">{html.escape(flags)}</p></article>'
        )
    document = f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>SynthPose - Pose Quality Review</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;background:#f7f9fc;color:#1e293b;max-width:1150px;margin:35px auto;padding:0 20px}}
h1{{margin-bottom:6px}}.intro{{line-height:1.5;color:#526276}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:16px}}
article{{background:white;border:1px solid #dde4ed;border-radius:10px;padding:14px}}
.pair{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}}small{{display:block;margin:6px 0;color:#526276}}
.header{{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;word-break:break-word}}
.priority{{white-space:nowrap;border-radius:14px;font-size:11px;padding:4px 9px;background:#eef2f7}}
.high{{background:#fee4e2;color:#9c2323}}.medium{{background:#fff0c2;color:#855700}}.low{{background:#e5f1e8;color:#25612e}}
video{{width:100%;max-height:270px;background:#10131a;border-radius:5px}}
p{{font-size:13px;line-height:1.45}}.reason{{color:#555f72;word-break:break-word}}.missing{{padding:50px 10px;text-align:center;background:#eaeef3}}
</style></head><body><h1>SynthPose - Pose Quality Review</h1>
<p class="intro">Top {len(selected)} clips ordered by pose-anomaly review priority. <strong>This screening is not a definitive judgment of synthetic video quality.</strong>
Confirm potential errors by viewing overlays and original videos; lighting, texture flicker, action identity and semantic correctness are not assessed.</p>
<section class="grid">{''.join(snippets)}</section></body></html>'''
    (out_dir / "review_gallery.html").write_text(document, encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    project = root_dir()
    pose_root = (args.pose_root or (project / "data/preprocessing/animatediff_mediapipe_full_v1")).expanduser().resolve()
    input_root = pose_root / "keypoints"
    videos_root = (args.videos_root or (project / "data/synthetic/animatediff_v1/videos")).expanduser().resolve()
    output_root = (args.output_root or (project / "data/work/synthetic_quality")).expanduser().resolve()
    items = index_npz(input_root)
    audit = audit_inputs(items, pose_root, videos_root)
    print(json.dumps(audit, indent=2), flush=True)
    if args.stage == "check":
        if audit["missing_npz_for_mp4"]:
            print("WARNING: Some synthetic MP4 files have no matching MediaPipe NPZ.")
        return
    if args.stage == "smoke":
        grouped = defaultdict(list)
        for item in items:
            grouped[item["action"]].append(item)
        items = [v for action in sorted(grouped) for v in grouped[action][:args.smoke_per_action]]
        output_root = output_root / "smoke"
    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    frame_rows: list[dict] = []
    errors: list[dict] = []
    for k, item in enumerate(items, 1):
        try:
            entry, frames = evaluate_one(item, input_root, videos_root, args.visibility_threshold)
            rows.append(entry)
            frame_rows.extend(frames)
            if k % 25 == 0 or k == len(items):
                print(f"[{k}/{len(items)}] pose metrics calculated", flush=True)
        except Exception as exc:
            errors.append({"video": item["video"], "error": str(exc)})
            print(f"ERROR {item['video']}: {exc}", flush=True)
    if not rows:
        raise RuntimeError("No input pose files could be processed successfully")
    refs = calibrate(rows)
    reviewed = sorted([flag_review(row, refs) for row in rows], key=priority_sort)
    save_csv(output_root / "quality_metrics.csv", METRIC_FIELDS, sorted(rows, key=lambda r: r["video"]))
    save_csv(output_root / "frame_metrics.csv", FRAME_FIELDS, frame_rows)
    save_csv(output_root / "quality_review.csv", REVIEW_FIELDS, reviewed)
    save_csv(output_root / "train_review_queue.csv", REVIEW_FIELDS,
             [r for r in reviewed if r["source_split"] == "train"])
    save_csv(output_root / "processing_errors.csv", ["video", "error"], errors)
    save_json(output_root / "thresholds.json", {"method": "per-action p10/p90; requires >=15 usable videos", "actions": refs})
    config = {"version": VERSION, "stage": args.stage, "pose_root": str(pose_root),
              "videos_root": str(videos_root), "visibility_threshold": args.visibility_threshold,
              "smoke_per_action": args.smoke_per_action, "top_n": args.top_n}
    save_json(output_root / "config.json", config)
    counts = Counter(r["priority"] for r in reviewed)
    splits = Counter(r["source_split"] for r in reviewed)
    classes = Counter(r["action"] for r in reviewed)
    report = {"stage": args.stage, "num_processed": len(rows),
              "num_failed": len(errors), "priority_counts": dict(sorted(counts.items())),
              "by_action": dict(sorted(classes.items())),
              "by_source_split": dict(sorted(splits.items())),
              "mean_pose_detection_rate": float(np.mean([r["pose_detection_rate"] for r in rows])),
              "mean_leg_keypoint_coverage": float(np.mean([r["leg_keypoint_coverage"] for r in rows])),
              "input_audit": audit,
              "scope": "pose detection, leg visibility, adjacent-frame pose motion, approximate limb proportion stability",
              "limitations": ["Review priorities are heuristic, not pass/fail decisions.",
                              "Does not identify correct action class or compare to source conditioning poses.",
                              "No visual texture/background flicker or anatomical realism judgment.",
                              "Train-only candidates must still receive manual quality checks."],
              }
    save_json(output_root / "quality_summary.json", report)
    build_gallery(reviewed, output_root, args.top_n, pose_root.parents[2])
    print(f"Completed: {len(rows)} pose files. Failed: {len(errors)}", flush=True)
    print(f"Review priority: {dict(counts)}", flush=True)
    print(f"Review gallery: {output_root / 'review_gallery.html'}", flush=True)
    print(f"Review table: {output_root / 'quality_review.csv'}", flush=True)
    if errors:
        raise SystemExit("Some NPZ inputs failed; inspect processing_errors.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--stage", choices=("check", "smoke", "all"), default="check")
    parser.add_argument("--pose-root", type=Path, help="Existing MediaPipe extraction root")
    parser.add_argument("--videos-root", type=Path, help="Original generated MP4 folder")
    parser.add_argument("--output-root", type=Path, help="Quality-analysis output folder")
    parser.add_argument("--visibility-threshold", type=float, default=0.5)
    parser.add_argument("--smoke-per-action", type=int, default=3)
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()
    if not (0 <= args.visibility_threshold <= 1):
        parser.error("--visibility-threshold must be between 0 and 1")
    if args.smoke_per_action < 1 or args.top_n < 1:
        parser.error("--smoke-per-action and --top-n must be positive")
    run(args)


if __name__ == "__main__":
    main()
