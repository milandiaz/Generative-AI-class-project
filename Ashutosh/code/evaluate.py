# Owner: Ashutosh — Step 3c (pose fidelity), Step 3d (tables, figures, example videos), the reproducibility check,
# and the checkpoint diagnosis of the C_gen seed 2 run.
"""Evaluate the generated clips and build every result.

Commands
  fidelity     Step 3c - re-detect the pose in each generated clip and compare it with its source pose (PCK),
               against a control of other same-class sources; also re-check the pose on the colour frames.
               Output: results/outputs/synthetic/animatediff/pose_fidelity.csv (+ same_pose_demo/pose_fidelity.csv)
               Saved re-detections are reused, so the scores can be recomputed without MediaPipe.
  results      Step 3d - every table, figure and example video, read from the pipeline outputs. Nothing is typed in.
               Needs step 1's clips in results/outputs/clips/real and the full generated clips/videos.
               Output: results/tables (summary.json holds every number), results/figures, examples/
  check-repro  Compare a fresh run of steps 1-3 with the stored outputs.
               Output: results/tables/reproducibility_check.json
  diagnose     Score every saved checkpoint of a diagnostic training run on validation and test (explains seed 2).
               Test accuracy is only used to explain a run, never to pick a checkpoint.
               Output: <training folder>/outputs/diagnostics/<run>_by_update.csv

Run
  python evaluate.py fidelity [--workers 8]
  python evaluate.py results
  python evaluate.py check-repro --fresh "C:/path/to/fresh/outputs"
  python evaluate.py diagnose --dir <folder>/C_gen_s2 --train-code <folder with step5_train.py>
"""
import argparse
import json
import math
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from scipy.stats import binomtest, chi2_contingency, mannwhitneyu  # noqa: E402
from tqdm import tqdm  # noqa: E402

from common import (HERE, OUT, PATHS, center_crop_time, load_clip, load_config, load_json,  # noqa: E402
                    save_json, write_mp4)
from pose_utils import (DTW_JOINTS, PoseExtractor, detection_rate, draw_openpose, fill_gaps,  # noqa: E402
                        pose_distance, pose_features, to_openpose18)


# ================================================================ step 3c: pose fidelity

SWAP = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]       # left/right pairs, in DTW_JOINTS order
VISIBLE = 0.3                                       # same limit that decides which joints are drawn
_extractor = None


def _init(url, upscale):
    global _extractor
    _extractor = PoseExtractor(url, upscale)


def _save(cache_path, landmarks):
    tmp = cache_path.with_suffix(".tmp.npy")
    np.save(tmp, landmarks)
    tmp.replace(cache_path)


def _detect(job):
    """Run MediaPipe on one generated grey clip, reusing the saved result if there is one."""
    clip_path, cache_path = job
    if not cache_path.exists():
        _save(cache_path, _extractor(load_clip(clip_path)))


def _detect_colour(job):
    """Run MediaPipe on the colour frames of one generated video, reusing the saved result if there is one."""
    video_path, cache_path = job
    if not cache_path.exists():
        frames = np.stack([np.asarray(f)[..., :3] for f in imageio.mimread(str(video_path), memtest=False)])
        _save(cache_path, _extractor(frames))


def source_landmarks(clip_id, num_frames):
    """The landmarks that drew the skeleton: gaps filled, centre frames."""
    landmarks = fill_gaps(np.load(PATHS["pose"] / f"{clip_id}.npz")["landmarks"])
    return center_crop_time(landmarks, num_frames)


def pose_check(clip_id, generated, num_frames, thresholds, action):
    """The pose check of step 4: returns (DTW, passed). A clip with too few detected frames fails."""
    rate = detection_rate(generated)
    source = center_crop_time(np.load(PATHS["pose"] / f"{clip_id}.npz")["landmarks"], num_frames)
    if rate < thresholds["min_pose_rate"]:
        return float("inf"), False
    distance = pose_distance(pose_features(source), pose_features(generated))
    return distance, distance <= thresholds["per_class"][action]["dtw_max"]


def pck(source, generated, width, height, limits):
    """Return {position_<limit>, aligned_<limit>, hip_error, frames} for each limit in torso lengths."""
    both = ~np.isnan(source[:, 0, 0]) & ~np.isnan(generated[:, 0, 0])
    if not both.any():
        return {"hip_error": np.nan, "frames": 0,
                **{f"{kind}_{limit}": np.nan for kind in ("position", "aligned") for limit in limits}}
    scale = np.array([width, height], np.float32)
    src, gen = source[both][..., :2] * scale, generated[both][..., :2] * scale
    drawn = source[both][:, DTW_JOINTS, 3] > VISIBLE
    src_hip, gen_hip = src[:, [23, 24]].mean(1), gen[:, [23, 24]].mean(1)
    torso = np.linalg.norm(src[:, [11, 12]].mean(1) - src_hip, axis=1)[:, None] + 1e-6
    src_j, gen_j = src[:, DTW_JOINTS], gen[:, DTW_JOINTS]

    def best_labelling(a, b):
        straight = np.linalg.norm(a - b, axis=2) / torso
        swapped = np.linalg.norm(a - b[:, SWAP], axis=2) / torso
        better = np.nanmean(np.where(drawn, straight, np.nan), axis=1) <= \
            np.nanmean(np.where(drawn, swapped, np.nan), axis=1)
        return np.where(better[:, None], straight, swapped)

    position = best_labelling(src_j, gen_j)
    aligned = best_labelling(src_j - src_hip[:, None], gen_j - gen_hip[:, None])
    scores = {"hip_error": float(np.median(np.linalg.norm(src_hip - gen_hip, axis=1) / torso[:, 0])),
              "frames": int(both.sum())}
    for limit in limits:
        scores[f"position_{limit}"] = float((position[drawn] <= limit).mean())
        scores[f"aligned_{limit}"] = float((aligned[drawn] <= limit).mean())
    return scores


def fidelity_main():
    ap = argparse.ArgumentParser(prog="evaluate.py fidelity")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    f = cfg["pose_fidelity"]
    width, height, num_frames = cfg["clips"]["width"], cfg["clips"]["height"], cfg["clips"]["num_frames"]
    workers = args.workers or f["workers"]
    limits = (f["pck_threshold"], f["pck_threshold_strict"])
    loose, strict = limits
    thresholds = load_json(PATHS["manifest"] / "qc_thresholds.json")

    main_dir = PATHS["synthetic"] / "animatediff"
    demo_dir = PATHS["synthetic"] / "same_pose_demo"
    main_rows = [json.loads(line) for line in open(main_dir / "provenance.jsonl", encoding="utf-8")]
    demo_rows = []
    if (demo_dir / "provenance.jsonl").exists():
        demo_rows = [json.loads(line) for line in open(demo_dir / "provenance.jsonl", encoding="utf-8")]

    jobs = []
    for folder, rows, key in ((main_dir, main_rows, "syn_id"), (demo_dir, demo_rows, "name")):
        (folder / "redetected_pose").mkdir(exist_ok=True)
        jobs += [(folder / "clips" / f"{row[key]}.npy", folder / "redetected_pose" / f"{row[key]}.npy")
                 for row in rows]
    jobs = [job for job in jobs if not job[1].exists()]          # saved re-detections are reused
    if jobs:
        with Pool(workers, initializer=_init, initargs=(cfg["pose"]["model_url"], cfg["pose"]["upscale"])) as pool:
            list(tqdm(pool.imap_unordered(_detect, jobs), total=len(jobs), desc="re-detect pose, grey"))

    (main_dir / "redetected_pose_colour").mkdir(exist_ok=True)
    colour_jobs = [(main_dir / "videos" / f"{row['syn_id']}.mp4",
                    main_dir / "redetected_pose_colour" / f"{row['syn_id']}.npy") for row in main_rows]
    colour_jobs = [job for job in colour_jobs if not job[1].exists()]
    if colour_jobs:
        with Pool(workers, initializer=_init, initargs=(cfg["pose"]["model_url"], 1)) as pool:
            list(tqdm(pool.imap_unordered(_detect_colour, colour_jobs), total=len(colour_jobs),
                      desc="re-detect pose, colour"))

    sources_by_class = {}
    for row in main_rows:
        sources_by_class.setdefault(row["action"], []).append(row["source_clip_id"])
    source_cache = {c: source_landmarks(c, num_frames) for ids in sources_by_class.values() for c in ids}

    rng = np.random.default_rng(f["seed"])
    results = []
    for row in main_rows:
        generated = np.load(main_dir / "redetected_pose" / f"{row['syn_id']}.npy")
        colour = np.load(main_dir / "redetected_pose_colour" / f"{row['syn_id']}.npy")
        own = pck(source_cache[row["source_clip_id"]], generated, width, height, limits)
        others = [c for c in sources_by_class[row["action"]] if c != row["source_clip_id"]]
        picks = rng.choice(others, f["control_pairs"], replace=False)
        control = [pck(source_cache[c], generated, width, height, limits) for c in picks]

        def control_mean(key):
            return float(np.nanmean([c[key] for c in control])) if own["frames"] else np.nan

        colour_dtw, colour_pass = pose_check(row["source_clip_id"], colour, num_frames, thresholds, row["action"])
        results.append(dict(syn_id=row["syn_id"], action=row["action"], source_clip_id=row["source_clip_id"],
                            detection_rate=round(detection_rate(generated), 3), frames_compared=own["frames"],
                            hip_error_torsos=own["hip_error"],
                            pck_position=own[f"position_{loose}"], pck_aligned=own[f"aligned_{loose}"],
                            control_pck_position=control_mean(f"position_{loose}"),
                            control_pck_aligned=control_mean(f"aligned_{loose}"),
                            pck_position_strict=own[f"position_{strict}"], pck_aligned_strict=own[f"aligned_{strict}"],
                            control_pck_position_strict=control_mean(f"position_{strict}"),
                            control_pck_aligned_strict=control_mean(f"aligned_{strict}"),
                            colour_detection_rate=round(detection_rate(colour), 3),
                            colour_dtw=colour_dtw, colour_pass_pose=colour_pass))
    table = pd.DataFrame(results)
    table.round(4).to_csv(main_dir / "pose_fidelity.csv", index=False)

    if demo_rows:
        demo = []
        for row in demo_rows:
            generated = np.load(demo_dir / "redetected_pose" / f"{row['name']}.npy")
            own = pck(source_landmarks(row["source_clip_id"], num_frames), generated, width, height, limits)
            demo.append(dict(name=row["name"], action=row["action"], source_clip_id=row["source_clip_id"],
                             detection_rate=round(detection_rate(generated), 3), frames_compared=own["frames"],
                             pck_position=own[f"position_{loose}"], pck_aligned=own[f"aligned_{loose}"],
                             pck_aligned_strict=own[f"aligned_{strict}"]))
        pd.DataFrame(demo).round(4).to_csv(demo_dir / "pose_fidelity.csv", index=False)

    print(table.groupby("action")[["detection_rate", "pck_position", "control_pck_position", "pck_aligned_strict",
                                   "control_pck_aligned_strict", "colour_pass_pose"]].mean().round(3).to_string())
    print("Saved", main_dir / "pose_fidelity.csv")


# ================================================================ step 3d: tables, figures, example videos

RESULTS = HERE.parent / "results"
TABLES, FIGURES, VIDEOS = RESULTS / "tables", RESULTS / "figures", HERE.parent / "examples"
INK, MUTED, GRID, SERIES, SERIES_2 = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
CLASSES = ["walking", "jogging", "running"]
PANEL_W, PANEL_H = 256, 192

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": GRID,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})


def wilson(successes, total, z=1.96):
    """95% Wilson interval for a proportion."""
    if total == 0:
        return float("nan"), float("nan")
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return centre - half, centre + half


def person_bootstrap(frame, column, seed, resamples=2000):
    """95% interval for the mean of `column`, resampling people because clips of one person are related."""
    rng = np.random.default_rng(seed)
    groups = [g[column].dropna().to_numpy() for _, g in frame.groupby("person")]
    means = [np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]).mean()
             for _ in range(resamples)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_data():
    syn = PATHS["synthetic"] / "animatediff"
    manifest = pd.read_csv(PATHS["manifest"] / "real_clips.csv")
    pose = pd.read_csv(PATHS["manifest"] / "pose_index.csv")
    rows = [json.loads(line) for line in open(syn / "provenance.jsonl", encoding="utf-8")]
    prov = pd.DataFrame(rows)
    parts = pd.DataFrame(list(prov.prompt_parts))
    prov = pd.concat([prov.drop(columns=["prompt_parts"]), parts], axis=1)
    qc = pd.read_csv(syn / "qc.csv")
    fidelity = pd.read_csv(syn / "pose_fidelity.csv")
    data = prov.merge(qc.drop(columns=["action", "source_clip_id"]), on="syn_id")
    data = data.merge(fidelity.drop(columns=["action", "source_clip_id"]), on="syn_id")
    data = data.merge(manifest[["clip_id", "person", "scenario"]], left_on="source_clip_id", right_on="clip_id")
    data["brightness"] = [float(load_clip(syn / "clips" / f"{s}.npy").mean()) for s in data.syn_id]
    return manifest, pose, data


def detection_tables(manifest, pose, data, limit):
    joined = pose.merge(manifest[["clip_id", "scenario"]], on="clip_id")
    rows = []
    for action in CLASSES + ["all"]:
        part = joined if action == "all" else joined[joined.action == action]
        used = data if action == "all" else data[data.action == action]
        rows.append(dict(action=action, training_clips=len(part), mean_rate=part.detection_rate.mean(),
                         median_rate=part.detection_rate.median(), every_frame=int((part.detection_rate >= 1).sum()),
                         no_frame=int((part.detection_rate == 0).sum()),
                         eligible=int((part.detection_rate >= limit).sum()), sources_used=len(used)))
    by_class = pd.DataFrame(rows)
    by_scenario = joined.groupby("scenario").detection_rate.agg(["size", "mean"]).reset_index()
    by_scenario.columns = ["scenario", "training_clips", "mean_rate"]
    return by_class, by_scenario


def preservation_table(data, thresholds):
    rows = []
    for action in CLASSES + ["all"]:
        part = data if action == "all" else data[data.action == action]
        finite = part.dtw[np.isfinite(part.dtw)]
        limit = thresholds["per_class"][action]["dtw_max"] if action != "all" else float("nan")
        rows.append(dict(action=action, clips=len(part), redetection_rate=part.detection_rate.mean(),
                         median_dtw=finite.median(), dtw_limit=limit, pose_pass=part.pass_pose.mean(),
                         colour_pose_pass=part.colour_pass_pose.mean(),
                         pck_position=part.pck_position.mean(), control_position=part.control_pck_position.mean(),
                         pck_aligned=part.pck_aligned.mean(), control_aligned=part.control_pck_aligned.mean(),
                         pck_position_strict=part.pck_position_strict.mean(),
                         control_position_strict=part.control_pck_position_strict.mean(),
                         pck_aligned_strict=part.pck_aligned_strict.mean(),
                         control_aligned_strict=part.control_pck_aligned_strict.mean(),
                         hip_error_torsos=part.hip_error_torsos.median()))
    return pd.DataFrame(rows)


def attribute_table(data, column):
    rows = []
    for value, part in data.groupby(column):
        low, high = wilson(int(part.pass_pose.sum()), len(part))
        rows.append(dict(value=value, clips=len(part), brightness=part.brightness.mean(),
                         redetection_rate=part.detection_rate.mean(), pose_pass=part.pass_pose.mean(),
                         pose_pass_low=low, pose_pass_high=high, colour_pose_pass=part.colour_pass_pose.mean(),
                         accepted=part.accepted.mean(), pck_aligned=part.pck_aligned.mean()))
    table = pd.DataFrame(rows).sort_values("pose_pass", ascending=False)
    p_value = float(chi2_contingency(pd.crosstab(data[column], data.pass_pose))[1])
    return table, p_value


def summary_numbers(cfg, manifest, pose, data, thresholds, tables, p_values):
    seconds = data.seconds
    pose_fail = data[~data.pass_pose]
    rejected = data[~data.accepted]
    failed_checks = (~rejected.pass_pose).astype(int) + (~rejected.pass_flow).astype(int) + (~rejected.pass_clip).astype(int)
    gain_position = data.assign(gain=data.pck_position - data.control_pck_position)
    gain_aligned = data.assign(gain=data.pck_aligned - data.control_pck_aligned)
    gain_strict = data.assign(gain=data.pck_aligned_strict - data.control_pck_aligned_strict)
    limit = cfg["pose"]["min_detection_rate"]
    bright = data.groupby("pass_pose").brightness.mean()
    split = manifest.set_index("clip_id").split
    return {
        "run": {"first_clip": data.created.min(), "last_clip": data.created.max()},
        "data": {"clips": len(manifest), "people": int(manifest.person.nunique()),
                 "train_clips": int((manifest.split == "train").sum()),
                 "val_clips": int((manifest.split == "val").sum()), "test_clips": int((manifest.split == "test").sum()),
                 "train_people": int(manifest[manifest.split == "train"].person.nunique()),
                 "sources_in_train": int(data.source_clip_id.map(split).eq("train").sum())},
        "pose": {"mean_rate": float(pose.detection_rate.mean()), "eligible": int((pose.detection_rate >= limit).sum()),
                 "eligible_limit": limit, "every_frame": int((pose.detection_rate >= 1).sum()),
                 "no_frame": int((pose.detection_rate == 0).sum()),
                 "source_rate_mean": float(data.source_clip_id.map(pose.set_index("clip_id").detection_rate).mean()),
                 "source_rate_min": float(data.source_clip_id.map(pose.set_index("clip_id").detection_rate).min())},
        "generation": {"clips": len(data), "unique_sources": int(data.source_clip_id.nunique()),
                       "unique_prompts": int(data.prompt.nunique()), "unique_seeds": int(data.seed.nunique()),
                       "mean_seconds": float(seconds.mean()), "median_seconds": float(seconds.median()),
                       "p95_seconds": float(seconds.quantile(0.95)), "total_hours": float(seconds.sum() / 3600),
                       "peak_vram_gb": float(data.peak_vram_gb.max()),
                       "actors": int(data.actor.nunique()), "backgrounds": int(data.background.nunique()),
                       "lighting": int(data.lighting.nunique()),
                       "combinations_per_class": len(cfg["generation"]["actors"]) * len(cfg["generation"]["backgrounds"])
                       * len(cfg["generation"]["lighting"]),
                       "revisions": data.revisions.iloc[0]},
        "preservation": {"redetection_rate": float(data.detection_rate.mean()),
                         "redetected_every_frame": int((data.detection_rate >= 1).sum()),
                         "pose_pass": float(data.pass_pose.mean()), "pose_pass_count": int(data.pass_pose.sum()),
                         "pck_position": float(data.pck_position.mean()),
                         "control_position": float(data.control_pck_position.mean()),
                         "gain_position": float(gain_position.gain.mean()),
                         "gain_position_ci": person_bootstrap(gain_position, "gain", cfg["pose_fidelity"]["seed"]),
                         "pck_aligned": float(data.pck_aligned.mean()),
                         "control_aligned": float(data.control_pck_aligned.mean()),
                         "gain_aligned": float(gain_aligned.gain.mean()),
                         "gain_aligned_ci": person_bootstrap(gain_aligned, "gain", cfg["pose_fidelity"]["seed"]),
                         "pck_position_strict": float(data.pck_position_strict.mean()),
                         "control_position_strict": float(data.control_pck_position_strict.mean()),
                         "pck_aligned_strict": float(data.pck_aligned_strict.mean()),
                         "control_aligned_strict": float(data.control_pck_aligned_strict.mean()),
                         "gain_aligned_strict": float(gain_strict.gain.mean()),
                         "gain_aligned_strict_ci": person_bootstrap(gain_strict, "gain", cfg["pose_fidelity"]["seed"]),
                         "beats_control_aligned_strict": float((gain_strict.gain > 0).mean()),
                         "clips_scored": int(data.pck_position.notna().sum()),
                         "median_hip_error_torsos": float(data.hip_error_torsos.median()),
                         "pose_fail": len(pose_fail),
                         "pose_fail_not_found": int((pose_fail.pose_rate < thresholds["min_pose_rate"]).sum()),
                         "pose_fail_dtw": int((pose_fail.pose_rate >= thresholds["min_pose_rate"]).sum()),
                         "colour_detection_rate": float(data.colour_detection_rate.mean()),
                         "colour_pose_pass": float(data.colour_pass_pose.mean()),
                         "colour_pose_pass_count": int(data.colour_pass_pose.sum()),
                         "fail_grey_pass_colour": int((~data.pass_pose & data.colour_pass_pose).sum()),
                         "pass_grey_fail_colour": int((data.pass_pose & ~data.colour_pass_pose).sum()),
                         "fail_both": int((~data.pass_pose & ~data.colour_pass_pose).sum()),
                         "grey_colour_mcnemar_p": float(binomtest(
                             int((data.pass_pose & ~data.colour_pass_pose).sum()),
                             int((data.pass_pose != data.colour_pass_pose).sum()), 0.5).pvalue)},
        "quality_check": {"accepted": int(data.accepted.sum()), "accepted_share": float(data.accepted.mean()),
                          "rejected": len(rejected), "pass_flow": float(data.pass_flow.mean()),
                          "pass_clip": float(data.pass_clip.mean()),
                          "rejected_pose_only": int((~rejected.pass_pose & rejected.pass_flow & rejected.pass_clip).sum()),
                          "rejected_flow_only": int((rejected.pass_pose & ~rejected.pass_flow & rejected.pass_clip).sum()),
                          "rejected_clip_only": int((rejected.pass_pose & rejected.pass_flow & ~rejected.pass_clip).sum()),
                          "rejected_two_or_more": int((failed_checks >= 2).sum()),
                          "accepted_by_class": data.groupby("action").accepted.sum().astype(int).to_dict()},
        "appearance": {"lighting_chi2_p": p_values["lighting"], "background_chi2_p": p_values["background"],
                       "actor_chi2_p": p_values["actor"], "brightness_pass": float(bright.get(True, np.nan)),
                       "brightness_fail": float(bright.get(False, np.nan)),
                       "brightness_mannwhitney_p": float(mannwhitneyu(data[data.pass_pose].brightness,
                                                                      data[~data.pass_pose].brightness).pvalue),
                       "lighting": tables["lighting"].to_dict("records"),
                       "background": tables["background"].to_dict("records"),
                       "actor": tables["actor"].to_dict("records")},
    }


# ---------------------------------------------------------------- frames

def read_mp4(path):
    return [np.asarray(f)[..., :3] for f in imageio.mimread(str(path), memtest=False)]


def real_frames(clip_id, count):
    return center_crop_time(load_clip(PATHS["real_clips"] / f"{clip_id}.npy"), count)


def rgb(frame):
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB) if frame.ndim == 2 else frame


def panel(frame, label=None):
    """Resize a frame to a video panel and write a small label on it."""
    out = cv2.resize(rgb(frame), (PANEL_W, PANEL_H), interpolation=cv2.INTER_CUBIC).copy()
    if label:
        cv2.rectangle(out, (0, 0), (8 + 7 * len(label), 18), (0, 0, 0), -1)
        cv2.putText(out, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def keypoint_frame(frame, landmarks, scale=4):
    """Upscale a frame and draw the 33 MediaPipe landmarks on it."""
    height, width = frame.shape[:2]
    big = cv2.resize(rgb(frame), (width * scale, height * scale), interpolation=cv2.INTER_CUBIC)
    if not np.isnan(landmarks[0, 0]):
        for x, y in landmarks[:, :2] * [width * scale, height * scale]:
            cv2.circle(big, (int(x), int(y)), 5, (255, 200, 0), -1, cv2.LINE_AA)
            cv2.circle(big, (int(x), int(y)), 5, (0, 0, 0), 1, cv2.LINE_AA)
    return big


def choose_examples(data, seed):
    """One accepted clip per class with a pose in every generated frame, chosen at random with a fixed seed."""
    rng = np.random.default_rng(seed)
    clear = data[data.accepted & (data.detection_rate >= 1)]
    return {action: clear[clear.action == action].iloc[int(rng.integers((clear.action == action).sum()))]
            for action in CLASSES}


# ---------------------------------------------------------------- figures

def save_figure(figure, name, cfg):
    figure.savefig(FIGURES / name, dpi=cfg["results"]["figure_dpi"], facecolor="white")
    plt.close(figure)


def figure_pipeline(example, cfg):
    syn = PATHS["synthetic"] / "animatediff"
    n, k = cfg["clips"]["num_frames"], 8
    landmarks = center_crop_time(fill_gaps(np.load(PATHS["pose"] / f"{example.source_clip_id}.npz")["landmarks"]), n)
    real = real_frames(example.source_clip_id, n)
    generated = read_mp4(syn / "videos" / f"{example.syn_id}.mp4")[k]
    grey = load_clip(syn / "clips" / f"{example.syn_id}.npy")[k]
    skeleton = draw_openpose(to_openpose18(landmarks[k]), cfg["generation"]["width"], cfg["generation"]["height"])
    images = [rgb(real[k]), keypoint_frame(real[k], landmarks[k]), skeleton, generated, rgb(grey)]
    titles = ["1. Real clip\n160×120 grey", "2. MediaPipe\n33 keypoints", "3. OpenPose\nskeleton, 18 joints",
              "4. AnimateDiff +\nControlNet, 512×384", "5. Saved for training\n160×120 grey"]
    figure = plt.figure(figsize=(6.5, 1.2))
    width, gap = 0.172, 0.0335
    for i, (image, title) in enumerate(zip(images, titles)):
        left = i * (width + gap)
        axis = figure.add_axes([left, 0.27, width, 0.73])
        axis.imshow(image)
        axis.set_xticks([])
        axis.set_yticks([])
        figure.text(left + width / 2, 0.235, title, ha="center", va="top", fontsize=7, color=INK, linespacing=1.15)
        if i < len(images) - 1:
            figure.add_artist(matplotlib.patches.FancyArrowPatch(
                (left + width + 0.004, 0.635), (left + width + gap - 0.004, 0.635), transform=figure.transFigure,
                arrowstyle="-|>", mutation_scale=7, color=MUTED, linewidth=0.8))
    save_figure(figure, "fig1_pipeline.png", cfg)


def figure_examples(examples, cfg):
    syn = PATHS["synthetic"] / "animatediff"
    n, times = cfg["clips"]["num_frames"], (3, 12)
    figure = plt.figure(figsize=(6.5, 2.72))
    grid = GridSpec(3, 8, figure=figure, left=0.052, right=1, top=0.925, bottom=0, wspace=0.03, hspace=0.04,
                    width_ratios=[1, 1, 0.09, 1, 1, 0.09, 1, 1])
    for row, action in enumerate(CLASSES):
        example = examples[action]
        real = real_frames(example.source_clip_id, n)
        skeletons = read_mp4(syn / "pose_videos" / f"{example.syn_id}.mp4")
        generated = read_mp4(syn / "videos" / f"{example.syn_id}.mp4")
        for group, frames, offset in ((0, real, 0), (1, skeletons, 3), (2, generated, 6)):
            for j, t in enumerate(times):
                axis = figure.add_subplot(grid[row, offset + j])
                axis.imshow(rgb(frames[t]))
                axis.axis("off")
        figure.text(0.022, 0.925 * (1 - (row + 0.5) / 3), action.capitalize(), rotation=90, ha="center", va="center",
                    fontsize=8, fontweight="bold")
    for centre, title in ((0.197, "Original video"), (0.525, "Extracted pose"), (0.853, "Generated video")):
        figure.text(centre, 0.965, title, ha="center", va="center", fontsize=8, fontweight="bold")
    save_figure(figure, "fig2_original_pose_generated.png", cfg)


def figure_same_pose(cfg):
    demo = PATHS["synthetic"] / "same_pose_demo"
    k = 8
    columns = 1 + len(cfg["same_pose_demo"]["prompts"])
    figure = plt.figure(figsize=(6.5, 2.86))
    grid = GridSpec(3, columns, figure=figure, left=0.04, right=1, top=0.895, bottom=0, wspace=0.02, hspace=0.03)
    for row, action in enumerate(CLASSES):
        axis = figure.add_subplot(grid[row, 0])
        axis.imshow(read_mp4(demo / "pose_videos" / f"{action}.mp4")[k])
        axis.axis("off")
        for j in range(1, columns):
            axis = figure.add_subplot(grid[row, j])
            axis.imshow(read_mp4(demo / "videos" / f"{action}_prompt{j}.mp4")[k])
            axis.axis("off")
        figure.text(0.018, 0.895 * (1 - (row + 0.5) / 3), action.capitalize(), rotation=90, ha="center", va="center",
                    fontsize=7.5, fontweight="bold")
    step = 0.96 / columns
    for j, title in enumerate(["Same skeleton\n(fixed input)"] + demo_columns(cfg)):
        figure.text(0.04 + step * (j + 0.5), 0.95, title, ha="center", va="center", fontsize=7, linespacing=1.15)
    save_figure(figure, "fig3_same_pose_different_prompts.png", cfg)


def short_background(text):
    return text.split(" ", 2)[-1].capitalize()


def short_actor(text):
    return re.sub(r"^an? ", "", text.split(" in ", 1)[-1]).capitalize()


def demo_columns(cfg):
    return [f"{short_background(p['background'])}\n{short_actor(p['actor']).lower()}"
            for p in cfg["same_pose_demo"]["prompts"]]


def dot_panel(axis, table, labels, title):
    """Pose-check pass rate per prompt word, on grey clips (with 95% interval) and on colour frames."""
    table = table.assign(label=labels).sort_values("pose_pass")
    y = np.arange(len(table))
    axis.hlines(y, table.pose_pass_low * 100, table.pose_pass_high * 100, color=SERIES, linewidth=1.2, alpha=0.35)
    axis.scatter(table.colour_pose_pass * 100, y, s=17, marker="D", color=SERIES_2, edgecolor="white", linewidth=0.6,
                 zorder=3, clip_on=False, label="Colour frames, 512×384")
    axis.scatter(table.pose_pass * 100, y, s=20, color=SERIES, edgecolor="white", linewidth=0.7, zorder=4, clip_on=False,
                 label="Grey clips, 160×120 (line: 95% interval)")
    for yy, row in zip(y, table.itertuples()):
        axis.text(104, yy, f"{row.pose_pass * 100:.0f} → {row.colour_pose_pass * 100:.0f}", va="center", fontsize=6.5,
                  color=INK)
    axis.text(104, len(table) - 0.45, "grey → colour", va="bottom", fontsize=6, color=MUTED)
    axis.set_yticks(y, [f"{label} ({n})" for label, n in zip(table.label, table.clips)], fontsize=6.5)
    axis.set_xlim(20, 100)
    axis.set_ylim(-0.6, len(table) - 0.4)
    axis.set_xticks([20, 40, 60, 80, 100])
    axis.set_title(title, fontsize=7.5, fontweight="bold", loc="left", pad=5)
    axis.tick_params(axis="x", labelsize=6.5, length=0)
    axis.tick_params(axis="y", length=0)
    axis.grid(axis="x", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        axis.spines[side].set_visible(False)


def figure_appearance(tables, cfg):
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.1))
    background, actor = tables["background"], tables["actor"]
    dot_panel(left, background, [short_background(v) for v in background.value], "By background in the prompt")
    dot_panel(right, actor, [short_actor(v) for v in actor.value], "By actor clothing in the prompt")
    handles, names = left.get_legend_handles_labels()
    figure.legend(handles[::-1], names[::-1], loc="lower center", ncol=2, frameon=False, fontsize=6.5,
                  handletextpad=0.3, columnspacing=1.6, bbox_to_anchor=(0.5, -0.015))
    figure.subplots_adjust(left=0.165, right=0.905, top=0.91, bottom=0.185, wspace=1.25)
    save_figure(figure, "fig4_pose_check_by_appearance.png", cfg)


# ---------------------------------------------------------------- example videos

def write_gif(path, frames, fps):
    imageio.mimsave(str(path), frames, duration=1000.0 / fps, loop=0)


def example_videos(examples, cfg):
    syn = PATHS["synthetic"] / "animatediff"
    demo = PATHS["synthetic"] / "same_pose_demo"
    n, fps = cfg["clips"]["num_frames"], cfg["results"]["video_fps"]
    for action, example in examples.items():
        real = real_frames(example.source_clip_id, n)
        landmarks = center_crop_time(fill_gaps(np.load(PATHS["pose"] / f"{example.source_clip_id}.npz")["landmarks"]), n)
        skeletons = read_mp4(syn / "pose_videos" / f"{example.syn_id}.mp4")
        generated = read_mp4(syn / "videos" / f"{example.syn_id}.mp4")
        joined = [np.concatenate([panel(real[t], "Original"), panel(skeletons[t], "Extracted pose"),
                                  panel(generated[t], "Generated")], axis=1) for t in range(n)]
        write_mp4(VIDEOS / f"{action}_original_pose_generated.mp4", np.stack(joined), fps=fps)
        write_gif(VIDEOS / f"{action}_original_pose_generated.gif", joined, fps)
        overlay = [panel(keypoint_frame(real[t], landmarks[t]), "MediaPipe keypoints") for t in range(n)]
        write_gif(VIDEOS / f"{action}_keypoints_overlay.gif", overlay, fps)

        panels = [[panel(f, "Same skeleton") for f in read_mp4(demo / "pose_videos" / f"{action}.mp4")]]
        for k, name in enumerate(demo_columns(cfg), start=1):
            label = name.split("\n")[0]
            panels.append([panel(f, label) for f in read_mp4(demo / "videos" / f"{action}_prompt{k}.mp4")])
        grid = [np.concatenate([column[t] for column in panels], axis=1) for t in range(n)]
        write_mp4(VIDEOS / f"{action}_same_pose_4_prompts.mp4", np.stack(grid), fps=fps)


def results_main():
    cfg = load_config()
    for folder in (TABLES, FIGURES, VIDEOS):
        folder.mkdir(parents=True, exist_ok=True)
    manifest, pose, data = load_data()
    thresholds = load_json(PATHS["manifest"] / "qc_thresholds.json")

    # The fidelity step and the quality check run the same detector, so they must agree exactly.
    assert (data.detection_rate - data.pose_rate).abs().max() < 1e-3, "re-detection does not match qc.csv"
    assert data.source_clip_id.isin(manifest[manifest.split == "train"].clip_id).all(), "a source is not a training clip"

    by_class, by_scenario = detection_tables(manifest, pose, data, cfg["pose"]["min_detection_rate"])
    preservation = preservation_table(data, thresholds)
    tables, p_values = {}, {}
    for column in ("lighting", "background", "actor"):
        tables[column], p_values[column] = attribute_table(data, column)
        tables[column].round(4).to_csv(TABLES / f"appearance_by_{column}.csv", index=False)
    by_class.round(4).to_csv(TABLES / "pose_detection_by_class.csv", index=False)
    by_scenario.round(4).to_csv(TABLES / "pose_detection_by_scenario.csv", index=False)
    preservation.round(4).to_csv(TABLES / "action_preservation.csv", index=False)
    pd.read_csv(PATHS["synthetic"] / "animatediff" / "qc_summary.csv").to_csv(TABLES / "qc_summary.csv", index=False)

    summary = summary_numbers(cfg, manifest, pose, data, thresholds, tables, p_values)
    summary["pose_by_class"] = by_class.to_dict("records")
    summary["pose_by_scenario"] = by_scenario.to_dict("records")
    summary["preservation_by_class"] = preservation.to_dict("records")
    examples = choose_examples(data, cfg["results"]["example_seed"])
    summary["examples"] = {a: {"syn_id": e.syn_id, "source": e.source_clip_id, "prompt": e.prompt}
                           for a, e in examples.items()}
    demo_path = PATHS["synthetic"] / "same_pose_demo" / "pose_fidelity.csv"
    demo = pd.read_csv(demo_path)
    summary["same_pose_demo"] = {"clips": len(demo), "mean_pck_aligned": float(demo.pck_aligned.mean()),
                                 "mean_pck_position": float(demo.pck_position.mean()),
                                 "mean_detection_rate": float(demo.detection_rate.mean()),
                                 "sources": demo.groupby("action").source_clip_id.first().to_dict()}
    save_json(summary, TABLES / "summary.json")

    figure_pipeline(examples["running"], cfg)
    figure_examples(examples, cfg)
    figure_same_pose(cfg)
    figure_appearance(tables, cfg)
    example_videos(examples, cfg)
    print("Tables, figures and example videos written to", RESULTS)


# ================================================================ reproducibility check

def check_repro_main():
    ap = argparse.ArgumentParser(prog="evaluate.py check-repro")
    ap.add_argument("--fresh", required=True, help="outputs folder of the fresh run")
    args = ap.parse_args()
    fresh = Path(args.fresh)

    manifest_new = pd.read_csv(fresh / "manifest" / "real_clips.csv")
    manifest_old = pd.read_csv(OUT / "manifest" / "real_clips.csv")
    columns = ["clip_id", "video", "action", "label", "person", "scenario", "start_frame", "split"]
    pose_index = pd.read_csv(OUT / "manifest" / "pose_index.csv")

    identical = 0
    for clip_id in pose_index.clip_id:
        new = np.load(fresh / "pose" / f"{clip_id}.npz")
        old = np.load(OUT / "pose" / f"{clip_id}.npz")
        same_clip = str(new["clip_md5"]) == str(old["clip_md5"])
        identical += same_clip and np.array_equal(new["landmarks"], old["landmarks"], equal_nan=True)

    report = {"clips": len(manifest_new), "manifest_identical": manifest_new[columns].equals(manifest_old[columns]),
              "pose_files_identical": int(identical), "pose_files_total": len(pose_index)}

    # With --budget 3, the first planned clip has the same source, prompt and seed as clip 0 of the main run.
    check = fresh / "synthetic" / "animatediff_check"
    if (check / "provenance.jsonl").exists():
        first_new = json.loads((check / "provenance.jsonl").read_text(encoding="utf-8").splitlines()[0])
        syn = OUT / "synthetic" / "animatediff"
        first_old = json.loads((syn / "provenance.jsonl").read_text(encoding="utf-8").splitlines()[0])
        same_job = all(first_new[k] == first_old[k] for k in ("source_clip_id", "prompt", "seed"))
        grey_new = np.load(check / "clips" / f"{first_new['syn_id']}.npy").astype(np.float32)
        grey_old = np.load(syn / "clips" / f"{first_old['syn_id']}.npy").astype(np.float32)
        report["regenerated_clip"] = {
            "syn_id": first_old["syn_id"], "same_source_prompt_seed": same_job, "bit_identical": bool((grey_new == grey_old).all()),
            "mean_abs_grey_difference": float(np.abs(grey_new - grey_old).mean()),
            "seconds": first_new["seconds"], "peak_vram_gb": first_new["peak_vram_gb"]}

    save_json(report, TABLES / "reproducibility_check.json")
    print(json.dumps(report, indent=2))


# ================================================================ checkpoint diagnosis (seed 2)

def split_items(df, split):
    part = df[df.split == split]
    return [dict(clip_id=r.clip_id, path=r.path, label=int(r.label), kind="real") for r in part.itertuples()]


def diagnose_main():
    ap = argparse.ArgumentParser(prog="evaluate.py diagnose")
    ap.add_argument("--dir", required=True, help="folder holding step<N>.pt files")
    ap.add_argument("--train-code", required=True,
                    help="folder with the shared training code (step5_train.py, its common.py and config.yaml)")
    args = ap.parse_args()
    # The training code has its own common.py and config.yaml, so it is imported from its own folder.
    import importlib
    sys.path.insert(0, str(Path(args.train_code).resolve()))
    for name in ("common", "step5_train"):
        sys.modules.pop(name, None)
    train_common = importlib.import_module("common")
    step5_train = importlib.import_module("step5_train")
    import torch
    from torch.utils.data import DataLoader
    from transformers import VideoMAEForVideoClassification
    ClipDataset, predict = step5_train.ClipDataset, step5_train.predict
    load_manifest, OUT = train_common.load_manifest, train_common.OUT
    cfg = train_common.load_config()
    folder = Path(args.dir)
    df = load_manifest()
    classes = list(df.drop_duplicates("label").sort_values("label").action)
    jogging = classes.index("jogging")

    loaders, labels = {}, {}
    for split in ("val", "test"):
        items = split_items(df, split)
        loaders[split] = DataLoader(ClipDataset(items, cfg), batch_size=16)
        labels[split] = np.array([it["label"] for it in items])

    model = VideoMAEForVideoClassification.from_pretrained(
        cfg["train"]["model"], num_labels=len(classes), ignore_mismatched_sizes=True).cuda()

    rows = []
    for path in sorted(folder.glob("step*.pt"), key=lambda p: int(p.stem[4:])):
        model.load_state_dict(torch.load(path, map_location="cuda"))
        preds = {split: predict(model, loader).argmax(1) for split, loader in loaders.items()}
        is_jogging = labels["test"] == jogging
        rows.append(dict(update=int(path.stem[4:]), val_acc=float((preds["val"] == labels["val"]).mean()),
                         test_acc=float((preds["test"] == labels["test"]).mean()),
                         test_jogging_recall=float((preds["test"][is_jogging] == jogging).mean())))
    table = pd.DataFrame(rows).round(4)
    out = OUT / "diagnostics" / f"{folder.name}_by_update.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    chosen = table.loc[table.val_acc.idxmax()]
    print(f"Validation would choose update {int(chosen['update'])}: test accuracy {chosen.test_acc:.3f}")
    print("Saved", out)

# ---------------------------------------------------------------- command line

COMMANDS = {"fidelity": fidelity_main, "results": results_main, "check-repro": check_repro_main,
            "diagnose": diagnose_main}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        print("Choose a command:", ", ".join(COMMANDS))
        sys.exit(1)
    command = sys.argv.pop(1)
    COMMANDS[command]()


if __name__ == "__main__":
    main()
