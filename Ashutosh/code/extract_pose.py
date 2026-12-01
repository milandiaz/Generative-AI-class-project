# Owner: Ashutosh — Step 2: MediaPipe pose extraction on training clips.
"""Step 2 - Extract human pose from the TRAINING clips with MediaPipe.

  * 33 body landmarks per frame -> results/outputs/pose/<clip_id>.npz (also a person mask per frame)
  * pose_index.csv lists the detection rate of every clip

Only training clips are used, so synthetic data can never leak test people.
Runs on several CPU cores in parallel.
Run: python extract_pose.py [--workers 8]
"""
import argparse
import hashlib
from multiprocessing import Pool

import numpy as np
from tqdm import tqdm

from common import PATHS, ensure_dirs, load_clip, load_config, load_manifest, resolve_path
from pose_utils import PoseExtractor, detection_rate

_extractor = None


def _init(url, upscale):
    global _extractor
    _extractor = PoseExtractor(url, upscale, masks=True)


def _process(args):
    clip_id, path = args
    out = PATHS["pose"] / f"{clip_id}.npz"
    frames = load_clip(resolve_path(path))
    md5 = hashlib.md5(frames.tobytes()).hexdigest()
    try:                                    # reuse only if computed from exactly this clip
        cached = np.load(out)
        assert str(cached["clip_md5"]) == md5
        lms = cached["landmarks"]
    except Exception:                       # missing, stale, or half-written by an interrupted run
        lms, masks = _extractor(frames)
        np.savez_compressed(out, landmarks=lms, masks=masks, clip_md5=md5)
    return clip_id, detection_rate(lms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config()
    ensure_dirs()
    df = load_manifest()
    train = df[df.split == "train"]

    jobs = list(zip(train.clip_id, train.path))
    with Pool(args.workers, initializer=_init, initargs=(cfg["pose"]["model_url"], cfg["pose"]["upscale"])) as pool:
        rates = dict(tqdm(pool.imap_unordered(_process, jobs), total=len(jobs), desc="pose"))
    idx = train[["clip_id", "action"]].assign(detection_rate=train.clip_id.map(rates))
    idx.to_csv(PATHS["manifest"] / "pose_index.csv", index=False)

    ok = idx.detection_rate >= cfg["pose"]["min_detection_rate"]
    print(idx.groupby("action").detection_rate.describe()[["mean", "50%"]])
    print(f"{ok.sum()} / {len(idx)} training clips have a pose in >= "
          f"{cfg['pose']['min_detection_rate']:.0%} of frames (usable as generation sources).")


if __name__ == "__main__":
    main()
