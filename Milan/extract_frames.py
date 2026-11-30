"""
Extract frames from KTH videos using 00sequences.txt.

Each line of 00sequences.txt looks like:
    person01_boxing_d1    frames    1-95, 96-185, 186-245, 246-360
meaning video person01_boxing_d1_uncomp.avi has 4 repetitions,
and the first one runs from frame 1 to frame 95.

Usage (in Colab):
    python extract_frames.py --videos /content/kth --seq /content/kth/00sequences.txt \
        --out /content/drive/MyDrive/SynthPose-Data/frames --mode image
    (--mode clip saves 16 frames per repetition instead of 1)
"""
import argparse
import os
import re

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")  # hide harmless decoder warnings
import cv2

CLASSES = {"handwaving", "handclapping", "boxing"}

# Official KTH person split (Schuldt et al., ICPR'04)
TRAIN = {11, 12, 13, 14, 15, 16, 17, 18}
VAL = {19, 20, 21, 23, 24, 25, 1, 4}
TEST = {22, 2, 3, 5, 6, 7, 8, 9, 10}


def parse_sequences(path):
    """Return {video_name: [(start, end), ...]} for the 3 classes we use."""
    seqs = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"\s*(person\d+_(\w+?)_d\d)\s+frames\s+(.+)", line)
            if not m:
                continue  # header text or blank line
            name, action, ranges = m.groups()
            if action not in CLASSES:
                continue
            pairs = re.findall(r"(\d+)\s*-\s*(\d+)", ranges)
            seqs[name] = [(int(a), int(b)) for a, b in pairs]
    return seqs


def split_for(person_id):
    if person_id in TRAIN:
        return "train"
    if person_id in VAL:
        return "val"
    return "test"


def pick_frames(start, end, mode):
    """Frame numbers to save (1-indexed, as in 00sequences.txt)."""
    if mode == "image":
        return [(start + end) // 2]  # middle of the repetition
    n = 16
    step = (end - start) / (n - 1)
    return [round(start + i * step) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="folder with the .avi files")
    ap.add_argument("--seq", required=True, help="path to 00sequences.txt")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--mode", choices=["image", "clip"], default="image")
    args = ap.parse_args()

    seqs = parse_sequences(args.seq)
    saved, missing = 0, []

    for name, reps in sorted(seqs.items()):
        video = os.path.join(args.videos, name + "_uncomp.avi")
        if not os.path.exists(video):
            missing.append(name)
            continue

        person = int(re.match(r"person(\d+)", name).group(1))
        action = name.split("_")[1]
        split = split_for(person)

        # Read the whole video once (KTH videos are tiny), instead of
        # seeking frame by frame, which is slow on DivX files.
        cap = cv2.VideoCapture(video)
        all_frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            all_frames.append(frame)
        cap.release()

        for r, (start, end) in enumerate(reps):
            frames = pick_frames(start, end, args.mode)
            if args.mode == "image":
                folder = os.path.join(args.out, split, action)
            else:
                folder = os.path.join(args.out, split, action, f"{name}_r{r}")
            os.makedirs(folder, exist_ok=True)

            for i, fno in enumerate(frames):
                idx = min(fno - 1, len(all_frames) - 1)  # file counts from 1
                if idx < 0:
                    continue
                frame = all_frames[idx]
                if args.mode == "image":
                    fname = f"{name}_r{r}.jpg"
                else:
                    fname = f"{i:02d}.jpg"
                cv2.imwrite(os.path.join(folder, fname), frame)
                saved += 1
        print(f"done {name}", flush=True)

    print(f"Saved {saved} frames from {len(seqs) - len(missing)} videos.")
    if missing:
        print(f"{len(missing)} videos not found, e.g. {missing[:3]}")


if __name__ == "__main__":
    main()
