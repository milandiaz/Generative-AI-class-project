# KTH Walking/Jogging/Running Preprocessing (Standalone)

This adds an independent script under `Code/videomae_baseline/`. It imports but does NOT edit the team's `Code/extract_frames.py`, and it does NOT modify any original frames or videos.

## Input

```text
Dataset/00sequences.txt
Code/extract_frames.py
data/raw/kth/walking/person11_walking_d1_uncomp.avi
...
data/raw/kth/jogging/*.avi
data/raw/kth/running/*.avi
```

Download the three official KTH archives (`walking.zip`, `jogging.zip`, `running.zip`) to `data/raw/kth/archives/` and extract each action's videos into `data/raw/kth/<action>/`.

## Dependencies

Requires Python 3.10+ and `opencv-python`, `numpy`. Your existing `synthpose-pose` environment should already contain both:

```bash
conda activate synthpose-pose
python -c 'import cv2, numpy; print(cv2.__version__)'
```

## Commands (from repository root)

```bash
# Check raw video availability: 300 video files expected
python Code/videomae_baseline/prepare_kth_action3.py --check-inputs

# Process one 16-frame TRAIN clip from each class
python Code/videomae_baseline/prepare_kth_action3.py --smoke-test

# Open a 4x4 montage of a test clip
xdg-open data/preprocessing/kth_action3_v1/metadata/previews/person11_walking_d1_r0_montage.jpg

# Process all KTH annotated clips; restart-safe
python Code/videomae_baseline/prepare_kth_action3.py

# Verify all outputs and person-level split integrity
python Code/videomae_baseline/prepare_kth_action3.py --verify-only
```

## Output

```text
data/preprocessing/kth_action3_v1/
  train/walking/person11_walking_d1_r0/00.jpg ... 15.jpg
  train/jogging/...
  train/running/...
  val/<action>/<clip>/00.jpg ... 15.jpg
  test/<action>/<clip>/00.jpg ... 15.jpg
  metadata/clips.csv
  metadata/summary.json
  metadata/previews/*_montage.jpg   # 3 smoke-test montages
```

Expected with the original `Dataset/00sequences.txt`: 300 source AVIs, 1,200 clips (400 per action) and 19,200 sampled JPG frames. Split counts: train=384 clips, val=384, test=432. These are theoretical counts from the annotations; run `--verify-only` to confirm actual results.

The original KTH video numbers are 1-indexed in `00sequences.txt`. Sampling and subject splits are taken directly from `Code/extract_frames.py` in memory, with classes switched temporarily to walking/jogging/running. A person never appears in multiple splits.

## Safety

- No model is downloaded or trained; this is only preprocessing for VideoMAE.
- All input AVI files and existing `Dataset/frames` remain unchanged.
- Existing complete clips are reused; interrupted clips are completed on rerun.
- Missing or truncated source AVI frames are flagged rather than silently substituted.
- Skip committing `data/` to GitHub; add `/data/` to root `.gitignore` if needed.
