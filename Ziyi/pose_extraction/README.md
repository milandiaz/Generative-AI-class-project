# KTH MediaPipe Pose Extraction

Standalone extension for SynthPose. Does not change `Code/extract_frames.py` or
`Dataset/frames/`. The downloaded model goes to `data/models/mediapipe/` and all outputs go
to `data/preprocessing/kth_mediapipe_full_v1/` by default.

## 1. Prepare environment (from the project root)

```bash
conda create -n synthpose-pose python=3.11 -y
conda activate synthpose-pose
python -m pip install -r Code/pose_extraction/requirements.txt
```

## 2. Download the model (internet required once)

```bash
python Code/pose_extraction/download_model.py --model full
```

The official MediaPipe Pose Landmarker Full bundle is saved under
`data/models/mediapipe/`. It is reused across runs.

## 3. Test three clips (one per action from the train split)

```bash
python Code/pose_extraction/run_pose_extraction.py --stage test --model full
```

Inspect `data/preprocessing/kth_mediapipe_full_v1/visualizations/train/*/*_montage.jpg` and
`data/preprocessing/kth_mediapipe_full_v1/metadata/summary.json`.

For example, test using optional MP4 previews:

```bash
python Code/pose_extraction/run_pose_extraction.py --stage test --save-preview-videos
```

## 4. Process all frames

```bash
python Code/pose_extraction/run_pose_extraction.py --stage all --model full
```

Running the same command again reuses complete clips. Partial runs can be
resumed; do not delete the generated output folder. `--force` replaces the
**generated** files for selected clips, never the original frames.

## Outputs

```
data/preprocessing/kth_mediapipe_full_v1/
  keypoints/train/boxing/person11_boxing_d1_r0.npz
  visualizations/train/boxing/person11_boxing_d1_r0_montage.jpg
  metadata/frames.csv
  metadata/clips.csv
  metadata/summary.json
  metadata/per_clip/train/boxing/person11_boxing_d1_r0.json
  pose_maps/          # ONLY after optional export step
```

The `.npz` file contains:

- `landmarks_image`: `(N, 33, 5)` float32 array, columns are `x`, `y`, `z`,
  `visibility`, `presence`. `x` and `y` are normalized to image width and
  height; `z` is the MediaPipe relative depth.
- `landmarks_world`: `(N, 33, 5)` float32 array, with world XYZ in meters
  when provided by the model (otherwise NaNs).
- `pose_detected`: `(N,)` boolean array.
- `image_sizes`: `(N, 2)` integer array containing `(width, height)`.
- `frame_names`: `(N,)` names such as `00.jpg`.
- `source_frames`: `(N,)` paths of original source frames.

Failed detections are **not discarded**: their landmark arrays contain NaNs
and corresponding rows in the CSV file report `pose_detected=0`.

Example reading an output file:

```python
import numpy as np
with np.load("data/preprocessing/kth_mediapipe_full_v1/keypoints/train/boxing/person11_boxing_d1_r0.npz") as clip:
    print(clip["landmarks_image"].shape)  # (16, 33, 5)
    print(clip["pose_detected"].sum())
```

## 5. Optional pose-map export for AnimateDiff experiments

This does **not** rerun the MediaPipe model.

```bash
python Code/pose_extraction/export_openpose_maps.py --model full --size 512
```

Creates 512x512 black-background approximations of COCO/OpenPose 18-joint
pose maps at `data/preprocessing/kth_mediapipe_full_v1/pose_maps/<split>/<action>/<clip>/<frame>.png`.
These images are **not guaranteed to be compatible** with your teammates'
AnimateDiff pipeline. Confirm the conditioning model/preprocessor and the
expected pose format before using them for generation. They do not include
hand or face keypoints and do not fill missing joints.

## Implementation details

- Only the **first person** (`num_poses=1`) is predicted for each image.
- Independent **IMAGE** mode is used. The KTH clip frames were sampled at
  varying intervals from the original video; the existing image filenames do
  not contain real timestamps. This prevents inventing frame timestamps.
- The preview montages are enlarged for viewing; model inference operates at
  the source 160x120 size unless you explicitly use `--input-scale 2`.
- A frame with body keypoints can still have poor arm visibility. We report
  this separately as `arms_reliable` (shoulders, elbows and wrists all visible
  at or above the configured threshold and inside the frame).
- Keep the subject-level splits already present in `Dataset/frames`. A safety
  check stops processing if a person appears in more than one split.
- CPU-only execution is the reliable default in MediaPipe Tasks for Linux;
  no GPU environment is required.

## Version control

Commit only code, not the downloaded model or generated outputs. You can add
this rule to your **local** `.git/info/exclude` without changing teammate files:

```
/data/models/
/data/preprocessing/
```

The original `Dataset/frames/` should also remain excluded from Git if it is
not already tracked. The model and generated dataset outputs live in the new
`data/` directory and should not be committed. Upload large outputs to the team's shared drive.

## Model source

Official Google AI Edge MediaPipe Pose Landmarker documentation:
https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker/python

Official model bundle:
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
