# AnimateDiff video pose extraction

This module is an addition to the existing MediaPipe image/frame pipeline. It does not change the existing code, frames, or video files.

## Input and output

- Input: `data/synthetic/animatediff_v1/videos/*.mp4`
- Model: `data/models/mediapipe/pose_landmarker_full.task`
- Output: `data/preprocessing/animatediff_mediapipe_full_v1/`
- Output folders: `keypoints/`, `visualizations/`, `metadata/`

The uploaded archive contains 240 AnimateDiff-generated MP4s (100 jogging, 88 running, 52 walking). Each checked video has 16 frames, 512 x 384 resolution, and 6.25 FPS. This is synthetic data, not the original KTH dataset.

## Prepare files

From the project root:

```bash
mkdir -p data/synthetic/animatediff_v1
unzip -n ~/Downloads/videos-20261026T170925Z-1-001.zip -d data/synthetic/animatediff_v1
find data/synthetic/animatediff_v1/videos -type f -name '*.mp4' | wc -l
```

Expected: `240`.

If the existing `synthpose-pose` Conda environment is ready, use it. Otherwise install dependencies from the existing `Code/pose_extraction/requirements.txt`. You can reuse the already downloaded Full task model.

## One video

```bash
conda activate synthpose-pose
cd /media/zee/Data/projects/Generative-AI-class-project
python Code/pose_extraction/run_video_pose_extraction.py --stage test
```

The script selects one MP4 (alphabetically first) and writes:

- One NPZ file with image landmarks, world landmarks, timestamps and quality flags
- One 16-frame montage JPEG
- One overlay MP4 that contains the original video with skeletons drawn on top
- JSON / CSV metadata with action, source person ID, inferred original KTH split, and detection statistics

The exact montage and overlay paths are printed in the terminal. Inspect the overlay for pose and temporal consistency before processing all videos.

To choose a specific MP4:

```bash
python Code/pose_extraction/run_video_pose_extraction.py --video \
  data/synthetic/animatediff_v1/videos/animatediff_0262_person07_walking_d2_w3.mp4
```

## Full batch

```bash
python Code/pose_extraction/run_video_pose_extraction.py --stage all
```

This produces an NPZ and montage for each video, but only saves overlay MP4s if `--save-overlay-videos` is added. Completed files are reused on restart; use `--force` to recompute.

The video MediaPipe mode tracks pose across video frames, with timestamps computed from the stored FPS. A fresh detector is created for each video, so tracking state cannot leak between clips. No intermediate images are created in the input directory.

## Data leakage warning

The filenames contain a source-person ID. The script looks this ID up in the existing person-level KTH frame splits and records `source_split`. In the supplied ZIP, these IDs correspond to 80 training, 51 validation, and 109 test videos. This is a conservative grouping based on filenames, not independently verified generation provenance. **Do not put synthetic clips from validation/test source people into classifier training.** The actions in this archive are `jogging`, `running`, and `walking`, not the `boxing`, `handclapping`, `handwaving` actions in the current KTH frames folder.

Ensure `/data/` is in `.gitignore` so generated MP4s, model weights, and processing results are excluded from the repository.
