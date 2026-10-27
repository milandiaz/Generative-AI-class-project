# SynthPose - Pose-Based Synthetic Video Quality Review

This independent module reads **existing** MediaPipe pose arrays from AnimateDiff clips, computes pose anomaly indicators, and ranks clips for manual video review. It does **not** run pose inference, edit videos, reject examples, or train VideoMAE.

## Project paths

- Input NPZ files: `data/preprocessing/animatediff_mediapipe_full_v1/keypoints/<split>/<action>/<video_name>.npz`
- Existing overlay MP4s: `data/preprocessing/animatediff_mediapipe_full_v1/visualizations/<split>/<action>/*_overlay.mp4`
- Generated MP4s: `data/synthetic/animatediff_v1/videos/`
- Report output: `data/work/synthetic_quality/`
- Code: `Code/synthetic_quality/assess_pose_quality.py`

All paths are relative to the repository root. No other source code is changed.

## Run

From the repository root, activate your existing `synthpose-pose` environment (NumPy required):

```bash
conda activate synthpose-pose
python Code/synthetic_quality/assess_pose_quality.py --stage check
python Code/synthetic_quality/assess_pose_quality.py --stage smoke
xdg-open data/work/synthetic_quality/smoke/review_gallery.html
python Code/synthetic_quality/assess_pose_quality.py --stage all
xdg-open data/work/synthetic_quality/review_gallery.html
```

`check` only checks discovered file counts and missing overlays; no reports are written. `smoke` evaluates up to three clips per action without using dataset quantiles. `all` evaluates all available extracted NPZs.

## Metrics and interpretation

- `pose_detection_rate`: fraction of frames with at least one detected human pose.
- `leg_keypoint_coverage`: fraction of hip/knee/ankle landmarks with visible, finite and in-frame coordinates, including missing-pose frames in the denominator.
- `leg_frame_coverage`: fraction of frames with at least four of those six landmarks valid.
- `torso_keypoint_coverage`: shoulder/hip landmark coverage.
- `mean_leg_visibility`: average landmark visibility among detected frames (a model score, not a calibrated probability).
- `temporal_coverage`: fraction of adjacent-frame transitions usable for pose motion analysis.
- `leg_motion_p95`: 95th percentile of frame-to-frame lower-limb motion after pelvis centering and torso-length normalization; compare **within action category** only.
- `bone_length_cv`: across-frame variability of estimated thigh/shin lengths relative to torso size. Perspective, occlusion, and pose estimation error can affect it.

Flags combine interpretable absolute warnings with **within-action** 10th/90th percentile outliers (only when at least 15 usable clips are available). `high`, `medium`, and `low` mean manual-review priority only. They are **not** verified "bad", "uncertain", or "good" video labels. A high ranking is not an instruction to delete a video.

## Output files

- `quality_metrics.csv`: one row per generated video with pose metrics.
- `frame_metrics.csv`: one row per frame, useful for examining transitions.
- `quality_review.csv`: all videos sorted by review priority and reasons.
- `train_review_queue.csv`: only clips associated with **train** persons (still requires manual review).
- `review_gallery.html`: top 20 pose-anomaly candidates with existing overlay MP4 players.
- `quality_summary.json`: counts by action, split, review priority, and known limitations.
- `thresholds.json`: empirically derived per-action outlier cutoffs.
- `processing_errors.csv`: unreadable or mismatched NPZs, if any.
- `config.json`: run settings for reproducibility.

## Important limits

1. This module flags **pose anomalies**, not general video quality. It cannot assess clothing/background flicker, semantic correctness, identity stability, or whether the action matches an intended label.
2. It does **not** compare an AnimateDiff video to its original conditioning pose, because an exact frame correspondence has not been established.
3. `source_split` is taken from the existing MediaPipe output path, inherited from the KTH person-ID split; it is not a proof of source video provenance. Never add `val` or `test` persons to your model's train set.
4. Review the flagged videos visually before deciding to exclude any from synthetic-data training. Do not tune quality cutoffs using real test-set classification performance.
5. If the overlay MP4 is missing, the report marks it missing and still computes numeric pose quality. No MediaPipe reprocessing is needed.

`quality_metrics.csv` and `quality_review.csv` store **project-relative paths** for portability. The HTML report needs the accompanying `data/preprocessing/` and `data/synthetic/` folders in their original relative positions. Browser video playback depends on installed codecs; if an MP4 doesn't play inline, use its **Open MP4** link and open the file in a local player.
