# SynthMotion — Ziyi's Contribution

**ECE 649 Generative AI · University of Miami · Fall 2026**

This directory documents my contributions to the team project [SynthMotion: Generative Video Augmentation for Action Recognition](https://github.com/milandiaz/Generative-AI-class-project). The goal of the team project is to investigate pose-conditioned synthetic video augmentation for human action recognition on the KTH dataset.

## 1. Contributions

- **KTH data preparation:** prepared walking, jogging, and running clips using 16 frames per annotated repetition and person-disjoint train, validation, and test splits.
- **Pose extraction:** implemented MediaPipe Pose Landmarker processing of real frames and synthetic videos, saving 33 body landmarks, detection metadata, and visualizations; provided optional OpenPose-style pose-map export.
- **Synthetic video quality assessment:** developed a skeleton-based review pipeline using pose detection, lower-limb visibility, temporal motion, and approximate limb-length stability. The pipeline ranks clips for manual review rather than automatically rejecting them.
- **VideoMAE baselines:** implemented, trained, and evaluated two real-only classifiers: Model A (frozen backbone and trained classification head) and Model B (full fine-tuning).

Video generation and the synthetic-augmented classifier (Model C) are separate team contributions. See the [team README](../README.md) for the overall pipeline and team attribution.

## 2. Original Git history

The original implementation commits are preserved in the team repository under the GitHub account `zee2cross`:

| Contribution | Original commit |
|---|---|
| MediaPipe pose extraction | [74cf4d4](https://github.com/milandiaz/Generative-AI-class-project/commit/74cf4d47376c7ed7b865614b636841c970494c1a) |
| Synthetic video pose extraction and VideoMAE baselines | [65eea3c](https://github.com/milandiaz/Generative-AI-class-project/commit/65eea3cfa65705e0c394834b81356b7208c2e523) |
| Pose-based synthetic video quality assessment | [0118f3f](https://github.com/milandiaz/Generative-AI-class-project/commit/0118f3fd431fe12737c3af7a042c83adb12dadad) |

## 3. Results

The VideoMAE baselines were evaluated on 432 held-out real KTH clips from nine test subjects. Both models used the same train/validation/test subject split and three action classes: walking, jogging, and running.

| Model | Training strategy | Accuracy | Macro-F1 |
|---|---|---:|---:|
| A | Frozen backbone; train classification head | 78.01% | 78.09% |
| B | Full fine-tuning | 80.79% | 80.79% |

The KTH classification dataset contains 1,200 clips: 384 training, 384 validation, and 432 test clips, each with 16 frames.

The synthetic quality pipeline processed 240 videos: 100 jogging, 88 running, and 52 walking. It assigned 12 high-, 131 medium-, and 97 low-priority manual-review flags. These priorities are heuristic indicators, not ground-truth quality labels. The method does not verify action correctness, visual realism, or correspondence to the original conditioning pose. Source splits are inferred from filenames; only confirmed training-source clips should be considered for training augmentation.

Recorded results: [A/B comparison](results/AB_test_comparison.csv), [Model A](results/baseline_A_frozen/), [Model B](results/baseline_B_finetuned/), and [synthetic quality reports](results/synthetic_quality/).

The team Model C was evaluated on a different, smaller test set; its scores are not a controlled comparison against A and B.

## 4. Code and data availability

The runnable source code is under `Code/` in the **repository root**. This `Ziyi/` directory groups personal source copies and recorded results for review. Run commands from the repository root, not from `Ziyi/`.

- Official KTH dataset: https://www.csc.kth.se/cvap/actions/
- Team shared Google Drive: https://drive.google.com/drive/u/2/folders/1FaYZGd_9NZpfNi466uWLQ--b1KJhhUOl
- **Personal data and model archive:** [SynthMotion supplementary artifacts (Google Drive)](https://drive.google.com/drive/folders/1dWgsf22HL_ew6A4iIo21tU4aJPF6gvTC?usp=drive_link)
- MediaPipe Pose Landmarker Full and pretrained VideoMAE weights can be downloaded using the supplied scripts. The VideoMAE source is https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics.

GitHub contains source code, setup instructions, and recorded experimental results. Large binary artifacts, including the trained Model A/B weights (`model.safetensors`), bulk video/frame files, and pose arrays, are distributed separately through the personal Google Drive folder above. The supplementary archives have been uploaded to this folder. Follow the restoration instructions below to place the downloaded files in the expected local directories.

### Download and restore the supplementary artifacts

1. Clone the team repository (or use a local clone of its fork):

   ```bash
   git clone https://github.com/milandiaz/Generative-AI-class-project.git
   cd Generative-AI-class-project
   ```

2. Open the [personal Google Drive folder](https://drive.google.com/drive/folders/1dWgsf22HL_ew6A4iIo21tU4aJPF6gvTC?usp=drive_link) and download the supplementary archives. Use the team shared Drive for additional team-generated assets if needed.
3. Extract the data and model archives into a temporary directory, inspect their contents, and restore the corresponding files into the repository root. Preserve the relative paths below. Avoid creating extra nested directories such as `data/data/` or overwriting the source code. Keep an unmodified copy of the downloaded experimental artifacts.
4. For evaluation without retraining, verify that both A/B `best_model/` directories contain `model.safetensors`, `config.json`, and `preprocessor_config.json`, that each run has its own `run_config.json`, and that the full prepared KTH classification dataset is available. For the synthetic quality experiment, restore the exact 240 generated videos and their corresponding pose arrays, or regenerate the pose arrays from those same videos.

Expected local directory structure (the actual archive layout may vary):

```text
Generative-AI-class-project/
  Code/                                  # GitHub
  Dataset/
    00sequences.txt                      # GitHub
    frames/                              # Drive or regenerated
  data/
    raw/kth/                             # Official KTH downloads, if needed
    models/                              # Downloaded pretrained models
    synthetic/animatediff_v1/videos/     # Exact synthetic video inputs
    preprocessing/
      kth_action3_v1/                    # Prepared 16-frame classifier clips
      kth_mediapipe_full_v1/             # Real-frame pose outputs
      animatediff_mediapipe_full_v1/     # Synthetic-video pose outputs
    work/
      synthetic_quality/                # Quality reports and review gallery
      videomae_real_only/
        baseline_A_frozen/
          best_model/                   # config, preprocessor, trained weights
          run_config.json
        baseline_B_finetuned/
          best_model/
          run_config.json
  Ziyi/results/                          # Recorded results on GitHub
```

Use datasets and models according to their original licenses. The KTH dataset is for non-commercial use. Access or redistribute shared data and model artifacts only as permitted. Keep large artifacts outside ordinary Git commits.

## 5. Reproduce preprocessing and pose extraction

All commands below are run from the root of the cloned repository. Install the pose environment:

```bash
conda create -n synthmotion-pose python=3.11 -y
conda activate synthmotion-pose
python -m pip install -r Code/pose_extraction/requirements.txt
```

If the prepared classifier dataset is not available, download the walking, jogging, and running archives from KTH. Save them as `data/raw/kth/archives/<action>.zip` and extract the AVI files into `data/raw/kth/<action>/`:

```bash
for action in walking jogging running; do
  mkdir -p "data/raw/kth/$action"
  unzip -jn "data/raw/kth/archives/$action.zip" '*.avi' -d "data/raw/kth/$action"
done
```

Then run:

```bash
python Code/videomae_baseline/prepare_kth_action3.py --check-inputs
python Code/videomae_baseline/prepare_kth_action3.py
python Code/videomae_baseline/prepare_kth_action3.py --verify-only
```

The original pose-extraction experiment also uses `Dataset/frames/` containing boxing, handclapping, and handwaving clips. Restore those frames from the archive, or download the corresponding three KTH action archives, extract the AVIs into `data/raw/kth/<action>/`, and run:

```bash
for action in boxing handclapping handwaving; do
  python Code/extract_frames.py \
    --videos "data/raw/kth/$action" \
    --seq Dataset/00sequences.txt \
    --out Dataset/frames --mode clip
done
```

Download the pose model and process the real and synthetic data:

```bash
python Code/pose_extraction/download_model.py --model full
python Code/pose_extraction/run_pose_extraction.py --stage test
python Code/pose_extraction/run_pose_extraction.py --stage all
python Code/pose_extraction/run_video_pose_extraction.py --stage all --save-overlay-videos
```

Optional pose-map export:

```bash
python Code/pose_extraction/export_openpose_maps.py --model full --size 512
```

See [pose extraction guide](../Code/pose_extraction/README.md) and [video pose guide](../Code/pose_extraction/VIDEO_POSE_GUIDE.md). The pose maps are approximate OpenPose-style body maps; compatibility with a specific generator must be checked.

## 6. Reproduce synthetic video quality assessment

Restore the exact generated MP4 files and corresponding extracted pose arrays, or run synthetic pose extraction above. Keep the original filenames and directory structure.

```bash
conda activate synthmotion-pose
python Code/synthetic_quality/assess_pose_quality.py --stage check
python Code/synthetic_quality/assess_pose_quality.py --stage all
```

Open `data/work/synthetic_quality/review_gallery.html` locally. The video gallery requires the original videos or overlay MP4s at their expected relative paths. See the [quality assessment guide](../Code/synthetic_quality/README.md).

## 7. Reproduce VideoMAE evaluation

Create a separate Python environment and install a GPU-compatible PyTorch build. The CUDA 12.8 command below is an example; select a wheel compatible with your system.

```bash
conda create -n synthmotion-videomae python=3.11 -y
conda activate synthmotion-videomae
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r Code/videomae_baseline/requirements_train.txt
python Code/videomae_baseline/validate_training_data.py
```

After restoring the trained A/B `best_model/` directories and their `run_config.json` files from shared storage, check that `data_root` in both restored `run_config.json` files resolves to your local `data/preprocessing/kth_action3_v1` directory. If needed, edit only that path in the restored copies; the evaluation script explicitly checks it. Preserve the dataset and class mapping.

Run the following commands to evaluate the restored models. These commands write evaluation reports into the restored run directories, so retain the original archives separately:

```bash
python Code/videomae_baseline/evaluate_videomae.py --mode A --split test
python Code/videomae_baseline/evaluate_videomae.py --mode B --split test
python Code/videomae_baseline/compare_baselines.py
```

The expected outputs include test-set accuracy, macro-F1, per-clip predictions, confusion matrices, and the A/B comparison. If CUDA is unavailable, pass `--allow-cpu` to each evaluation command; CPU evaluation will be slower.

## 8. Reproduce training from scratch (optional)

```bash
python Code/videomae_baseline/download_videomae.py
python Code/videomae_baseline/train_videomae.py --mode A --epochs 10 --batch-size 4 --output-root data/work/videomae_reproduced
python Code/videomae_baseline/train_videomae.py --mode B --epochs 10 --batch-size 4 --output-root data/work/videomae_reproduced
python Code/videomae_baseline/evaluate_videomae.py --mode A --split test --output-root data/work/videomae_reproduced
python Code/videomae_baseline/evaluate_videomae.py --mode B --split test --output-root data/work/videomae_reproduced
python Code/videomae_baseline/compare_baselines.py --output-root data/work/videomae_reproduced
```

Training uses a separate output directory to protect the original artifacts. See the [VideoMAE training guide](../Code/videomae_baseline/TRAINING_GUIDE.md) for environment details, validation-based checkpoint selection, and GPU memory considerations. Original results are recorded under `Ziyi/results/`; reproductions can vary with the software and hardware environment.

## Reference

Schuldt, C., Laptev, I., and Caputo, B. Recognizing Human Actions: A Local SVM Approach. *ICPR*, 2004.
