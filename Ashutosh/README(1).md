# Ashutosh — Pose Extraction and Pose-Conditioned Video Generation

**SynthMotion** · ECE649 Generative AI, Fall 2026, University of Miami
Team: Milan, Ziyi, **Ashutosh**, Ziyang

![Original KTH running clip, its extracted pose, and the generated clip](examples/running_original_pose_generated.gif)

## What this part does

Action classifiers trained on small video datasets often learn the *background* instead of the *movement*.
SynthMotion keeps the movement of a real KTH clip as a skeleton and lets a video diffusion model repaint everything
else: a new person, new clothes, a new place and new light. The movement is unchanged, so the action label
(walking, jogging, running) carries over with no new annotation.

My part of the pipeline:

| Step | What I built | Script |
|---|---|---|
| 2 | **Pose extraction**: MediaPipe on 4× upscaled frames, tracked forwards and backwards, 33 landmarks → 18 OpenPose joints | `code/extract_pose.py` |
| 3 | **Video generation**: Stable Diffusion 1.5 (epiCRealism) + ControlNet OpenPose + AnimateLCM, 6 steps, with a provenance record per clip | `code/generate_videos.py` |
| 3b | **Same pose, four prompts** demo | `code/generate_videos.py --same-pose-demo` |
| 3c | **Pose fidelity**: PCK of each generated clip against its own source, with a wrong-source control | `code/evaluate.py fidelity` |
| 3d | **Results**: every table, figure and example video | `code/evaluate.py results` |
| — | **C_gen training** (model C) and the **seed 2 diagnosis** | `code/evaluate.py diagnose` |

## Key results

| Measure | Result |
|---|---|
| Frames with a detected pose | **80.1%** of frames in 562 training clips; 397 clips usable, 300 used as sources |
| Clips generated | **300** in 1.77 h on one 8 GB laptop GPU (21.2 s per clip, 7.52 GB peak), 281 distinct prompts |
| Motion kept (aligned PCK) | **91.5%** of joints match their own source, vs **74.8%** for a wrong-source control |
| Clips beating their control | **97.7%** at the strict limit (a quarter of a torso length) |
| Reproducibility | 562 / 562 pose files identical on a rerun; clip 0 regenerated bit-identically from its seed |
| Passed quality control (step 4, Ziyi) | 218 of 300 clips |
| Test accuracy, mean of 3 seeds | A_real 92.0% · B_conv 93.5% · **C_gen 88.8%** (seeds 0/1/2: 93.0 / 95.2 / 78.3) |
| Seed 2 diagnosis | Validation picked update 150, where 37 of 52 jogging clips were called "running"; the same run reached 93.0% by update 400 |

C_gen was the best model on seeds 0 and 1. With seed variation counted, the gap to B_conv is not significant.

## Folder structure

```
Ashutosh/
├── README.md
├── requirements.txt
├── .gitignore           keeps data/, model downloads and checkpoints out of GitHub
├── code/
│   ├── common.py            shared helpers: config, paths, video reading, clip loading
│   ├── pose_utils.py        MediaPipe wrapper, 33→18 joint mapping, skeleton drawing, DTW
│   ├── extract_pose.py      step 2
│   ├── generate_videos.py   steps 3 and 3b
│   ├── evaluate.py          step 3c, step 3d, reproducibility check, checkpoint diagnosis
│   ├── config.yaml          every setting (models, prompts, thresholds, seeds)
│   └── run_pipeline.ps1     runs steps 2 → 3d in order (Windows)
├── examples/                original → pose → generated videos and GIFs, keypoint overlays, same-pose demos
└── results/
    ├── tables/              summary.json (every number), pose, preservation and appearance tables
    ├── figures/             report figures (fig1–fig4) and slide figures (figures/slides/)
    ├── outputs/             pipeline outputs: manifest and split, 562 pose files, provenance.jsonl,
    │                        qc.csv, pose_fidelity.csv, skeleton videos, re-detected poses, same-pose demo
    └── training/            A_real / B_conv / C_gen results, seed analysis, seed 2 diagnosis, logs, predictions
```

## Setup

Requirements: **Python 3.11** and an **NVIDIA GPU with at least 8 GB** (tested on an RTX 5060 Laptop GPU).
The pose check and the result tables also run on CPU from the stored outputs.

```bash
# from the Ashutosh/ folder
python -m venv .venv
.venv\Scripts\activate                # Windows   (Linux/macOS: source .venv/bin/activate)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The Hugging Face models and the MediaPipe pose model download automatically on first use.

## Data and models

| What | Where |
|---|---|
| KTH action dataset (walking, jogging, running) | [KTH project page](https://www.csc.kth.se/cvap/actions/), also in our shared [Google Drive – pose_data](https://drive.google.com/drive/u/2/folders/1FaYZGd_9NZpfNi466uWLQ--b1KJhhUOl) |
| Base image model | [emilianJR/epiCRealism](https://huggingface.co/emilianJR/epiCRealism) (Stable Diffusion 1.5) |
| Motion module and LCM LoRA | [wangfuyun/AnimateLCM](https://huggingface.co/wangfuyun/AnimateLCM) |
| Pose ControlNet | [lllyasviel/control_v11p_sd15_openpose](https://huggingface.co/lllyasviel/control_v11p_sd15_openpose) |
| Pose detector | [MediaPipe Pose Landmarker (full)](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) |
| Classifier (training) | [MCG-NJU/videomae-small-finetuned-kinetics](https://huggingface.co/MCG-NJU/videomae-small-finetuned-kinetics) |

Put the KTH folders in `Ashutosh/data/walking/`, `data/jogging/` and `data/running/` (or change `data.root` in
`code/config.yaml`). The `data/` folder is not committed to GitHub.

## How to run

All commands run from `Ashutosh/code/`.

**Quick check, no GPU needed:** recompute the pose-fidelity scores from the stored re-detected poses.
This reproduces `results/outputs/synthetic/animatediff/pose_fidelity.csv` exactly (91.5% vs 74.8%).

```bash
cd code
python evaluate.py fidelity
```

**Full pipeline** (about 2 hours of GPU time from scratch):

```bash
python extract_pose.py                    # step 2: pose of every training clip  -> results/outputs/pose/
python generate_videos.py                 # step 3: the 300 generated clips      -> results/outputs/synthetic/animatediff/
python generate_videos.py --same-pose-demo  # step 3b: same skeleton, four prompts
python evaluate.py fidelity               # step 3c: PCK against source and control
python evaluate.py results                # step 3d: tables, figures, example videos -> results/, examples/
```

On Windows the same sequence runs with `powershell -ExecutionPolicy Bypass -File run_pipeline.ps1`.
Finished work is reused: pose files are cached, and generation skips clips already in `provenance.jsonl`.

**Other commands**

```bash
python generate_videos.py --budget 30 --conditioning-scale 0.5 --tag cs0.5   # ablation set
python evaluate.py check-repro --fresh "path/to/fresh/outputs"               # compare a fresh run with the stored one
python evaluate.py diagnose --dir path/to/C_gen_s2 --train-code path/to/training/code   # seed 2 checkpoint diagnosis
```

## Steps from teammates that this part uses

My scripts read the outputs of two teammates' steps. Those outputs are already included in `results/outputs/`,
so steps 2 to 3d and the stored results work without rerunning them.

| Step | Owner | Needed for | Included output |
|---|---|---|---|
| Step 1: clips and person split (`step1_prepare_data.py`) | Milan | steps 2 and 3d | `results/outputs/manifest/real_clips.csv` (the 160×120 clip files are regenerated by step 1) |
| Step 4: quality control (`step4_quality_control.py`) | Ziyi | steps 3c and 3d | `results/outputs/synthetic/animatediff/qc.csv`, `manifest/qc_thresholds.json` |
| Step 5: training (`step5_train.py`, shared) | Ziyi (A, B), Ashutosh (C) | C_gen runs, diagnosis | `results/training/` |
| Steps 6 and 6b: evaluation and statistics | Ziyang | accuracy tables | `results/training/results/`, `results_seed_analysis/` |

To train C_gen, run the shared training script with `--run C_gen`, with its `data_root` pointing to
`Ashutosh/results` (the paths in `provenance.jsonl` start with `outputs/...`).

## Not included

- The KTH videos (download links above).
- The 300 full-size 512×384 generated videos and their 160×120 training copies (about 340 MB). Any clip can be
  rebuilt bit-identically from its record in `results/outputs/synthetic/animatediff/provenance.jsonl`.
- Trained classifier weights and downloaded model files.

## Notes

- `results/training/runs/*_s345` is one extra run outside the 3-seed plan and is not part of any mean.
- Not run yet: the domain-shift test (train on outdoor scenarios d1–d3, test on indoor d4), more seeds for C_gen,
  and a comparison with Stable Video Diffusion.
- References: KTH (Schüldt, Laptev, Caputo, ICPR 2004); Latent Diffusion (Rombach et al., CVPR 2022);
  ControlNet (Zhang et al., ICCV 2023); AnimateDiff (Guo et al., ICLR 2024); AnimateLCM (Wang et al., 2024);
  BlazePose (Bazarevsky et al., 2020); VideoMAE (Tong et al., NeurIPS 2022).
