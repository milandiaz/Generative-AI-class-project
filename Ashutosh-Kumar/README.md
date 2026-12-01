# SynthMotion — Ashutosh: Pose Extraction and Video Generation

**ECE649 Generative AI · Fall 2026 · University of Miami**
Team: Milan, Ziyi, **Ashutosh**, Ziyang

![Original video, extracted pose and generated video](examples/running_original_pose_generated.gif)

## What this part does

Action-recognition models trained on small video datasets often learn the **background** instead of the **movement**.
SynthMotion keeps the movement of a real video and changes everything else:

1. **Find the body.** MediaPipe finds the person's body in every frame of a real KTH video.
2. **Make a stick figure.** The body points are turned into a stick figure (OpenPose format).
3. **Generate a new video.** Stable Diffusion + ControlNet + AnimateLCM draw a new person in a new place, following the
   stick figure, so the movement stays the same.
4. **Check the motion.** MediaPipe runs again on the new video to check that the movement really stayed the same.

Because the movement does not change, the action label (walking, jogging, running) stays correct, with no new labelling.

---

## Folder structure

```
Ashutosh/
├── README.md               this guide
├── requirements.txt        Python packages
├── .gitignore              keeps data, model downloads and checkpoints out of Git
├── code/
│   ├── common.py           shared helpers: settings, folder paths, reading videos
│   ├── pose_utils.py       MediaPipe body tracking and stick-figure drawing
│   ├── extract_pose.py     step 2 — find the body in every training video
│   ├── generate_videos.py  step 3 — make the new videos (and the same-pose demo)
│   ├── evaluate.py         step 3c/3d — motion check, tables, figures, extra tools
│   ├── config.yaml         every setting in one place
│   ├── run_pipeline.ps1    runs all steps in order (Windows)
│   └── run_pipeline.sh     runs all steps in order (Linux / macOS)
├── examples/               example videos and GIFs (original → pose → new video)
└── results/
    ├── tables/             result tables; summary.json has every number
    ├── figures/            figures for the report and slides
    ├── training/           model C training results, seed analysis and figures
    ├── samples/            a few example files, one per action, with a short guide
    └── full_results.zip    every pipeline file (body poses, video records, quality checks, training runs)
```

`full_results.zip` keeps the folder small. Unzip it only when you want to run the code (see below).

---

## Option A — Quick check (no GPU, a few minutes)

This re-computes the motion check from the saved results. It needs no GPU, no dataset and no model downloads.

**1. Install Python 3.11** from [python.org](https://www.python.org/downloads/) (tick "Add Python to PATH" on Windows).

**2. Open a terminal in the `Ashutosh` folder** and create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

| System | Command |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (Command Prompt) | `.venv\Scripts\activate.bat` |
| Linux / macOS | `source .venv/bin/activate` |

**3. Install the small set of packages the check needs:**

```bash
pip install numpy pandas scipy matplotlib opencv-python "imageio[ffmpeg]" pyyaml tqdm
```

**4. Unpack the full results** (one command, works on Windows, Linux and macOS). This creates `results/outputs/`:

```bash
python -m zipfile -e results/full_results.zip results
```

**5. Run the check:**

```bash
cd code
python evaluate.py fidelity
```

**What you should see:** a small table per action, ending with `Saved ...pose_fidelity.csv`.
The file `results/outputs/synthetic/animatediff/pose_fidelity.csv` is rewritten with the same values as before,
which shows the result is reproducible.

---

## Option B — Full pipeline (NVIDIA GPU)

### What you need

- **Python 3.11**
- **An NVIDIA GPU with at least 8 GB of memory** (tested on an RTX 5060 Laptop GPU)
- Several GB of free disk space for the models, which download automatically the first time
- About **2 hours** of GPU time to generate all 300 videos

### Step 1 — Install everything

From the `Ashutosh` folder, with the virtual environment active (see Option A, step 2):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Check that PyTorch can see the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

It should print `True`.

### Step 2 — Get the data

1. Download the **KTH action dataset** (walking, jogging and running) from the
   [KTH project page](https://www.csc.kth.se/cvap/actions/), or from our shared
   [Google Drive – pose_data](https://drive.google.com/drive/u/2/folders/1FaYZGd_9NZpfNi466uWLQ--b1KJhhUOl) folder.
2. Put the videos in a `data` folder next to `code`:

```
Ashutosh/
└── data/
    ├── walking/   *.avi
    ├── jogging/   *.avi
    └── running/   *.avi
```

To use another location, change `data: root:` in `code/config.yaml`.

3. **Cut the videos into clips** with Milan's step 1 script (`step1_prepare_data.py`, in Milan's folder of the
   repository). My code reads its output from `results/outputs/manifest/real_clips.csv` and `results/outputs/clips/real/`.
   The video list from our run is in `full_results.zip`, so the split of people into train, validation and test stays the same.

### Step 3 — Run my part

First unpack the full results, if you have not done it yet (from the `Ashutosh` folder):

```bash
python -m zipfile -e results/full_results.zip results
```

**Easiest: run everything at once** from the `code` folder.

```powershell
# Windows
cd code
powershell -ExecutionPolicy Bypass -File run_pipeline.ps1
```

```bash
# Linux / macOS
cd code
bash run_pipeline.sh
```

**Or run each step yourself**, from the `code` folder:

| Step | Command | What it does |
|---|---|---|
| 2 | `python extract_pose.py` | finds the body in every training video |
| 3 | `python generate_videos.py` | makes the 300 new videos (the long step, about 2 hours) |
| 3b | `python generate_videos.py --same-pose-demo` | one stick figure, four different prompts |
| 3c | `python evaluate.py fidelity` | checks that the movement stayed the same |
| 3d | `python evaluate.py results` | builds all tables, figures and example videos |

Notes:

- **Finished work is reused.** If a run stops, run the same command again and it continues where it left off.
- **Step 3c needs Ziyi's quality-check results** (`results/outputs/synthetic/animatediff/qc.csv`). They are in `full_results.zip`.
- **Step 3d needs the clip files from step 1** and the full generated videos from step 3.

### Where the results go

| Output | Location |
|---|---|
| Body poses | `results/outputs/pose/` |
| New videos and their records | `results/outputs/synthetic/animatediff/` (`provenance.jsonl` has every prompt and seed) |
| Motion check | `results/outputs/synthetic/animatediff/pose_fidelity.csv` |
| Tables (every number) | `results/tables/summary.json` |
| Figures | `results/figures/` |
| Example videos | `examples/` |
| Small examples to look at | `results/samples/` (see its README) |

---

## Extra tools

All run from the `code` folder.

```bash
# Check that a fresh run gives the same results as the saved ones
python evaluate.py check-repro --fresh "path/to/fresh/outputs"

# Explain a training run by scoring every saved checkpoint (used for the weak seed 2 run)
python evaluate.py diagnose --dir path/to/C_gen_s2 --train-code path/to/training/code

# Make a small test set of new videos with other settings
python generate_videos.py --budget 30 --conditioning-scale 0.5 --tag cs0.5
```

---

## Training model C

Model C is trained with the team's shared training script (`step5_train.py`), using the same settings as models A
and B. Only the data changes: real videos plus the new videos that passed the quality check.

```bash
python step5_train.py --run C_gen --seed 0
```

In the training script's `config.yaml`, set `data_root` to this folder's `results` directory. The paths in
`provenance.jsonl` start with `outputs/...`, relative to `results`.
Results from our runs are in `results/training/`; each run's details and test predictions are in `full_results.zip`.

---

## Troubleshooting

| Problem | What to do |
|---|---|
| `torch.cuda.is_available()` prints `False` | Reinstall PyTorch with the `--index-url .../cu128` command above, and update the NVIDIA driver. |
| `CUDA out of memory` | Close other programs that use the GPU. The pipeline needs about 8 GB. |
| `ModuleNotFoundError` | Activate the virtual environment, then run `pip install -r requirements.txt` again. |
| `results/outputs` or `provenance.jsonl` not found | Unpack the full results first: `python -m zipfile -e results/full_results.zip results` |
| `real_clips.csv` not found | Unpack the full results, or run Milan's step 1 script (Option B, step 2). |
| `qc.csv` not found | Unpack `full_results.zip`, or run Ziyi's quality-check script. |
| The first run is slow | The models (several GB) download once from Hugging Face and are reused afterwards. |
| PowerShell blocks the script | Use `powershell -ExecutionPolicy Bypass -File run_pipeline.ps1` as shown above. |
| PowerShell will not activate the virtual environment | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt. |
| MediaPipe model download fails | Check the internet connection; the pose model downloads once into `results/outputs/models/`. |

---

## Models used

| Model | Job |
|---|---|
| [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | finds the body in each frame |
| [Stable Diffusion 1.5 — epiCRealism](https://huggingface.co/emilianJR/epiCRealism) | draws each frame |
| [ControlNet OpenPose](https://huggingface.co/lllyasviel/control_v11p_sd15_openpose) | makes the body follow the stick figure |
| [AnimateLCM](https://huggingface.co/wangfuyun/AnimateLCM) | keeps the frames smooth, in only a few steps |
| [VideoMAE-Small](https://huggingface.co/MCG-NJU/videomae-small-finetuned-kinetics) | the action classifier trained in model C |

All models are pretrained. Nothing is trained during video generation.

---

## Not included

- **The KTH videos.** Download them as described above.
- **The full-size generated videos and model weights**, to keep the repository small. Any generated video can be
  made again exactly from its record in `results/outputs/synthetic/animatediff/provenance.jsonl`.

## Team

| Member | Part |
|---|---|
| Milan | Introduction and dataset: clips and the split by person |
| **Ashutosh** | **Pose extraction, video generation, motion check, training model C** |
| Ziyi | Quality checks and model training |
| Ziyang | Results, demo and conclusion |

**Dataset:** C. Schüldt, I. Laptev and B. Caputo, "Recognizing human actions: A local SVM approach," ICPR 2004.
