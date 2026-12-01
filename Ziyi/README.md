# SynthMotion - Ziyi's Contribution

## Overview

This package includes MediaPipe pose extraction, KTH data
preparation, VideoMAE real-only classification baselines,
and pose-based synthetic video quality assessment.

The package contains the trained A/B best models,
experimental reports and representative examples.
Full datasets, pretrained model downloads, environments
and optimizer checkpoints are intentionally excluded.

Run all commands from the extracted Ziyi directory.

## 1. Data sources

KTH Human Action Dataset:
https://www.csc.kth.se/cvap/actions/

Team shared dataset:
https://drive.google.com/drive/u/2/folders/1FaYZGd_9NZpfNi466uWLQ--b1KJhhUOl

Download the six KTH action ZIP archives:
walking, jogging, running, boxing, handclapping, handwaving.

Save the archives under data/raw/kth/archives/.

The original 00sequences.txt annotation file is included.

Extract the original team-generated AnimateDiff MP4 files
into data/synthetic/animatediff_v1/videos/.
Keep their original filenames.
The synthetic quality experiment expects the same 240
generated videos used in the original experiment.
Contact the team if the exact archive is unavailable.

Use the data and models according to their original licenses.
The KTH dataset is available for non-commercial use.

## 2. Install pose environment

```bash
conda create -n synthmotion-pose python=3.11 -y
conda activate synthmotion-pose
python -m pip install -r Code/pose_extraction/requirements.txt
```

## 3. Prepare KTH data

After downloading all six archives:

```bash
for action in walking jogging running boxing handclapping handwaving
do
    mkdir -p "data/raw/kth/$action"
    unzip -jn "data/raw/kth/archives/$action.zip" '*.avi' -d "data/raw/kth/$action"
done

for action in boxing handclapping handwaving
do
    python Code/extract_frames.py --videos "data/raw/kth/$action" --seq Dataset/00sequences.txt --out Dataset/frames --mode clip
done

python Code/videomae_baseline/prepare_kth_action3.py --check-inputs
python Code/videomae_baseline/prepare_kth_action3.py
python Code/videomae_baseline/prepare_kth_action3.py --verify-only
```

The VideoMAE dataset contains walking, jogging and running,
with 384 training, 384 validation and 432 test clips.
Each clip contains 16 frames.

## 4. Pose extraction

```bash
python Code/pose_extraction/download_model.py --model full
python Code/pose_extraction/run_pose_extraction.py --stage test
python Code/pose_extraction/run_pose_extraction.py --stage all
python Code/pose_extraction/export_openpose_maps.py --model full --size 512
```

For synthetic videos:

```bash
python Code/pose_extraction/run_video_pose_extraction.py --stage all --save-overlay-videos
```

## 5. Synthetic video quality assessment

```bash
python Code/synthetic_quality/assess_pose_quality.py --stage check
python Code/synthetic_quality/assess_pose_quality.py --stage all
```

Open the generated report:
data/work/synthetic_quality/review_gallery.html

## 6. Install VideoMAE environment

```bash
conda create -n synthmotion-videomae python=3.11 -y
conda activate synthmotion-videomae
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r Code/videomae_baseline/requirements_train.txt
```

Select a PyTorch build compatible with your GPU.

Pretrained model:
https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics

## 7. Evaluate the included trained models

After preparing the complete KTH classification dataset:

```bash
python Code/videomae_baseline/evaluate_videomae.py --mode A --split test
python Code/videomae_baseline/evaluate_videomae.py --mode B --split test
python Code/videomae_baseline/compare_baselines.py
```

The A/B trained model weights are included.
A is a frozen-backbone linear probe.
B is a fully fine-tuned VideoMAE model.

## 8. Reproduce training from scratch

```bash
python Code/videomae_baseline/download_videomae.py
python Code/videomae_baseline/train_videomae.py --mode A --epochs 10 --batch-size 4 --output-root data/work/videomae_reproduced
python Code/videomae_baseline/train_videomae.py --mode B --epochs 10 --batch-size 4 --output-root data/work/videomae_reproduced
python Code/videomae_baseline/evaluate_videomae.py --mode A --split test --output-root data/work/videomae_reproduced
python Code/videomae_baseline/evaluate_videomae.py --mode B --split test --output-root data/work/videomae_reproduced
python Code/videomae_baseline/compare_baselines.py --output-root data/work/videomae_reproduced
```

The reproduced runs use a separate output directory to
protect the supplied models.

## 9. Examples and results

The examples directory contains representative real clips,
synthetic videos and available matching pose outputs.

The examples are not the complete evaluation dataset.
Full VideoMAE evaluation requires all prepared KTH clips.

Existing metrics and figures are available in results/.
Additional documentation is provided in each Code module.

## 10. Repository integration

Large trained model files should be distributed through
shared storage or Git LFS, rather than ordinary Git commits.

Reference: Schuldt, Laptev and Caputo, Recognizing Human
Actions: A Local SVM Approach, ICPR 2004.
