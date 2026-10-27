# SynthPose VideoMAE Real-Only Baselines

This add-on **does not modify** the team's existing `Code/extract_frames.py`,
`Code/videomae_baseline/prepare_kth_action3.py`, or `Dataset/`.

## Experiment definitions

- **A**: Linear probe. The `videomae` encoder and `fc_norm` stay frozen; only
  the newly initialized 3-class `classifier` is trained.
- **B**: Full fine-tuning. All parameters, including the 3-class classifier,
  are trainable. Both start from the same downloaded Kinetics-400 checkpoint,
  with random seed 42.
- Classes, in fixed order: `walking`, `jogging`, `running`.
- Train: 384 clips, Validation: 384 clips, Test: 432 clips (each 16 JPG frames).
- Strict person-disjoint train/val/test. The test split is never loaded by the
  training script. Test evaluation is a separate command.
- Preprocessing: each grayscale frame is RGB-converted, aspect-preserving
  scaled to 224x224 with black padding, then normalized using the model's
  original image processor. No random augmentation.
- A defaults to learning rate 1e-3; B defaults to 2e-5. Different learning
  rates are intentional: only a small head is optimized in A, while the entire
  pretrained encoder is adapted in B. Both use the same clip data and
  validation-based checkpoint selection.

## Project directories

```text
Code/videomae_baseline/
  prepare_kth_action3.py        # Existing teammate-compatible preparation, unchanged
  download_videomae.py          # New
  validate_training_data.py    # New
  videomae_common.py           # New
  train_videomae.py            # New
  evaluate_videomae.py         # New
  compare_baselines.py         # New
  requirements_train.txt       # New
  TRAINING_GUIDE.md            # New

data/preprocessing/kth_action3_v1/{train,val,test}/{walking,jogging,running}/...
data/models/videomae/kinetics400_base/
data/work/videomae_real_only/
  baseline_A_frozen/
    run_config.json
    history.csv
    best_validation.json
    last_checkpoint.pt
    best_model/
    evaluation_test/{metrics.json,predictions.csv,confusion_matrix.csv,confusion_matrix.png}
  baseline_B_finetuned/...
```

All terminal commands are run from the project root:

`/media/zee/Data/projects/Generative-AI-class-project`

## Install (new environment, do not change the MediaPipe environment)

```bash
conda create -n synthpose-videomae python=3.11 -y
conda activate synthpose-videomae
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r Code/videomae_baseline/requirements_train.txt
nvidia-smi
python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No CUDA GPU")'
```

If your GPU is an RTX 5090, use a CUDA 12.8-or-newer PyTorch build with
Blackwell (`sm_120`) support. Do not install a CPU-only wheel. The `cu128`
command is an example supported by PyTorch; refer to official PyTorch install
instructions if your platform requires another CUDA wheel.

## Validate and download

```bash
python Code/videomae_baseline/validate_training_data.py
python Code/videomae_baseline/download_videomae.py
```

The model download is about 346 MB plus small metadata files; the model card
license is CC BY-NC 4.0. Download once and reuse it for both experiments.

## Check the actual training paths with two small smoke tests

```bash
python Code/videomae_baseline/train_videomae.py --mode A --smoke-test --batch-size 2
python Code/videomae_baseline/train_videomae.py --mode B --smoke-test --batch-size 2
```

Each smoke test uses only 6 train clips and 6 val clips for 1 epoch, and stores
results in a separate `data/work/videomae_real_only/smoke_.../` folder. Do not
report their results as final accuracy. To repeat a smoke test, move its
existing output folder to a different name yourself before rerunning (the code
refuses to overwrite an existing run).

## Train A and B sequentially

```bash
python Code/videomae_baseline/train_videomae.py --mode A --epochs 10 --batch-size 4
python Code/videomae_baseline/train_videomae.py --mode B --epochs 10 --batch-size 4
```

Each epoch writes `history.csv`, and the locally generated `last_checkpoint.pt`
can be used to resume a **matching** run:

```bash
python Code/videomae_baseline/train_videomae.py --mode B --epochs 10 --batch-size 4 --resume
```

A full fine-tuning optimizer checkpoint is large (often over 1 GB), and the
best model is around 346 MB. Check free disk space before training. You can
reduce GPU memory usage for a **new** run by using `--batch-size 2` and
`--accumulation-steps 2`. Do not change the batch size when resuming a run.

The code chooses the best checkpoint using validation macro-F1, with validation
accuracy as a tie breaker, and early-stops after four epochs without
improvement. It never trains on or evaluates the test split during training.

## Final held-out test evaluation

When both runs and hyperparameter decisions are finalized, evaluate once:

```bash
python Code/videomae_baseline/evaluate_videomae.py --mode A --split test
python Code/videomae_baseline/evaluate_videomae.py --mode B --split test
```

Each run writes `evaluation_test/metrics.json`, `predictions.csv`,
`confusion_matrix.csv`, and `confusion_matrix.png`.

To compare the final A/B scores:

```bash
python Code/videomae_baseline/compare_baselines.py
```

This writes `data/work/videomae_real_only/AB_test_comparison.csv` and `.json`.

## Git

Commit the new source files, not the model weights or generated data. The
repository root `.gitignore` should contain:

```gitignore
/data/
/Dataset/
__pycache__/
*.py[cod]
```

If `Dataset/` already contains shared tracked files, review them before
altering Git tracking: `.gitignore` does not untrack existing files.

## Caveats

1. **Baseline A is not a zero-training run**; it trains a new linear head.
2. Fine-tuning is not guaranteed to outperform A on every small dataset.
3. A and B use real clips only, and are not the usual conventional-augmentation
   vs synthetic-augmentation comparison. Share the B model configuration and
   preprocessing details with the teammate training the synthetic-data model.
4. The class project is non-commercial; check dataset and model licenses for
   any use outside the course.
