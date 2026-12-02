# SynthMotion: Generative Video Augmentation for Action Recognition

**ECE 649 Generative AI · University of Miami · Fall 2026**
Milan Diaz · Ashutosh Kumar · Ziyi · Ziyang

Action-recognition models trained on small video datasets often learn the **background, lighting or camera setup** instead of the **motion**. SynthMotion tests whether generative AI can fix this by creating new training videos that keep a person's movement but change everything else.

![Pipeline: real clip → MediaPipe keypoints → OpenPose skeleton → AnimateDiff + ControlNet → saved for training](Ashutosh-Kumar/results/figures/fig1_pipeline.png)

Because the pose is copied from a real clip, the action label carries over to the generated video with no new labeling.

<p align="center">
  <img src="Ashutosh-Kumar/examples/running_original_pose_generated.gif" alt="Running: original clip, extracted pose and generated video" width="720">
</p>

---

## Results at a glance

VideoMAE classifier, 3 classes (walking, jogging, running), tested on people never seen during training.

| Model | Training data                             | Test clips | Accuracy      | Macro-F1       |
| ----- | ----------------------------------------- | ---------- | ------------- | -------------- |
| **A** | Real only, frozen backbone (linear probe) | 432        | 78.01%        | 78.09%         |
| **B** | Real only, full fine-tuning               | 432        | 80.79%        | 80.79%         |
| **C** | Real + generated videos (mean of 3 seeds) | 230        | 88.84 ± 9.23% | 85.80 ± 13.19% |

**Takeaways**

- Full fine-tuning (B) beats the frozen baseline (A) by 2.78 points of accuracy.
- The synthetic-augmented model (C) scores higher on average, but **it was evaluated on a different, smaller test set** and varied a lot across seeds (78.26% to 95.22%). The comparison is descriptive, not a controlled test of augmentation.
- **Jogging versus running** is the hardest distinction for every model.

Full analysis: [`Ziyang/Result_Comparison.pdf`](Ziyang/Result_Comparison.pdf).

---

## Project plan

![SynthMotion project plan: collect videos, split by person, extract pose, generate synthetic videos, quality check, train and evaluate VideoMAE models](Steps.jpeg)

_The plan we started from. In the final project we used walking, jogging and running from KTH instead of waving, clapping and pointing._

---

## Pipeline

| Step                  | What happens                                                                                               | Owner          | Where                                                  |
| --------------------- | ---------------------------------------------------------------------------------------------------------- | -------------- | ------------------------------------------------------ |
| 1. Prepare data       | Cut KTH videos into one-repetition clips, sample 16 frames each, split by person                           | Milan          | [`Milan/`](Milan/)                                     |
| 2. Extract pose       | MediaPipe finds 33 body keypoints per frame; converted to OpenPose skeletons                               | Ashutosh, Ziyi | [`Ashutosh-Kumar/`](Ashutosh-Kumar/), [`Ziyi/`](Ziyi/) |
| 3. Generate videos    | Stable Diffusion 1.5 + ControlNet OpenPose + AnimateLCM draw a new person and scene following the skeleton | Ashutosh       | [`Ashutosh-Kumar/`](Ashutosh-Kumar/)                   |
| 4. Quality check      | Re-run pose estimation on generated videos and rank them for manual review                                 | Ziyi, Ashutosh | [`Ziyi/synthetic_quality/`](Ziyi/synthetic_quality/)   |
| 5. Train and evaluate | VideoMAE baselines A and B; model C with generated data                                                    | Ziyi, Ashutosh | [`Ziyi/videomae_baseline/`](Ziyi/videomae_baseline/)   |
| 6. Analyze results    | Compare models, error analysis, conclusions                                                                | Ziyang         | [`Ziyang/`](Ziyang/)                                   |

---

## Dataset

[KTH Human Actions](https://www.csc.kth.se/cvap/actions/) (Schüldt, Laptev & Caputo, ICPR 2004): 6 actions, 25 people, 4 recording conditions, 600 grayscale videos at 160×120 px and 25 fps.

We use **walking, jogging and running**. They share the same whole-body movement and differ mainly in speed, so the model has to read motion across frames rather than a single image.

- 300 videos → **1,200 clips** (one per repetition, from `Dataset/00sequences.txt`), 16 frames each
- Split by person using the official KTH split, so no person appears in more than one set

| Split      | People | Clips |
| ---------- | ------ | ----- |
| Train      | 8      | 384   |
| Validation | 8      | 384   |
| Test       | 9      | 432   |

Videos, frames and generated clips are **not stored in this repo**. Download KTH from the link above, or use the team's [shared Google Drive folder](https://drive.google.com/drive/u/2/folders/1FaYZGd_9NZpfNi466uWLQ--b1KJhhUOl).

---

## Repository layout

```
.
├── Milan/            Step 1: clip extraction and person split (extract_frames.py)
├── Ashutosh-Kumar/   Steps 2–4: pose extraction, video generation, motion check, model C
│   ├── code/             pipeline scripts and config.yaml
│   ├── examples/         original → pose → generated GIFs and MP4s
│   └── results/figures/  report and slide figures
├── Ziyi/             Steps 2, 4, 5: MediaPipe pose, quality review, VideoMAE baselines A/B
│   ├── pose_extraction/
│   ├── synthetic_quality/
│   ├── videomae_baseline/
│   └── results/          metrics, confusion matrices, quality-review reports
├── Ziyang/           Step 6: results comparison (PDF) and slides
├── Code/             Shared copies of the scripts the pipeline imports
└── Dataset/          KTH annotation file (00sequences.txt)
```

Each member folder has its own README with setup and run instructions.

---

## Getting started

Each stage has its own environment and instructions. A typical order:

1. **Clips:** follow [`Milan/README.md`](Milan/README.md) to cut KTH videos into 16-frame clips.
2. **Pose and generation:** follow [`Ashutosh-Kumar/README.md`](Ashutosh-Kumar/README.md). _Option A_ re-checks the saved motion results on a CPU in a few minutes. _Option B_ runs the full pipeline and needs an NVIDIA GPU with 8 GB or more (about 2 hours).
3. **Quality review and baselines:** follow [`Ziyi/README.md`](Ziyi/README.md) to run pose quality checks and to train or evaluate VideoMAE models A and B.

All stages use Python 3.11.

---

## Models used

| Model                                                                                              | Role                                              |
| -------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | Body keypoints in each frame                      |
| [Stable Diffusion 1.5 (epiCRealism)](https://huggingface.co/emilianJR/epiCRealism)                 | Image generation                                  |
| [ControlNet OpenPose](https://huggingface.co/lllyasviel/control_v11p_sd15_openpose)                | Makes the generated body follow the skeleton      |
| [AnimateLCM](https://huggingface.co/wangfuyun/AnimateLCM)                                          | Smooth motion across frames in few sampling steps |
| [VideoMAE](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics)                        | Action classifier                                 |

All generation models are pretrained. Only the VideoMAE classifiers are trained.

---

## Limitations and future work

- Model C was tested on a different, smaller set than A and B, so its higher score can't be attributed to synthetic data alone.
- Results for model C vary widely by seed. One seed misclassified most jogging clips as running.
- The quality check flags pose problems only. It does not judge background flicker, identity consistency or visual realism.

**Next steps:** evaluate all models on the same held-out real clips, match training settings across models, add a conventional-augmentation control, and improve the motion quality of generated videos.

---

## Team

| Member         | Contribution                                                      |
| -------------- | ----------------------------------------------------------------- |
| Milan Diaz     | Introduction, dataset preparation, clip extraction, person split  |
| Ashutosh Kumar | Pose extraction, video generation, motion check, model C training |
| Ziyi           | Pose extraction, quality review, VideoMAE baselines A and B       |
| Ziyang         | Results analysis, demo, conclusion                                |

## Reference

C. Schüldt, I. Laptev and B. Caputo, "Recognizing human actions: A local SVM approach," _ICPR_, 2004.

The KTH dataset is available for non-commercial use.
