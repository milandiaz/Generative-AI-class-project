# SynthPose

We use Stable Diffusion + ControlNet to make new training clips that keep a person's pose but change the background, lighting, and clothing. Then we test whether these clips help a classifier recognize actions better than standard augmentation.

ECE 649 Generative AI, University of Miami, Fall 2026.

![Pipeline](Steps.jpeg)

## Dataset

[KTH Human Actions](https://www.csc.kth.se/cvap/actions/), 3 actions: **boxing, hand waving, hand clapping**.

- 1,191 clips, 16 frames each
- Split by person (official KTH split), so the model never sees the same person in training and testing:

| Split      | People | Clips |
| ---------- | ------ | ----- |
| Train      | 8      | 376   |
| Validation | 8      | 384   |
| Test       | 9      | 431   |

Videos and frames are stored in the shared Google Drive folder `pose_data`, not in this repo.

## How it works

1. Extract 16-frame clips from KTH videos (`Code/extract_frames.py`).
2. Extract poses from each frame (MediaPipe).
3. Generate new frames with the same pose (Stable Diffusion + ControlNet).
4. Filter out bad generations.
5. Train and compare: real only, real + standard augmentation, real + generated clips.

## Repo layout

| Folder                                    | Contents                              |
| ----------------------------------------- | ------------------------------------- |
| `Code/`                                   | Shared scripts                        |
| `Dataset/`                                | KTH sequence file (`00sequences.txt`) |
| `Milan/`, `Ashutosh/`, `Ziyi/`, `Ziyang/` | Each member's own work                |

## Team

| Member   | Role                          |
| -------- | ----------------------------- |
| Milan    | Introduction, dataset, splits |
| Ashutosh | Pose extraction, generation   |
| Ziyi     | Quality checks, training      |
| Ziyang   | Results, demo                 |
