# Milan — Dataset Preparation (KTH Human Actions)

This folder holds my part of **SynthMotion**: preparing the real-video dataset that the rest of the pipeline (pose extraction, video generation, training) builds on. It cuts the KTH videos into one-repetition clips, samples frames from each clip, and splits everything by person.

## Contents

| File                         | What it is                                                                                       |
| ---------------------------- | ------------------------------------------------------------------------------------------------ |
| `extract_frames.py`          | Cuts each KTH video into its repetitions and saves frames, organized by split and action         |
| `00sequences.txt`            | Official KTH annotation file: start/end frame of each repetition, plus the official person split |
| `Results.txt`                | Link to the extracted clips on Google Drive                                                      |
| `editable_slides_milan.pptx` | My presentation slides (introduction and dataset)                                                |

## Dataset

[KTH Human Actions](http://www.nada.kth.se/cvap/actions) (Schuldt, Laptev & Caputo, ICPR 2004): 6 actions, 25 people, 4 recording conditions (outdoors, zoom changes, different clothes, lighting changes), 600 videos. Grayscale, 160×120 px, 25 fps, fixed camera.

We use three actions: **walking, jogging and running**. They share the same whole-body movement and differ mainly in speed, which is why the model needs video rather than single frames.

## What the script does

1. **Cut repetitions.** Each video shows the action about 4 times. `00sequences.txt` gives the frame range of each repetition, so 300 videos become 1,200 clips.
2. **Sample frames.** In `clip` mode, 16 evenly spaced frames per repetition, so each clip covers one full movement. In `image` mode, only the middle frame.
3. **Split by person.** Uses the official KTH split, so each person appears in only one set and the test set contains people the model never saw.

| Set        | People                         | Clips |
| ---------- | ------------------------------ | ----- |
| Train      | 11, 12, 13, 14, 15, 16, 17, 18 | 384   |
| Validation | 1, 4, 19, 20, 21, 23, 24, 25   | 384   |
| Test       | 2, 3, 5, 6, 7, 8, 9, 10, 22    | 432   |

## Usage

Requires Python 3 and OpenCV (`pip install opencv-python`). Download the KTH `.avi` files for the three actions into one folder, together with `00sequences.txt`.

```bash
python extract_frames.py \
    --videos /content/kth \
    --seq /content/kth/00sequences.txt \
    --out /content/drive/MyDrive/SynthPose-Data/frames \
    --mode clip
```

| Argument   | Description                                                                                            |
| ---------- | ------------------------------------------------------------------------------------------------------ |
| `--videos` | Folder containing the `*_uncomp.avi` files                                                             |
| `--seq`    | Path to `00sequences.txt`                                                                              |
| `--out`    | Output folder                                                                                          |
| `--mode`   | `clip` (16 frames per repetition, default for this project) or `image` (1 middle frame per repetition) |

The action classes are set by `CLASSES` at the top of the script.

## Output layout

**Clip mode** (one folder per repetition, frames `00.jpg` to `15.jpg`):

```
frames/
├── train/
│   ├── walking/
│   │   ├── person11_walking_d1_r0/
│   │   │   ├── 00.jpg
│   │   │   ├── ...
│   │   │   └── 15.jpg
│   │   └── ...
│   ├── jogging/
│   └── running/
├── val/
└── test/
```

**Image mode** (one image per repetition): `frames/<split>/<action>/<video>_r<n>.jpg`

The extracted results are on Google Drive (link in `Results.txt`).

## Notes

- Frame numbers in `00sequences.txt` start at 1; the script converts them to 0-based indices and clamps any range that runs past the end of the video.
- Each video is read into memory once instead of seeking frame by frame, which is much faster on KTH's DivX files.
- Videos listed in `00sequences.txt` but not found in `--videos` are skipped and reported at the end.
- In running especially, the person crosses the frame quickly, so some clips start or end with the person partly or fully out of view.
