# SynthPose

Uses Stable Diffusion + ControlNet to create new training images that keep a person's pose but change the background, lighting, and clothing. We test whether these images help a ResNet-50 recognize actions (waving, clapping, pointing) better than standard augmentation.

ECE 649 Generative AI, University of Miami, Fall 2026.

## Data

## Data

Videos and frames are in the shared Google Drive folder: [pose_data] (https://drive.google.com/drive/u/2/folders/1FaYZGd_9NZpfNi466uWLQ--b1KJhhUOl)
(Ask Milan for access. Requires the "Add shortcut to My Drive" step to use in Colab.)

Dataset: KTH Actions (Schuldt, Laptev & Caputo, ICPR 2004), non-commercial use only.

## How it works

1. Extract poses from real photos (MediaPipe).
2. Generate new images with the same pose (Stable Diffusion 1.5 + ControlNet).
3. Filter out bad images.
4. Train and compare: real only, real + standard augmentation, real + generated images.

## Team

Ashutosh Kumar, Ziyang Geng, Ziyi Xu, and Milan Diaz.
