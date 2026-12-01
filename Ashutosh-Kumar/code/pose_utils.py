# Owner: Ashutosh — MediaPipe wrapper, 33-to-18 OpenPose mapping, skeleton drawing, pose features, DTW.
"""Pose helpers: MediaPipe extraction, OpenPose-style drawing for ControlNet, and DTW."""
import urllib.request

import cv2
import numpy as np

from common import OUT

# MediaPipe (33 landmarks) -> OpenPose COCO-18 order used by the ControlNet openpose model.
MP_TO_OP = {0: [0], 1: [11, 12], 2: [12], 3: [14], 4: [16], 5: [11], 6: [13], 7: [15],
            8: [24], 9: [26], 10: [28], 11: [23], 12: [25], 13: [27], 14: [5], 15: [2], 16: [8], 17: [7]}
OP_LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11),
            (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
OP_COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0),
             (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
             (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]
# Body joints used for DTW: shoulders, elbows, wrists, hips, knees, ankles.
DTW_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def model_path(url):
    path = OUT / "models" / url.rsplit("/", 1)[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading MediaPipe pose model ...")
        urllib.request.urlretrieve(url, path)
    return path


class PoseExtractor:
    """Runs MediaPipe PoseLandmarker on a clip; returns (T, 33, 4) [x, y, z, visibility] (NaN = no person)."""

    def __init__(self, url, upscale=4, masks=False):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp, self.vision, self.upscale, self.masks = mp, vision, upscale, masks
        self.options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path(url))),
            running_mode=vision.RunningMode.VIDEO, num_poses=1,
            output_segmentation_masks=masks,
            min_pose_detection_confidence=0.3, min_tracking_confidence=0.3)

    def __call__(self, frames):
        """Track forwards, then backwards in time, and keep a detection from either pass.
        The backward pass recovers frames before the tracker first locked on.
        frames: (T, H, W) greyscale or (T, H, W, 3) RGB uint8."""
        fwd = self._track(frames)
        bwd = [x[::-1] for x in self._track(frames[::-1])]
        miss = np.isnan(fwd[0][:, 0, 0])
        fwd[0][miss] = bwd[0][miss]
        fwd[1][miss] = bwd[1][miss]
        return (fwd[0], fwd[1]) if self.masks else fwd[0]

    def _track(self, frames):
        T, H, W = frames.shape[:3]
        lms = np.full((T, 33, 4), np.nan, np.float32)
        masks = np.zeros((T, H, W), np.uint8)
        with self.vision.PoseLandmarker.create_from_options(self.options) as landmarker:
            for t, f in enumerate(frames):
                rgb = cv2.cvtColor(f, cv2.COLOR_GRAY2RGB) if f.ndim == 2 else f
                if self.upscale != 1:
                    rgb = cv2.resize(rgb, (W * self.upscale, H * self.upscale), interpolation=cv2.INTER_CUBIC)
                image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                res = landmarker.detect_for_video(image, int(t * 80))   # 12.5 fps -> 80 ms per frame
                if res.pose_landmarks:
                    lms[t] = [[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks[0]]
                    if self.masks and res.segmentation_masks:
                        m = res.segmentation_masks[0].numpy_view()
                        masks[t] = (cv2.resize(m, (W, H)) > 0.5).astype(np.uint8)
        return [lms, masks]


def detection_rate(lms):
    return float((~np.isnan(lms[:, 0, 0])).mean())


def fill_gaps(lms, max_gap=3):
    """Linearly interpolate short runs of missed detections between two detected frames.
    Frames before the first / after the last detection stay empty (person not yet in view)."""
    lms = lms.copy()
    hit = np.where(~np.isnan(lms[:, 0, 0]))[0]
    for a, b in zip(hit[:-1], hit[1:]):
        if 1 < b - a <= max_gap + 1:
            for t in range(a + 1, b):
                w = (t - a) / (b - a)
                lms[t] = (1 - w) * lms[a] + w * lms[b]
    return lms


def to_openpose18(lm33):
    """(33, 4) MediaPipe landmarks -> (18, 3) [x, y, valid] in normalised image coordinates."""
    out = np.zeros((18, 3), np.float32)
    if np.isnan(lm33[0, 0]):
        return out
    for op, mps in MP_TO_OP.items():
        pts = lm33[mps]
        if (pts[:, 3] > 0.3).all():
            out[op, :2] = pts[:, :2].mean(0)
            out[op, 2] = 1
    return out


def draw_openpose(kps18, width, height, stick=4):
    """Draw an OpenPose skeleton on a black canvas (RGB uint8), the format ControlNet-openpose expects."""
    canvas = np.zeros((height, width, 3), np.uint8)
    pts = kps18[:, :2] * [width, height]
    for i, (a, b) in enumerate(OP_LIMBS):
        if kps18[a, 2] and kps18[b, 2]:
            (x1, y1), (x2, y2) = pts[a], pts[b]
            length = np.hypot(x1 - x2, y1 - y2)
            angle = np.degrees(np.arctan2(y1 - y2, x1 - x2))
            poly = cv2.ellipse2Poly((int((x1 + x2) / 2), int((y1 + y2) / 2)),
                                    (int(length / 2), stick), int(angle), 0, 360, 1)
            layer = canvas.copy()
            cv2.fillConvexPoly(layer, poly, OP_COLORS[i])
            canvas = cv2.addWeighted(canvas, 0.4, layer, 0.6, 0)
    for j in range(18):
        if kps18[j, 2]:
            cv2.circle(canvas, (int(pts[j, 0]), int(pts[j, 1])), 4, OP_COLORS[j], -1)
    return canvas


def pose_features(lms):
    """(T, 33, 4) -> (T, 26) features: body joints relative to the hip centre / torso length, plus hip position."""
    xy = lms[:, DTW_JOINTS, :2]
    hip = lms[:, [23, 24], :2].mean(1)
    shoulder = lms[:, [11, 12], :2].mean(1)
    torso = np.linalg.norm(shoulder - hip, axis=1, keepdims=True) + 1e-6
    rel = (xy - hip[:, None]) / torso[:, None]
    feats = np.concatenate([rel.reshape(len(lms), -1), hip], axis=1)
    # Fill frames without a detection by linear interpolation over time.
    valid = ~np.isnan(feats[:, 0])
    if valid.sum() == 0:
        return None
    t = np.arange(len(feats))
    for d in range(feats.shape[1]):
        feats[:, d] = np.interp(t, t[valid], feats[valid, d])
    return feats


def swap_left_right(feats):
    """Swap left/right joints in pose_features output (MediaPipe often confuses them on small people)."""
    order = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]          # pairs in DTW_JOINTS order
    rel = feats[:, :24].reshape(len(feats), 12, 2)[:, order].reshape(len(feats), 24)
    return np.concatenate([rel, feats[:, 24:]], axis=1)


def pose_distance(a, b):
    """DTW distance that ignores a left/right labelling swap."""
    return min(dtw_distance(a, b), dtw_distance(a, swap_left_right(b)))


def dtw_distance(a, b):
    """Dynamic Time Warping distance between two feature sequences, normalised by path length."""
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None] - b[None], axis=2)
    acc = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1))
    acc[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = [(acc[i - 1, j - 1], steps[i - 1, j - 1]), (acc[i - 1, j], steps[i - 1, j]),
                       (acc[i, j - 1], steps[i, j - 1])]
            best, k = min(choices, key=lambda c: c[0])
            acc[i, j] = cost[i - 1, j - 1] + best
            steps[i, j] = k + 1
    return float(acc[n, m] / steps[n, m])
