"""Blur the bottles on the head ("front") camera view, and nothing else.

The bottles do not matter for the task and differ between sessions (a different number of them in the one-arm
and two-arm recordings). Per recording, the bottles are found once (instance segmentation on a few early frames,
when the arms are away) and their outline is kept as a static mask plus a reference background. Each frame is then
blurred inside that mask except where the frame differs from the reference, i.e. where an arm, the module or a cup
passes in front of the bottles, so those stay sharp.

The same function must be used when training data are exported and when the policy is run.
"""
from __future__ import annotations

import cv2
import numpy as np

BOTTLE_CLASS = 39              # COCO "bottle"
MIN_CENTRE_X = 0.60            # bottles stand on the mat at the right of the image; the module/cup are left of this
MAX_CENTRE_Y = 0.55
VOTE_FRACTION = 0.4            # a pixel is a bottle if it is in at least this share of the sampled frames
DILATE_PX_FRACTION = 0.006     # grow the outline by this fraction of the image width
BLUR_SIGMA_FRACTION = 0.018    # Gaussian sigma as a fraction of the image width
DIFF_THRESHOLD = 22            # grey-level change that counts as "something moved in front of the bottles"


def yolo_bottle_detector(weights, device=0, imgsz=1280, conf=0.15):
    """Callable(frame_bgr) -> list of boolean masks (H, W) for bottle instances. Needs ``ultralytics``."""
    from ultralytics import YOLO
    model = YOLO(str(weights))

    def detect(frame):
        result = model.predict(frame, imgsz=imgsz, conf=conf, classes=[BOTTLE_CLASS], verbose=False, device=device)[0]
        if result.masks is None:
            return []
        height, width = frame.shape[:2]
        return [cv2.resize(m, (width, height)) > 0.5 for m in result.masks.data.cpu().numpy()]
    return detect


def _keep(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return False
    height, width = mask.shape
    return xs.mean() / width >= MIN_CENTRE_X and ys.mean() / height <= MAX_CENTRE_Y


def build_scene(frames, detector):
    """frames: a few BGR images from when the arms are away. Returns dict(mask=bool HxW, reference=float32 HxW grey)."""
    votes = np.zeros(frames[0].shape[:2], np.float32)
    for frame in frames:
        for mask in detector(frame):
            if _keep(mask):
                votes += mask
    mask = votes >= VOTE_FRACTION*len(frames)
    width = mask.shape[1]
    k = max(1, int(DILATE_PX_FRACTION*width))
    mask = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))) > 0
    grey = np.median(np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]), axis=0).astype(np.float32)
    return dict(mask=mask, reference=grey)


def blur_bottles(image, scene, sigma_fraction=BLUR_SIGMA_FRACTION, threshold=DIFF_THRESHOLD):
    """image: HxWx3 uint8 BGR/RGB (channel order does not matter for the blur; the change test uses a channel mean)."""
    mask = scene['mask']
    if not mask.any():
        return image
    height, width = mask.shape
    grey = image.astype(np.float32).mean(axis=2)
    diff = np.abs(grey-scene['reference'])
    diff -= np.median(diff[mask])                                   # global exposure drift
    moved = cv2.GaussianBlur((diff > threshold).astype(np.float32), (0, 0), 2.0) > 0.25
    moved = cv2.dilate(moved.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    active = (mask & ~moved).astype(np.float32)
    active = cv2.GaussianBlur(active, (0, 0), max(1.0, 0.003*width))[..., None]
    blurred = cv2.GaussianBlur(image, (0, 0), max(1.0, sigma_fraction*width))
    return np.clip(image*(1-active)+blurred*active, 0, 255).astype(np.uint8)
