"""
Night-time and low-quality copies of a clip, made frame by frame while extracting keypoints
(extract_keypoints.py --variants night lowq). No video files are written: only the keypoints the pose
model finds in the altered frames, saved as "<clip>#night" / "<clip>#lowq".

Why: the classifier never sees pixels, but the pose model does. In the dark or in blurry, compressed
video it loses people and puts keypoints in the wrong places. Training on what it really outputs for
such frames teaches the classifier to still recognise a fall from those worse keypoints.

Each clip gets its own random but repeatable settings (seeded by its name), so re-running gives the
same copy, and different clips get different looks.

    night   half the time an infrared camera (grey, grainy, low contrast, dark corners), half the
            time a dim lamp-lit room (dark, warm, noisy, washed-out colour). Skipped for clips that
            are already night-time: the Nighttime folder, infrared (grey) video, or very dark video.
    lowq    shrunk to 50-75% of its height (never below 320 px) and JPEG-compressed, then scaled
            back up, like a cheaper or more distant camera. Skipped for clips that are already
            small (Rooms 2-4: 240 px). Any harsher and the tracker loses people for most of the clip.

Strength: harsh enough that the pose model gets noticeably worse, mild enough that it still follows
the person most of the time. A copy where the person is lost for most of the clip teaches nothing.
"""

from __future__ import annotations

import zlib
from typing import Callable

import cv2
import numpy as np

VARIANTS = ("night", "lowq")
SEP = "#"                     # "Room 6/01.mp4#night"

ALREADY_DARK = 50             # mean brightness (0-255) below which a clip counts as night already
ALREADY_GREY = 3.0            # colour spread below which a clip is infrared / black-and-white
LOWQ_MIN_HEIGHT = 400         # only make low-quality copies of clips at least this tall
LOWQ_MIN_SHRUNK = 320         # ...and never shrink below this: lower and the tracker loses people


def _rng(clip: str, variant: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{clip}{SEP}{variant}".encode()))


def is_night_already(clip: str, frame: np.ndarray) -> bool:
    if clip.split("/", 1)[0] == "Nighttime":
        return True
    f = frame.astype(np.float32)
    spread = float(np.std(f - f.mean(2, keepdims=True)))
    return float(f.mean()) < ALREADY_DARK or spread < ALREADY_GREY


def make(variant: str, clip: str, first_frame: np.ndarray) -> Callable[[np.ndarray], np.ndarray] | None:
    """A function that alters each frame of this clip, or None if this variant makes no sense for it."""
    rng = _rng(clip, variant)
    h, w = first_frame.shape[:2]
    if variant == "night":
        return None if is_night_already(clip, first_frame) else _night(rng, h, w)
    if variant == "lowq":
        return None if h < LOWQ_MIN_HEIGHT else _lowq(rng, h, w)
    raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")


def _vignette(h: int, w: int, strength: float) -> np.ndarray:
    y, x = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
    return (1 - strength * np.clip((x * x + y * y) / 2, 0, 1)).astype(np.float32)


NOISE_FRAMES = 8      # sensor noise: a few random noise images made once per clip, picked at random
                      # per frame (and flipped), instead of new noise every frame. 10x faster on HD.


WORK_WIDTH = 960      # the pose model shrinks frames to this width anyway (imgsz 960), so the night
                      # effect is applied at that size and scaled back up: same result, much faster


def _night(rng, H, W):
    k = min(1.0, WORK_WIDTH / W)
    h, w = round(H * k), round(W * k)
    infrared = rng.random() < 0.5
    vig = _vignette(h, w, rng.uniform(0.3, 0.6))
    small = H < 400                           # already low resolution (Rooms 2-4): go easier
    blur = rng.uniform(0.4, 0.8) if small else rng.uniform(0.6, 1.2)
    if infrared:
        target = rng.uniform(55, 80)          # real infrared clips here average ~70
        contrast = rng.uniform(0.55, 0.75)
        noise = rng.uniform(3, 6) if small else rng.uniform(4, 9)
    else:
        target = rng.uniform(35, 55) if small else rng.uniform(28, 50)
        gamma = rng.uniform(1.4, 2.0)
        lut = np.clip((np.arange(256) / 255) ** gamma * 255, 0, 255).astype(np.uint8)
        sat = rng.uniform(0.3, 0.7)
        tint = np.array([rng.uniform(0.55, 0.8), rng.uniform(0.8, 0.95), 1.0], np.float32)   # BGR: warm lamp
        tint_vig = np.ascontiguousarray(vig[..., None] * tint)
        shot, read = rng.uniform(0.4, 0.9), (rng.uniform(2, 4) if small else rng.uniform(3, 6))
    bank = [rng.standard_normal((h, w), dtype=np.float32) for _ in range(NOISE_FRAMES)]
    pick = np.random.default_rng(int(rng.integers(1 << 31)))

    def noise_frame() -> np.ndarray:
        n = bank[pick.integers(NOISE_FRAMES)]
        flip = int(pick.integers(4))
        return n if flip == 3 else cv2.flip(n, flip - 1) if flip else n[::-1, ::-1]

    def f(frame: np.ndarray) -> np.ndarray:
        out = _f(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA) if (h, w) != frame.shape[:2] else frame)
        return cv2.resize(out, (frame.shape[1], frame.shape[0])) if out.shape[:2] != frame.shape[:2] else out

    def _f(frame: np.ndarray) -> np.ndarray:
        if infrared:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            g = (g - cv2.mean(g)[0]) * contrast + 127.5
            g *= vig
            g *= target / max(cv2.mean(g)[0], 1.0)
            g += noise_frame() * noise                                   # grey grain
            g = cv2.GaussianBlur(np.clip(g, 0, 255).astype(np.uint8), (0, 0), blur)
            return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        x = cv2.LUT(frame, lut).astype(np.float32)
        grey = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        x = cv2.multiply(cv2.addWeighted(x, sat, cv2.merge([grey, grey, grey]), 1 - sat, 0), tint_vig)
        gain = target / max(sum(cv2.mean(x)[:3]) / 3, 1.0)
        grey = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) * gain
        noise1 = (cv2.sqrt(grey) * shot + read) * noise_frame()                  # shot + read noise
        x = cv2.scaleAdd(x, gain - 1, x)                                         # x *= gain
        x = cv2.add(x, cv2.merge([noise1, noise1, noise1]))
        return cv2.GaussianBlur(np.clip(x, 0, 255, out=x).astype(np.uint8), (0, 0), blur)
    return f


def _lowq(rng, h, w):
    small_h = max(LOWQ_MIN_SHRUNK, int(h * rng.uniform(0.5, 0.75)))
    small = (max(1, round(w * small_h / h)), small_h)
    quality = int(rng.uniform(28, 40))
    blur = rng.uniform(0, 0.8)

    def f(frame: np.ndarray) -> np.ndarray:
        x = cv2.resize(frame, small, interpolation=cv2.INTER_AREA)
        if blur > 0.3:
            x = cv2.GaussianBlur(x, (0, 0), blur)
        x = cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)
        return cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
    return f
