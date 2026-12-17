"""
The trained fall classifier: a small neural network that looks at WINDOW_SEC of one person's
movement and scores it from 0 (not a fall) to 1 (fall).

LiveFallClassifier runs it on video as it plays. The training tools (tools/dataset.py and
tools/train.py) use the same code below to prepare their examples, so the network sees the same
kind of input in both places. Changing anything above LiveFallClassifier means training again.

Terms used here:
  person   one tracked person, with track IDs joined up when the tracker lost them for a moment
  grid     the person's movement resampled to GRID_FPS, because videos have different frame rates
  window   WINDOW_SEC of grid: one input to the network
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from detector import REID_DIST, REID_LOST_SEC

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_FILE = MODELS_DIR / "fall_classifier.pt"

GRID_FPS = 15
WINDOW_SEC = 2.0
WINDOW = int(GRID_FPS * WINDOW_SEC)
STEP = 3               # a new window every 3 grid steps = 5 decisions per second
PAD_SEC = 1.0          # keep a person this long before they appear / after they vanish
GAP_SEC = 0.25         # a longer detection gap than this is marked "not visible"
SCALE_SEC = 5.0        # body size = tallest box over this long (same idea as the rules)
MIN_SEEN_SEC = 0.5     # ignore people seen for less than this
MIN_VISIBLE = 0.3      # skip windows where the person was visible for less than this share

N_CHANNELS = 17 * 2 + 17 + 4 + 1     # keypoint x,y + confidences + box cx,cy,w,h + visible

HOLD_SEC = 5.0         # after an alert, keep showing FALLEN this long past the last high score;
                       # the same person can't trigger a second alert until then


class FallNet(nn.Module):
    """1D-CNN over time: (batch, channels, WINDOW) -> one score per window."""

    def __init__(self, ch=N_CHANNELS, width=48, dropout=0.4):
        super().__init__()
        def block(a, b, stride):
            return nn.Sequential(nn.Conv1d(a, b, 5, stride, 2), nn.BatchNorm1d(b), nn.ReLU(), nn.Dropout(0.15))
        self.body = nn.Sequential(block(ch, width, 1), block(width, width, 2), block(width, width, 2))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width * 2, 1))

    def forward(self, x):
        z = self.body(x)
        return self.head(torch.cat([z.mean(2), z.amax(2)], 1)).squeeze(1)


@dataclass
class Person:
    t: np.ndarray          # grid times
    kps: np.ndarray        # (T, 17, 2)
    kconf: np.ndarray      # (T, 17)
    box: np.ndarray        # (T, 4) cx, cy, w, h
    visible: np.ndarray    # (T,) 1 where really detected
    n_seen: int            # detections behind this person


class TrackJoiner:
    """Gives a new track the ID of a nearby, recently lost one (same rule as detector.py)."""

    def __init__(self):
        self.last: dict[int, tuple[float, np.ndarray]] = {}     # person -> (last time, last box)
        self.rename: dict[int, int] = {}                        # track -> person

    def update(self, t: float, track_ids, boxes) -> list[int]:
        """Person ID for each detection in this frame."""
        tids = [int(x) for x in track_ids]
        taken = {self.rename[i] for i in tids if i in self.rename}
        out = []
        for tid, b in zip(tids, boxes):
            if tid not in self.rename:
                best, best_d = tid, REID_DIST
                for pid, (lt, lb) in self.last.items():
                    if pid in taken or t - lt > REID_LOST_SEC:
                        continue
                    size = max(lb[2] - lb[0], lb[3] - lb[1], 1.0)
                    d = math.hypot((b[0] + b[2] - lb[0] - lb[2]) / 2, (b[1] + b[3] - lb[1] - lb[3]) / 2) / size
                    if d <= best_d:
                        best, best_d = pid, d
                self.rename[tid] = best
                taken.add(best)
            out.append(self.rename[tid])
            self.last[self.rename[tid]] = (t, b)
        return out

    def forget(self, pid: int) -> None:
        self.last.pop(pid, None)
        self.rename = {k: v for k, v in self.rename.items() if v != pid}


def pack(boxes, kps, kconf) -> np.ndarray:
    """Detections -> (N, 55) rows: keypoints, confidences, box as centre + size."""
    b = np.asarray(boxes)
    box = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                    b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
    return np.concatenate([np.asarray(kps).reshape(len(b), -1), kconf, box], 1)


def resample(ts: np.ndarray, rows: np.ndarray, grid: np.ndarray) -> Person:
    """One person's detections (times, pack() rows) resampled onto the grid times."""
    # np.interp holds the first/last value outside the seen range
    g = np.stack([np.interp(grid, ts, rows[:, j]) for j in range(rows.shape[1])], 1).astype(np.float32)
    nearest = np.abs(grid[:, None] - ts[None, :]).min(1)
    return Person(grid, g[:, :34].reshape(-1, 17, 2), g[:, 34:51], g[:, 51:],
                  (nearest <= GAP_SEC / 2).astype(np.float32), len(ts))


def is_usable(p: Person, end: int) -> bool:
    return p.visible[end - WINDOW + 1:end + 1].mean() >= MIN_VISIBLE


def make_window(p: Person, end: int) -> np.ndarray:
    """
    (N_CHANNELS, WINDOW) input for the window ending at grid index `end` (inclusive). Uses only
    the past, so it works live. Positions are relative to the window's average box centre and
    divided by body size: where the person stands doesn't matter, but how they MOVE does.
    """
    s = end - WINDOW + 1
    scale = max(float(p.box[max(0, end - int(SCALE_SEC * GRID_FPS) + 1): end + 1, 3].max()), 1.0)
    box = p.box[s:end + 1]
    centre = box[:, :2].mean(0)
    k = (p.kps[s:end + 1] - centre) / scale
    return np.concatenate([k.reshape(WINDOW, 34), p.kconf[s:end + 1], (box[:, :2] - centre) / scale,
                           box[:, 2:] / scale, p.visible[s:end + 1, None]], 1).T.astype(np.float32)


# ---- Live use ------------------------------------------------------------------------------------

@dataclass
class ScoredPerson:
    """What the classifier says about one person in the current frame (used for drawing)."""
    track_id: int
    box: tuple[float, float, float, float]
    state: str             # UPRIGHT (no fall), FALLING (high score, not confirmed yet) or FALLEN
    score: float | None    # latest score, None until there is enough movement to judge
    new_alert: bool


@dataclass
class _Live:
    first_seen: float
    samples: deque = field(default_factory=deque)     # (time, pack() row)
    next_end: int = WINDOW - 1                        # grid index where the next window ends
    last_box: tuple = (0.0, 0.0, 0.0, 0.0)
    score: float | None = None
    in_a_row: int = 0                                 # windows in a row above the threshold
    fallen_until: float | None = None


class LiveFallClassifier:
    """Feed it every frame's detections, in order. One instance per video."""

    def __init__(self, model_file: Path = MODEL_FILE):
        saved = torch.load(model_file, map_location="cpu", weights_only=True)
        if (saved["window"], saved["grid_fps"], saved["channels"]) != (WINDOW, GRID_FPS, N_CHANNELS):
            raise ValueError(f"{model_file} was trained with different window settings: run tools/train.py again")
        self.threshold, self.confirm = saved["threshold"], saved["confirm"]
        self.nets = []
        for state in saved["nets"]:
            net = FallNet()
            net.load_state_dict(state)
            self.nets.append(net.eval())
        self.joiner = TrackJoiner()
        self.people: dict[int, _Live] = {}

    def update(self, t: float, boxes, track_ids, keypoints, kp_conf) -> list[ScoredPerson]:
        """
        Same arguments as FallDetector.update(). Call it on EVERY frame, with track_ids=None when
        nobody is detected, so that someone who vanishes mid-fall is still judged.
        """
        shown = set()
        if track_ids is not None and len(track_ids):
            rows = pack(boxes, keypoints, kp_conf)
            for i, pid in enumerate(self.joiner.update(t, track_ids, boxes)):
                if pid in shown:
                    continue      # two tracks joined into one person: keep the first
                shown.add(pid)
                p = self.people.setdefault(pid, _Live(first_seen=t))
                p.samples.append((t, rows[i]))
                p.last_box = tuple(float(v) for v in boxes[i])

        results = []
        for pid, p in list(self.people.items()):
            new_alert = self._judge(p, t)
            fallen = p.fallen_until is not None and t <= p.fallen_until
            if pid in shown or new_alert:
                state = "FALLEN" if fallen else "FALLING" if p.in_a_row else "UPRIGHT"
                results.append(ScoredPerson(pid, p.last_box, state, p.score, new_alert))
            if t - p.samples[-1][0] > REID_LOST_SEC + PAD_SEC:
                del self.people[pid]
                self.joiner.forget(pid)
        return results

    def _judge(self, p: _Live, t: float) -> bool:
        """Score the windows that have completed by time t. True if one of them confirms a fall."""
        start, last = p.first_seen - PAD_SEC, p.samples[-1][0]
        new_alert = False
        while (now := start + p.next_end / GRID_FPS) <= min(t, last + PAD_SEC) + 1e-6:
            if last - p.first_seen < MIN_SEEN_SEC:
                break
            first = max(0, p.next_end - int(SCALE_SEC * GRID_FPS) + 1)
            grid = start + np.arange(first, p.next_end + 1) / GRID_FPS
            while len(p.samples) > 2 and p.samples[1][0] <= grid[0]:
                p.samples.popleft()       # too old to matter for this or any later window
            person = resample(np.array([s[0] for s in p.samples]), np.stack([s[1] for s in p.samples]), grid)
            p.next_end += STEP
            end = len(grid) - 1
            if not is_usable(person, end):
                continue
            p.score = self._score(make_window(person, end))
            p.in_a_row = p.in_a_row + 1 if p.score >= self.threshold else 0
            if p.in_a_row >= self.confirm:
                new_alert |= p.fallen_until is None or now > p.fallen_until
                p.fallen_until = now + HOLD_SEC
        return new_alert

    @torch.no_grad()
    def _score(self, window: np.ndarray) -> float:
        x = torch.from_numpy(window)[None]
        return float(torch.stack([torch.sigmoid(net(x)) for net in self.nets]).mean())
