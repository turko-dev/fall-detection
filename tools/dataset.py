"""
Turns the saved keypoints (extract_keypoints.py) into training data. Used by mark_falls.py and
train.py; run it directly to score the hand-written rules on every extracted clip in seconds:

    python tools/dataset.py

How a person's movement becomes a "window" (one input to the network) is in src/classifier.py,
because the live player needs exactly the same code. This file decides which windows to learn from.
"""

from __future__ import annotations

import csv
import os
from fnmatch import fnmatchcase
import re
from dataclasses import dataclass

import numpy as np

import _paths  # noqa: F401  (must come before the project imports)
from classifier import (GRID_FPS, MIN_SEEN_SEC, N_CHANNELS, PAD_SEC, STEP, WINDOW, Person, TrackJoiner,
                        is_usable, make_window, pack, resample)
from detector import FallDetector
from evaluate import label_for, load_label_file
from extract_keypoints import KEYPOINTS_DIR
from main import CLIPS_DIR

FALL_TIMES_FILE = CLIPS_DIR / "fall_times.csv"    # path,fall_time  (seconds, moment of impact)
HOLDOUT_FILE = CLIPS_DIR / "holdout.txt"          # folders/clips train.py must never learn from

# Which windows are "fall" examples, by where the window ENDS relative to the impact
POS_FROM, POS_TO = 0.2, 1.2     # ends just after impact: contains the fall itself
NEG_BEFORE = 1.0                # ends at least this long before impact: ordinary movement
# Everything else in a fall clip (mid-fall, lying afterwards) is ambiguous and not used.


@dataclass
class Clip:
    name: str
    fps: float
    n_frames: int
    frame: np.ndarray
    track_id: np.ndarray
    box: np.ndarray
    kps: np.ndarray
    kconf: np.ndarray
    label: int | None

    @property
    def base(self) -> str:
        """The original clip: "Room 6/01.mp4" for both "Room 6/01.mp4" and "Room 6/01.mp4#night"."""
        return base_name(self.name)

    @property
    def variant(self) -> str:
        """"" for the original clip, else "night" / "lowq" (see video_variants.py)."""
        return self.name.partition(VARIANT_SEP)[2]


VARIANT_SEP = "#"     # "Room 6/01.mp4#night": a night-time copy of Room 6/01.mp4 (video_variants.SEP)


def base_name(clip: str) -> str:
    return clip.split(VARIANT_SEP)[0]


def load_holdout() -> list[str]:
    """Folders ("Room 8"), clips ("Room 8/02.mp4") or patterns ("ADL/SBJ_01_*") kept back for
    test_model.py, one per line."""
    if not HOLDOUT_FILE.exists():
        return []
    lines = (ln.split("#")[0].strip().strip("/\\") for ln in HOLDOUT_FILE.read_text(encoding="utf-8").splitlines())
    lines = (ln.replace("\\", "/") for ln in lines if ln)
    return [ln[len("clips/"):] if ln.lower().startswith("clips/") else ln for ln in lines]   # "clips/Room 8" works too


def is_held_out(clip: str, holdout: list[str]) -> bool:
    clip = base_name(clip)                      # a held-out clip's night copy is held out too
    return any(clip == h or clip.startswith(h + "/") or fnmatchcase(clip, h) for h in holdout)


def load_clips(variants: bool = False) -> list[Clip]:
    """Every extracted clip. variants=True also loads the night / low-quality copies (train.py),
    which take their label from the original clip."""
    labels = load_label_file()
    clips = []
    for p in sorted(KEYPOINTS_DIR.glob("*.npz")):
        if not variants and VARIANT_SEP in p.name:
            continue
        with np.load(p) as d:
            name = str(d["clip"])
            clips.append(Clip(name, float(d["fps"]), int(d["n_frames"]), d["frame"], d["track_id"],
                              d["box"], d["kps"], d["kconf"], label_for(base_name(name), labels)[0]))
    return clips


# ---- Fall times ------------------------------------------------------------------------------

def load_fall_times() -> dict[str, float]:
    if not FALL_TIMES_FILE.exists():
        return {}
    with FALL_TIMES_FILE.open(newline="", encoding="utf-8") as f:
        return {r["path"]: float(r["fall_time"]) for r in csv.DictReader(f)}


def save_fall_times(times: dict[str, float]) -> None:
    tmp = FALL_TIMES_FILE.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "fall_time"])
        for k in sorted(times):
            w.writerow([k, f"{times[k]:.2f}"])
    os.replace(tmp, FALL_TIMES_FILE)


def replay_rules(c: Clip) -> list[float]:
    """Run detector.py on the saved keypoints. Returns the alert times (same as evaluate.py)."""
    det, alerts = FallDetector(), []
    start = np.searchsorted(c.frame, np.arange(c.n_frames + 1))
    for f in range(c.n_frames):
        a, b = start[f], start[f + 1]
        if a == b:
            people = det.update(f / c.fps, None, None, None, None)
        else:
            people = det.update(f / c.fps, c.box[a:b], c.track_id[a:b], c.kps[a:b], c.kconf[a:b])
        alerts += [f / c.fps for p in people if p.new_alert]
    return alerts


def suggest_fall_time(c: Clip, alerts: list[float]) -> float | None:
    """
    Guess the moment of impact: the end of the half second in which the person went down
    fastest (top of the box dropping + box getting shorter). Searches the 4 s before the rules'
    first alert, or the whole clip if the rules never fired (much less reliable).
    """
    people = persons(c)
    if not people:
        return None
    p = max(people, key=lambda q: q.n_seen)
    h = p.box[:, 3]
    top = p.box[:, 1] - h / 2
    k = GRID_FPS // 2
    if len(h) <= k:
        return None
    down = ((top[k:] - top[:-k]) + (h[:-k] - h[k:])) / max(h.max(), 1.0)
    t = p.t[k:]
    ok = (p.visible[k:] > 0) & (p.visible[:-k] > 0)
    if alerts:
        ok &= (t >= alerts[0] - 4.0) & (t <= alerts[0])
    if not ok.any():
        return alerts[0] if alerts else None
    return float(t[np.argmax(np.where(ok, down, -np.inf))])


# ---- People and windows ------------------------------------------------------------------------

def _join_tracks(c: Clip) -> np.ndarray:
    """Person ID of every detection in the clip."""
    joiner, out = TrackJoiner(), c.track_id.copy()
    start = np.searchsorted(c.frame, np.arange(c.n_frames + 1))
    for f in range(c.n_frames):
        a, b = start[f], start[f + 1]
        if a < b:
            out[a:b] = joiner.update(f / c.fps, c.track_id[a:b], c.box[a:b])
    return out


def persons(c: Clip) -> list[Person]:
    ids = _join_tracks(c)
    result = []
    for pid in np.unique(ids):
        rows = np.flatnonzero(ids == pid)
        # two tracks joined into one person can share a frame: keep the first
        _, first = np.unique(c.frame[rows], return_index=True)
        rows = rows[first]
        if len(rows) < max(2, MIN_SEEN_SEC * c.fps):
            continue
        ts = c.frame[rows] / c.fps
        end = min(ts[-1] + PAD_SEC, (c.n_frames - 1) / c.fps)
        grid = np.arange(ts[0] - PAD_SEC, end + 1e-6, 1 / GRID_FPS)
        result.append(resample(ts, pack(c.box[rows], c.kps[rows], c.kconf[rows]), grid))
    return result


def windows(p: Person, step: int = STEP) -> tuple[np.ndarray, np.ndarray]:
    """All usable windows of a person: (end times, inputs)."""
    ends = [e for e in range(WINDOW - 1, len(p.t), step) if is_usable(p, e)]
    if not ends:
        return np.zeros(0), np.zeros((0, N_CHANNELS, WINDOW), np.float32)
    return p.t[ends], np.stack([make_window(p, e) for e in ends])


def group_of(clip: str) -> str:
    """Who/where a clip belongs to: CAUCAFall person (S1..S10), a subject from the SBJ_nn_LOCn_...
    dataset (SBJ_01..), else the folder (Le2i room)."""
    folder, _, name = base_name(clip).rpartition("/")     # copies share their original's group
    if m := re.match(r"(SBJ_\d+)_LOC\d+_", name):
        return m.group(1)
    m = re.search(r"S(\d+)\.avi$", name)
    return f"S{m.group(1)}" if m and folder in ("Room 1", "Nighttime") else folder


def score(pairs: list[tuple[int, int]]) -> str:
    """pairs of (label, predicted) -> one-line summary."""
    tp = sum(a == 1 and b == 1 for a, b in pairs)
    fn = sum(a == 1 and b == 0 for a, b in pairs)
    fp = sum(a == 0 and b == 1 for a, b in pairs)
    tn = sum(a == 0 and b == 0 for a, b in pairs)
    return (f"TP={tp:3d} FN={fn:3d} FP={fp:3d} TN={tn:3d}   recall {tp / max(tp + fn, 1):6.1%}"
            f"   precision {tp / max(tp + fp, 1):6.1%}")


if __name__ == "__main__":
    clips = [c for c in load_clips() if c.label is not None]
    res = [(c, int(bool(replay_rules(c)))) for c in clips]
    print(f"Hand-written rules on {len(clips)} extracted clips")
    print("  all        ", score([(c.label, r) for c, r in res]))
    for g in sorted({c.name.rpartition("/")[0] for c in clips}):
        print(f"  {g:<11}", score([(c.label, r) for c, r in res if c.name.startswith(g + "/")]))
    print("Missed:      ", ", ".join(c.name for c, r in res if c.label == 1 and not r) or "none")
    print("False alarms:", ", ".join(c.name for c, r in res if c.label == 0 and r) or "none")
