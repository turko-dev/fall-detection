"""
Rule-based fall detection on top of pose keypoints.

The pose model (YOLO-pose) gives us, for every person in every frame:
  - a bounding box (x1, y1, x2, y2)
  - 17 COCO keypoints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles)
  - a track ID, so "person 3" in this frame is the same "person 3" as last frame

From those we compute three simple signals per person:

  1. TORSO ANGLE  - angle between the shoulders->hips line and vertical.
                    ~0 deg = standing/sitting upright, ~90 deg = lying flat.
  2. ASPECT RATIO - box width / height. A standing person is tall and thin (< 1),
                    a lying person is wide and short (> 1). Used as a fallback when
                    the shoulder/hip keypoints are not confidently visible.
  3. DESCENT SPEED - how fast the hips move DOWN the image, measured in
                    "body heights per second" so it doesn't matter whether the person
                    is close to or far from the camera.

  4. TILT RATE    - how fast the torso tilt grows. Upright -> horizontal in under a second
                    is a fall; lying down on purpose takes several seconds. This catches falls
                    where the hips don't travel far down the image (e.g. low camera angles).

A fall = a SUDDEN CHANGE (fast descent OR fast tilt) followed shortly by the person
being HORIZONTAL for a bit.
  - Sitting down quickly -> fast descent, but torso stays upright      -> no alarm
  - Lying down slowly on a bed -> horizontal, but no sudden change     -> no alarm

Each person moves through a small state machine:

    UPRIGHT --(sudden change)--> FALLING --(lying for CONFIRM_LYING_SEC)--> FALLEN (alert!)
       ^                           |                                         |
       +----(timeout, no lying)----+                                         |
       +-----------------------(upright again for RECOVER_SEC)---------------+
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

# COCO keypoint indices we care about
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12

# ---- Tunable thresholds (this is where you'd experiment) ----------------------
KP_CONF = 0.4              # ignore keypoints the model is less sure about than this
LYING_ANGLE_DEG = 55.0     # torso tilted more than this from vertical => "lying"
LYING_ASPECT = 1.2         # fallback: box wider than tall by this much => "lying"
DESCENT_WINDOW_SEC = 0.5   # look this far back when measuring descent speed
DESCENT_SPEED = 1.0        # body-heights/sec downward that counts as a "fast drop"
TILT_WINDOW_SEC = 1.0      # look this far back when measuring tilt change
TILT_CHANGE_DEG = 45.0     # tilt grew by at least this much within the window => "fast tilt"
REID_LOST_SEC = 3.0        # a new track can take over a track lost up to this long ago...
REID_DIST = 1.0            # ...if it appears within this many (old) box sizes of where it vanished
FALL_TIMEOUT_SEC = 2.0     # after a fast drop, must be lying within this long
CONFIRM_LYING_SEC = 0.5    # must stay lying this long to confirm the fall
RECOVER_SEC = 1.5          # upright this long after a fall => back to UPRIGHT
HEIGHT_MEMORY_SEC = 2.0    # remember the person's (standing) height over this window
FORGET_TRACK_SEC = 3.0     # drop a person we haven't seen for this long


@dataclass
class PersonResult:
    """What the detector says about one person in the current frame (used for drawing)."""
    track_id: int
    box: tuple[float, float, float, float]
    state: str
    torso_angle: float | None
    descent_speed: float
    new_alert: bool


@dataclass
class _Track:
    # (time, hip_y, box_height, tilt_or_None) samples for recent frames
    history: deque = field(default_factory=deque)
    last_box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    state: str = "UPRIGHT"
    descent_time: float | None = None
    lying_since: float | None = None
    upright_since: float | None = None
    last_seen: float = 0.0


def _midpoint(kps, kconf, a, b):
    """Midpoint of two keypoints, or None if either isn't confidently detected."""
    if kconf is not None and (kconf[a] < KP_CONF or kconf[b] < KP_CONF):
        return None
    return ((kps[a][0] + kps[b][0]) / 2.0, (kps[a][1] + kps[b][1]) / 2.0)


def torso_angle_deg(kps, kconf) -> float | None:
    """Angle of the hip->shoulder vector from vertical. 0 = upright, 90 = horizontal."""
    shoulders = _midpoint(kps, kconf, L_SHOULDER, R_SHOULDER)
    hips = _midpoint(kps, kconf, L_HIP, R_HIP)
    if shoulders is None or hips is None:
        return None
    dx = shoulders[0] - hips[0]
    dy = hips[1] - shoulders[1]  # image y grows downward, so flip it
    if dx == 0 and dy == 0:
        return None
    # atan2(|dx|, dy): 0 when shoulders are straight above hips.
    # If dy < 0 (upside down) the angle exceeds 90, which still counts as "not upright".
    return math.degrees(math.atan2(abs(dx), dy))


class FallDetector:
    """Keeps per-person history and runs the state machine. One instance per video."""

    def __init__(self):
        self.tracks: dict[int, _Track] = {}

    def update(self, t: float, boxes, track_ids, keypoints, kp_conf) -> list[PersonResult]:
        """
        t          : current VIDEO time in seconds (not wall-clock, so skipped frames are fine)
        boxes      : (N, 4) xyxy
        track_ids  : (N,) ints
        keypoints  : (N, 17, 2) xy pixel coords
        kp_conf    : (N, 17) confidences, or None
        """
        results = []
        current_ids = {int(x) for x in track_ids}
        for i, tid in enumerate(track_ids):
            tid = int(tid)
            x1, y1, x2, y2 = (float(v) for v in boxes[i])
            w, h = x2 - x1, y2 - y1
            if tid not in self.tracks:
                self._try_reidentify(tid, t, (x1, y1, x2, y2), current_ids)
            tr = self.tracks.setdefault(tid, _Track())
            tr.last_seen = t
            tr.last_box = (x1, y1, x2, y2)
            kps = keypoints[i]
            kc = kp_conf[i] if kp_conf is not None else None

            # --- Signal 1 & 2: posture ------------------------------------------------
            angle = torso_angle_deg(kps, kc)
            if angle is not None:
                lying = angle > LYING_ANGLE_DEG
            else:
                lying = (w / max(h, 1.0)) > LYING_ASPECT

            # --- Signal 3: descent speed ---------------------------------------------
            hips = _midpoint(kps, kc, L_HIP, R_HIP)
            hip_y = hips[1] if hips is not None else (y1 + y2) / 2.0
            tr.history.append((t, hip_y, h, angle))
            while tr.history and t - tr.history[0][0] > HEIGHT_MEMORY_SEC:
                tr.history.popleft()

            # Reference height = tallest box recently seen, i.e. roughly the standing
            # height. Mid-fall, the box gets shorter, so the current height would be misleading.
            ref_h = max(s[2] for s in tr.history)
            speed = 0.0
            past = [s for s in tr.history if t - s[0] <= DESCENT_WINDOW_SEC]
            if past:
                t0, y0, _, _ = past[0]
                dt = t - t0
                if dt >= 0.15:
                    speed = (hip_y - y0) / max(ref_h, 1.0) / dt  # positive = moving down

            # --- Signal 4: tilt rate -------------------------------------------------
            fast_tilt = False
            if angle is not None and angle > LYING_ANGLE_DEG:
                recent_tilts = [s[3] for s in tr.history
                                if s[3] is not None and t - s[0] <= TILT_WINDOW_SEC]
                fast_tilt = angle - min(recent_tilts) >= TILT_CHANGE_DEG

            if speed > DESCENT_SPEED or fast_tilt:
                tr.descent_time = t

            # --- Posture timers ------------------------------------------------------
            if lying:
                tr.lying_since = tr.lying_since if tr.lying_since is not None else t
                tr.upright_since = None
            else:
                tr.upright_since = tr.upright_since if tr.upright_since is not None else t
                tr.lying_since = None

            # --- State machine -------------------------------------------------------
            new_alert = False
            recent_drop = tr.descent_time is not None and t - tr.descent_time <= FALL_TIMEOUT_SEC

            if tr.state == "UPRIGHT":
                if recent_drop:
                    tr.state = "FALLING"
            if tr.state == "FALLING":
                if tr.lying_since is not None and t - tr.lying_since >= CONFIRM_LYING_SEC:
                    tr.state = "FALLEN"
                    new_alert = True
                elif not recent_drop:
                    tr.state = "UPRIGHT"  # dropped fast but never ended up lying (e.g. sat down)
            elif tr.state == "FALLEN":
                if tr.upright_since is not None and t - tr.upright_since >= RECOVER_SEC:
                    tr.state = "UPRIGHT"
                    tr.descent_time = None

            results.append(PersonResult(tid, (x1, y1, x2, y2), tr.state, angle, speed, new_alert))

        # Forget people who left the scene
        for tid in [k for k, v in self.tracks.items() if t - v.last_seen > FORGET_TRACK_SEC]:
            del self.tracks[tid]

        return results

    def _try_reidentify(self, new_id, t, box, current_ids):
        """
        Trackers often lose a person for a moment when they hit the ground (odd pose, motion
        blur) and then give them a NEW id, wiping their history. If a new id shows up close to
        where a track recently vanished, assume it's the same person and hand over the history.
        """
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        best, best_d = None, float("inf")
        for old_id, tr in self.tracks.items():
            if old_id in current_ids or t - tr.last_seen > REID_LOST_SEC:
                continue
            ox1, oy1, ox2, oy2 = tr.last_box
            size = max(ox2 - ox1, oy2 - oy1, 1.0)
            d = math.hypot(cx - (ox1 + ox2) / 2, cy - (oy1 + oy2) / 2) / size
            if d <= REID_DIST and d < best_d:
                best, best_d = old_id, d
        if best is not None:
            self.tracks[new_id] = self.tracks.pop(best)
