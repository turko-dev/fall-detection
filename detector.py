"""
Rule-based fall detection on top of pose keypoints.

The pose model (YOLO-pose) gives us, for every person in every frame:
  - a bounding box (x1, y1, x2, y2)
  - 17 COCO keypoints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles)
  - a track ID, so "person 3" in this frame is the same "person 3" as last frame

From those we compute three simple signals per person:

  1. TORSO ANGLE  - angle between the shoulders->hips line and vertical.
                    ~0 deg = standing/sitting upright, ~90 deg = lying flat.
                    If shoulders or hips aren't visible, another body axis stands in:
                    head instead of shoulders, ankles/knees instead of hips (body_axis()).
  2. ASPECT RATIO - box width / height. A standing person is tall and thin (< 1),
                    a lying person is wide and short (> 1). Used as a fallback when
                    the shoulder/hip keypoints are not confidently visible.
  3. DESCENT SPEED - how fast the hips move DOWN the image, measured in
                    "body heights per second" so it doesn't matter whether the person
                    is close to or far from the camera.

  4. TILT RATE    - how fast the torso tilt grows. Upright -> horizontal in under a second
                    is a fall; lying down on purpose takes several seconds. This catches falls
                    where the hips don't travel far down the image (e.g. low camera angles).

  5. HEIGHT COLLAPSE - the box gets 45%+ shorter within a second. Unlike 3 and 4 this works
                    from a high camera, where a fall can move the hips UP the image
                    (falling away from the camera) and a lying body looks diagonal.

A fall = a SUDDEN CHANGE (fast descent, fast tilt OR height collapse) followed shortly by the
person LYING for a bit. Lying = tilted past 55 deg, or a wide box, or (for high cameras) a box
under 55% of their standing height while tilted past 35 deg.
If a person vanishes mid-fall while low (hidden by furniture, too dark), that counts as a fall,
and so does a sudden change followed by STILL_SEC of not moving (keypoints of a person lying
behind furniture are often wrong, but their box stops moving).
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
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12
L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 13, 14, 15, 16

# Body axis used for tilt: the best visible "top" point and "bottom" point, in this order of
# preference. Shoulders->hips is the torso; the others stand in when parts are not visible
# (e.g. head hidden -> shoulders->ankles; feet hidden -> head->hips).
AXIS_TOP = {"shoulders": (L_SHOULDER, R_SHOULDER), "head": (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)}
AXIS_BOTTOM = {"hips": (L_HIP, R_HIP), "ankles": (L_ANKLE, R_ANKLE), "knees": (L_KNEE, R_KNEE)}
USE_LEG_AXIS = True        # if neither head nor shoulders are visible, use hips->ankles
                           # (riskier: legs stretched out while sitting on the floor look "lying")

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
FALL_TIMEOUT_SEC = 3.0     # after a sudden change, must be lying (or still) within this long
CONFIRM_LYING_SEC = 0.5    # must stay lying this long to confirm the fall
RECOVER_SEC = 1.5          # upright this long after a fall => back to UPRIGHT
HEIGHT_MEMORY_SEC = 2.0    # remember the person's (standing) height over this window

# Camera-angle-robust signals. Seen from above, a fall doesn't move the hips down the image
# much and a lying body can look diagonal, but the person's box always gets much SHORTER.
COLLAPSE_WINDOW_SEC = 1.0  # sudden change #3: box height dropped by COLLAPSE_RATIO or more
COLLAPSE_RATIO = 0.45      #   compared with the tallest box in the last COLLAPSE_WINDOW_SEC
STANDING_MEMORY_SEC = 5.0  # standing height = tallest box over this window (longer, so slow
                           #   falls still remember how tall the person was)
LOW_HEIGHT_RATIO = 0.55    # lying #3: box below this fraction of standing height...
LOW_LYING_ANGLE_DEG = 35.0 #   ...and body tilted more than this (or tilt unknown)
LOST_FALL_SEC = 1.0        # a FALLING person who vanishes while low for this long => fall
STILL_SEC = 1.5            # a FALLING person who then barely moves for this long => fall, even
                           #   if they don't look lying (keypoints are often wrong when the body
                           #   is hidden behind furniture)
STILL_MOVE = 0.10          # 'barely moves': box centre and height stay within this fraction
                           #   of the box height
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
    axis: str | None = None   # which keypoints the tilt came from, e.g. "shoulders-hips"


@dataclass
class _Track:
    # (time, hip_y, box_height, tilt_or_None, axis_or_None, box_cx, box_cy) samples
    history: deque = field(default_factory=deque)
    last_box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    state: str = "UPRIGHT"
    descent_time: float | None = None
    lying_since: float | None = None
    upright_since: float | None = None
    last_seen: float = 0.0
    last_low: bool = False     # was the person low/lying when last seen? (for LOST_FALL_SEC)


def _midpoint(kps, kconf, a, b):
    """Midpoint of two keypoints, or None if either isn't confidently detected."""
    if kconf is not None and (kconf[a] < KP_CONF or kconf[b] < KP_CONF):
        return None
    return ((kps[a][0] + kps[b][0]) / 2.0, (kps[a][1] + kps[b][1]) / 2.0)


def _mean_point(kps, kconf, idxs, need_all=False):
    """Mean of the confidently detected keypoints in idxs (all of them if need_all), or None."""
    ok = [i for i in idxs if kconf is None or kconf[i] >= KP_CONF]
    if not ok or (need_all and len(ok) < len(idxs)):
        return None
    return (sum(kps[i][0] for i in ok) / len(ok), sum(kps[i][1] for i in ok) / len(ok))


def _angle(top, bottom) -> float | None:
    dx = top[0] - bottom[0]
    dy = bottom[1] - top[1]  # image y grows downward, so flip it
    if dx == 0 and dy == 0:
        return None
    # atan2(|dx|, dy): 0 when top is straight above bottom.
    # If dy < 0 (upside down) the angle exceeds 90, which still counts as "not upright".
    return math.degrees(math.atan2(abs(dx), dy))


def body_axis(kps, kconf) -> tuple[float | None, str | None]:
    """
    Tilt of the body from vertical (0 = upright, 90 = horizontal) and which axis it came from.
    Prefers the torso (shoulders->hips, both sides required, as before). If those aren't all
    visible, uses the best visible top point (shoulders, else head) and bottom point
    (hips, else ankles, else knees); one side of a pair is enough for these fallbacks.
    """
    shoulders = _midpoint(kps, kconf, L_SHOULDER, R_SHOULDER)
    hips = _midpoint(kps, kconf, L_HIP, R_HIP)
    if shoulders is not None and hips is not None:
        return _angle(shoulders, hips), "shoulders-hips"

    top = next(((n, p) for n, idx in AXIS_TOP.items()
                if (p := _mean_point(kps, kconf, idx)) is not None), None)
    bottom = next(((n, p) for n, idx in AXIS_BOTTOM.items()
                   if (p := _mean_point(kps, kconf, idx)) is not None), None)
    if top is None and USE_LEG_AXIS:
        hips_any = _mean_point(kps, kconf, AXIS_BOTTOM["hips"])
        ankles = _mean_point(kps, kconf, AXIS_BOTTOM["ankles"])
        if hips_any is not None and ankles is not None:
            return _angle(hips_any, ankles), "hips-ankles"
        return None, None
    if top is None or bottom is None:
        return None, None
    return _angle(top[1], bottom[1]), f"{top[0]}-{bottom[0]}"


def torso_angle_deg(kps, kconf) -> float | None:
    """Body tilt from vertical; see body_axis()."""
    return body_axis(kps, kconf)[0]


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
        Call this on EVERY frame, with track_ids=None when nobody is detected: that is how
        a person who drops out of sight mid-fall still gets an alert (LOST_FALL_SEC).
        """
        if track_ids is None:
            boxes, track_ids, keypoints, kp_conf = [], [], [], None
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
            angle, axis = body_axis(kps, kc)
            if angle is not None:
                lying = angle > LYING_ANGLE_DEG
            else:
                lying = (w / max(h, 1.0)) > LYING_ASPECT

            # --- Signal 3: descent speed ---------------------------------------------
            hips = _midpoint(kps, kc, L_HIP, R_HIP)
            hip_y = hips[1] if hips is not None else (y1 + y2) / 2.0
            tr.history.append((t, hip_y, h, angle, axis, (x1 + x2) / 2.0, (y1 + y2) / 2.0))
            while tr.history and t - tr.history[0][0] > STANDING_MEMORY_SEC:
                tr.history.popleft()

            # Reference height = tallest box recently seen, i.e. roughly the standing
            # height. Mid-fall, the box gets shorter, so the current height would be misleading.
            ref_h = max(s[2] for s in tr.history if t - s[0] <= HEIGHT_MEMORY_SEC)
            standing_h = max(s[2] for s in tr.history)

            # --- Signal 5: height collapse (works from any camera angle) --------------
            prev_h = [s[2] for s in tr.history if 0 < t - s[0] <= COLLAPSE_WINDOW_SEC]
            collapse = bool(prev_h) and h <= (1.0 - COLLAPSE_RATIO) * max(prev_h)

            # Low and tilted counts as lying too: from above, a lying body is foreshortened
            # and may look neither horizontal nor wide.
            low = h < LOW_HEIGHT_RATIO * standing_h
            if low and (angle is None or angle > LOW_LYING_ANGLE_DEG):
                lying = True
            tr.last_low = low or lying
            speed = 0.0
            past = [s for s in tr.history if t - s[0] <= DESCENT_WINDOW_SEC]
            if past:
                t0, y0 = past[0][0], past[0][1]
                dt = t - t0
                if dt >= 0.15:
                    speed = (hip_y - y0) / max(ref_h, 1.0) / dt  # positive = moving down

            # --- Signal 4: tilt rate -------------------------------------------------
            fast_tilt = False
            if angle is not None and angle > LYING_ANGLE_DEG:
                # Only compare tilts measured along the same body axis: torso vs. shoulders->feet
                # can differ a lot for the same pose, and that jump is not a real "fast tilt".
                recent_tilts = [s[3] for s in tr.history
                                if s[3] is not None and s[4] == axis and t - s[0] <= TILT_WINDOW_SEC]
                fast_tilt = angle - min(recent_tilts) >= TILT_CHANGE_DEG

            if speed > DESCENT_SPEED or fast_tilt or collapse:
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
                elif self._still_since_drop(tr, t, h):
                    tr.state = "FALLEN"   # sudden change, then motionless: likely down
                    new_alert = True
                elif not recent_drop:
                    tr.state = "UPRIGHT"  # dropped fast but never ended up lying (e.g. sat down)
            elif tr.state == "FALLEN":
                if tr.upright_since is not None and t - tr.upright_since >= RECOVER_SEC:
                    tr.state = "UPRIGHT"
                    tr.descent_time = None

            results.append(PersonResult(tid, (x1, y1, x2, y2), tr.state, angle, speed, new_alert, axis))

        # A person who was FALLING and vanished while low (hidden by furniture, too dark, or
        # an odd pose the model can't see) most likely went down: alert instead of losing them.
        for tid, tr in self.tracks.items():
            if (tid not in current_ids and tr.state == "FALLING" and tr.last_low
                    and t - tr.last_seen >= LOST_FALL_SEC
                    and tr.descent_time is not None
                    and tr.last_seen - tr.descent_time <= FALL_TIMEOUT_SEC):
                tr.state = "FALLEN"
                results.append(PersonResult(tid, tr.last_box, tr.state, None, 0.0, True, "lost"))

        # Forget people who left the scene
        for tid in [k for k, v in self.tracks.items() if t - v.last_seen > FORGET_TRACK_SEC]:
            del self.tracks[tid]

        return results

    @staticmethod
    def _still_since_drop(tr, t, h) -> bool:
        """True if, for the last STILL_SEC (all of it after the sudden change), the box hardly moved."""
        if tr.descent_time is None or t - tr.descent_time < STILL_SEC:
            return False
        win = [s for s in tr.history if t - s[0] <= STILL_SEC]
        if len(win) < 5 or t - win[0][0] < 0.8 * STILL_SEC:
            return False      # too few samples (e.g. detections dropped out) to call it still
        tol = STILL_MOVE * max(h, 1.0)
        for k in (2, 5, 6):   # box height, centre x, centre y
            vals = [s[k] for s in win]
            if max(vals) - min(vals) > tol:
                return False
        return True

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
