"""
Play videos from clips/ in real time while running fall detection on them.

    python src/main.py                 # play every video in clips/, one after another
    python src/main.py test            # play every video in a folder (or name single files)
    python src/main.py --detector rules   # use the hand-written rules, not the trained classifier
    python src/main.py --every-frame   # analyze every frame (slow motion if the model can't keep up)

Each clip opens paused on its first frame. Keys:
       SPACE play/pause   r restart clip   n next clip   q / ESC quit
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
from ultralytics import YOLO

from classifier import MODEL_FILE, MODELS_DIR, LiveFallClassifier, ScoredPerson
from detector import FallDetector

CLIPS_DIR = Path(__file__).resolve().parent.parent / "clips"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
WINDOW = "Fall Detection"
MAX_DISPLAY_WIDTH = 1280

STATE_COLORS = {  # BGR
    "UPRIGHT": (80, 200, 80),
    "FALLING": (0, 165, 255),
    "FALLEN": (0, 0, 255),
}


def load_pose_model(name: str) -> YOLO:
    """
    Load a YOLO pose model from models/, whatever folder the script is run from. A standard model
    that isn't there yet is downloaded into it. A path to a model elsewhere works too.
    """
    if Path(name).name == name:       # just a file name, no folder
        MODELS_DIR.mkdir(exist_ok=True)
        name = str(MODELS_DIR / name)
    return YOLO(name)


def _is_uncompressed_avi(path: Path) -> bool:
    """True for AVIs that store raw 'DIB ' frames (the Le2i clips): codec field is 'DIB ' or 0."""
    if path.suffix.lower() != ".avi":
        return False
    try:
        with path.open("rb") as f:
            head = f.read(4096)
    except OSError:
        return False
    i = head.find(b"strh")
    return i >= 0 and head[i + 12:i + 16] in (b"DIB ", b"\0\0\0\0")


def open_video(path: Path) -> cv2.VideoCapture:
    """
    OpenCV's bundled FFmpeg crashes the whole process (segfault, no Python error) on
    uncompressed AVIs. On Windows, read those with Media Foundation instead, which handles them.
    """
    if _is_uncompressed_avi(path) and hasattr(cv2, "CAP_MSMF"):
        cap = cv2.VideoCapture(str(path), cv2.CAP_MSMF)
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(str(path))


def alert(clip_name: str, t_video: float, track_id: int) -> None:
    """Called once per confirmed fall. Prints, and plays a non-blocking system sound on Windows."""
    print(f"[ALERT] FALL DETECTED  clip={clip_name}  t={t_video:6.2f}s  person_id={track_id}")
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)  # async, won't stall playback
    except Exception:
        pass


def describe(p) -> str:
    """The text above a person's box: the classifier's fall score, or the rules' signals."""
    if isinstance(p, ScoredPerson):
        return f"id{p.track_id} fall score " + (f"{p.score:.0%}" if p.score is not None else "...")
    angle = f"{p.torso_angle:.0f}deg" if p.torso_angle is not None else "n/a"
    if p.axis and p.axis != "shoulders-hips":   # tilt came from a stand-in axis
        angle += f"({p.axis})"
    return f"id{p.track_id} {p.state} tilt={angle} v={p.descent_speed:+.1f}"


def draw_overlay(frame, people, clip_name, t_video, proc_fps, dropped, events):
    h, w = frame.shape[:2]

    # Per-person box + label
    for p in people:
        x1, y1, x2, y2 = (int(v) for v in p.box)
        color = STATE_COLORS[p.state]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        label = describe(p)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(frame, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Top status banner
    states = {p.state for p in people}
    if "FALLEN" in states:
        text, color = "FALL DETECTED", (0, 0, 255)
    elif "FALLING" in states:
        text, color = "Possible fall...", (0, 165, 255)
    else:
        text, color = "No fall", (60, 160, 60)
    cv2.rectangle(frame, (0, 0), (w, 50), color, -1)
    cv2.putText(frame, text, (15, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)

    # Bottom HUD
    hud = f"{clip_name}  t={t_video:5.1f}s  model={proc_fps:4.1f} fps  dropped={dropped}"
    cv2.rectangle(frame, (0, h - 30), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, hud, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # Event log (most recent alerts) on the right
    for i, ev in enumerate(events[-5:]):
        cv2.putText(frame, ev, (w - 330, 80 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return frame


def fit_to_screen(frame):
    h, w = frame.shape[:2]
    if w <= MAX_DISPLAY_WIDTH:
        return frame
    s = MAX_DISPLAY_WIDTH / w
    return cv2.resize(frame, (int(w * s), int(h * s)))


def run_clip(path: Path, args) -> str:
    """Play one clip. Returns 'next', 'restart' or 'quit'."""
    # A fresh model per clip also resets the tracker, so IDs don't leak between videos.
    model = load_pose_model(args.model)
    detector = LiveFallClassifier() if args.detector == "classifier" else FallDetector()

    cap = open_video(path)
    if not cap.isOpened():
        print(f"Could not open {path}")
        return "next"
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 240:
        fps = 30.0

    # Warm-up: the first inference is slow (loading weights onto the GPU, compiling kernels).
    # Do it BEFORE starting the playback clock, or the player would skip the clip's first seconds.
    ok, first = cap.read()
    if ok:
        model.predict(first, imgsz=args.imgsz, device=args.device, verbose=False)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    next_idx = 0          # index of the next frame cap.read() will return
    frame_idx = 0
    dropped = 0
    events: list[str] = []
    proc_times: deque[float] = deque(maxlen=30)
    # Start paused on the first frame (unless --autoplay); SPACE starts playback.
    display = fit_to_screen(first.copy()) if ok else None
    paused = not args.autoplay
    ended = False
    clock_start = time.perf_counter()

    # Show "Room 2/video (1).avi", not just "video (1).avi": the same file name exists in several folders.
    clip_name = f"{path.parent.name}/{path.name}"
    print(f"\n▶ {clip_name}  ({fps:.1f} fps)")

    while True:
        if not paused and not ended:
            # --- Real-time pacing: which frame SHOULD be showing right now? ---
            if not args.every_frame:
                target_idx = int((time.perf_counter() - clock_start) * fps)
                while next_idx < target_idx:      # we're behind: skip frames
                    if not cap.grab():
                        break
                    next_idx += 1
                    dropped += 1

            ok, frame = cap.read()
            if not ok:
                ended = True
                print(f"■ end of {clip_name}: {len(events)} fall alert(s), "
                      f"{dropped} of {next_idx} frames skipped to keep up")
                if display is not None:
                    cv2.putText(display, "END - [r]eplay  [n]ext  [q]uit", (15, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                if args.auto_advance:
                    return "next"
            else:
                frame_idx = next_idx
                next_idx += 1
                t_video = frame_idx / fps

                # --- Run the pose model + tracker on this frame ---
                t0 = time.perf_counter()
                r = model.track(frame, persist=True, verbose=False, imgsz=args.imgsz,
                                conf=args.conf, device=args.device)[0]
                proc_times.append(time.perf_counter() - t0)

                people = []
                if r.boxes is not None and r.boxes.id is not None and r.keypoints is not None:
                    kconf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
                    people = detector.update(
                        t_video,
                        r.boxes.xyxy.cpu().numpy(),
                        r.boxes.id.cpu().numpy(),
                        r.keypoints.xy.cpu().numpy(),
                        kconf,
                    )
                else:  # nobody detected: still tick the detector, someone may have vanished mid-fall
                    people = detector.update(t_video, None, None, None, None)
                for p in people:
                    if p.new_alert:
                        alert(clip_name, t_video, p.track_id)
                        events.append(f"FALL id{p.track_id} @ {t_video:.1f}s")

                # r.plot() draws the skeletons; we then add our own boxes/labels on top
                canvas = r.plot(boxes=False, labels=False)
                proc_fps = len(proc_times) / max(sum(proc_times), 1e-6)
                display = fit_to_screen(
                    draw_overlay(canvas, people, clip_name, t_video, proc_fps, dropped, events))

        if display is not None:
            shown = display
            if paused:
                shown = display.copy()
                msg = "PAUSED - press SPACE to play" if next_idx else "Press SPACE to play"
                cv2.putText(shown, msg, (15, shown.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 0, 0), 6)
                cv2.putText(shown, msg, (15, shown.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (255, 255, 255), 2)
            cv2.imshow(WINDOW, shown)

        # Wait until this frame's scheduled time (if the model was faster than real time)
        if paused or ended or args.every_frame:
            wait_ms = 30 if (paused or ended) else 1
        else:
            ahead = (frame_idx + 1) / fps - (time.perf_counter() - clock_start)
            wait_ms = max(1, int(ahead * 1000))
        key = cv2.waitKey(wait_ms) & 0xFF

        if key in (ord("q"), 27):
            return "quit"
        if key == ord("n"):
            return "next"
        if key == ord("r"):
            return "restart"
        if key == ord(" ") and not ended:
            paused = not paused
            if not paused:  # shift the clock so we resume where we paused instead of jumping ahead
                clock_start = time.perf_counter() - next_idx / fps
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return "quit"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", help="video files or folders (default: everything in clips/)")
    ap.add_argument("--detector", choices=("classifier", "rules"), default="classifier",
                    help="what decides whether it is a fall: the trained classifier (default) or the rules")
    ap.add_argument("--model", default="yolo11m-pose.pt",
                    help="pose model in models/; auto-downloads. yolo11n-pose.pt is ~2x faster but often misses people lying down")
    ap.add_argument("--imgsz", type=int, default=960,
                    help="inference resolution (lower = faster; 960 keeps small/half-hidden people)")
    ap.add_argument("--conf", type=float, default=0.1,
                    help="detection confidence cutoff. Low on purpose: the tracker uses weak detections\n                         to keep following people mid-fall, and only starts new tracks at >= 0.25")
    ap.add_argument("--device", default=None, help="'cpu', '0' for first GPU, or leave empty for auto")
    ap.add_argument("--every-frame", action="store_true",
                    help="process every frame instead of dropping frames to stay real-time")
    ap.add_argument("--auto-advance", action="store_true", help="go to the next clip automatically")
    ap.add_argument("--autoplay", action="store_true",
                    help="start playing immediately instead of waiting for SPACE")
    args = ap.parse_args()

    if args.detector == "classifier" and not MODEL_FILE.exists():
        print(f"No trained classifier ({MODEL_FILE.name}) yet: run tools/train.py. Using the rules instead.")
        args.detector = "rules"

    if not args.videos:
        CLIPS_DIR.mkdir(exist_ok=True)
    videos = []
    for path in [Path(v) for v in args.videos] or [CLIPS_DIR]:
        if path.is_dir():
            videos += sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
        elif path.is_file():
            videos.append(path)
        else:
            print(f"Not found: {path}")
    if not videos:
        print(f"No videos found. Drop some files ({', '.join(sorted(VIDEO_EXTS))}) into {args.videos[0] if args.videos else CLIPS_DIR}")
        return

    print(f"{len(videos)} video(s). Falls decided by: "
          + ("the trained classifier" if args.detector == "classifier" else "the hand-written rules"))
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    i = 0
    while i < len(videos):
        action = run_clip(videos[i], args)
        if action == "quit":
            break
        if action == "next":
            i += 1
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
