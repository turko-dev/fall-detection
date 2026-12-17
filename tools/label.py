"""
Label clips as fall / no fall, one keypress per clip. Saves to clips/labels.csv after every key,
so you can quit at any time and carry on later.

    python tools/label.py                    # every clip that doesn't have a label yet
    python tools/label.py "clips/Room 2"     # only this folder (or these files)
    python tools/label.py --relabel          # also show clips that already have a label

Each clip loops until you decide. Keys:
    1  fall           0  no fall          s  skip (leave unlabelled)
    b  back to the previous clip          q / ESC  quit
    SPACE  pause/play    a / d  jump back / forward 1 s    r  restart clip
    + / -  play faster / slower

Labels from file names (CAUCAFall's Fall*/Walk*/...) count as labelled, so those clips are
skipped unless you pass --relabel. A label you give here overrides the file name.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import cv2

import _paths  # noqa: F401  (must come before the project imports)
from evaluate import LABELS_FILE, label_for, load_label_file, rel
from main import CLIPS_DIR, VIDEO_EXTS, open_video

WINDOW = "Label clips"
DISPLAY_HEIGHT = 600          # Le2i clips are 320x240; scale them up so falls are easy to see
SPEEDS = [0.5, 1.0, 1.5, 2.0, 3.0]


def save_labels(labels: dict[str, int]) -> None:
    """Rewrite labels.csv (sorted), via a temp file so a crash can't leave it half-written."""
    tmp = LABELS_FILE.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "fall"])
        for clip in sorted(labels):
            w.writerow([clip, labels[clip]])
    os.replace(tmp, LABELS_FILE)


def load_frames(path: Path):
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 240:
        fps = 25.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if h != DISPLAY_HEIGHT:
            f = cv2.resize(f, (int(w * DISPLAY_HEIGHT / h), DISPLAY_HEIGHT))
        frames.append(f)
    cap.release()
    return frames, fps


def put(img, text, org, scale=0.7, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def render(frame, clip, i, n, idx, total, fps, current, paused, speed, n_labelled):
    img = frame.copy()
    h, w = img.shape[:2]
    put(img, f"[{i + 1}/{n}]  {clip}", (10, 28))
    if current is None:
        put(img, "current label: none", (10, 58), 0.6, (200, 200, 200))
    else:
        txt, col = ("FALL", (60, 60, 255)) if current[0] == 1 else ("NO FALL", (80, 220, 80))
        put(img, f"current label: {txt}  ({current[1]})", (10, 58), 0.6, col)
    status = f"{idx / fps:5.1f}s / {total / fps:.1f}s   x{speed:g}" + ("   PAUSED" if paused else "")
    put(img, status, (10, h - 50), 0.6)
    put(img, "1 fall   0 no fall   s skip   b back   q quit   |   SPACE a d r + -",
        (10, h - 18), 0.5, (220, 220, 220))
    put(img, f"labelled this session: {n_labelled}", (w - 270, 28), 0.55, (220, 220, 220))
    # progress bar
    cv2.rectangle(img, (0, h - 6), (int(w * (idx + 1) / max(total, 1)), h), (0, 200, 255), -1)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="clip files or folders (default: all of clips/)")
    ap.add_argument("--relabel", action="store_true", help="include clips that already have a label")
    args = ap.parse_args()

    roots = [Path(p) for p in args.paths] or [CLIPS_DIR]
    videos: list[Path] = []
    for root in roots:
        if root.is_dir():
            videos += [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
        elif root.is_file():
            videos.append(root)
        else:
            print(f"Not found: {root}")
    videos = sorted(set(videos))

    labels = load_label_file()              # what's in labels.csv (we only ever write these)
    queue = [v for v in videos if args.relabel or label_for(rel(v), labels)[0] is None]
    if not queue:
        print("Nothing to label: every clip already has a label (use --relabel to review them).")
        return
    print(f"{len(queue)} clip(s) to label. Saving to {LABELS_FILE}")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    i, n_labelled = 0, 0
    speed_i = SPEEDS.index(1.0)
    while 0 <= i < len(queue):
        path = queue[i]
        clip = rel(path)
        frames, fps = load_frames(path)
        if not frames:
            print(f"  could not read {clip}, skipping")
            i += 1
            continue

        idx, paused = 0, False
        last = time.perf_counter()
        action = None
        while action is None:
            label, source = label_for(clip, labels)
            current = None if label is None else (label, source)
            cv2.imshow(WINDOW, render(frames[idx], clip, i, len(queue), idx, len(frames), fps,
                                      current, paused, SPEEDS[speed_i], n_labelled))
            key = cv2.waitKey(5) & 0xFF

            if key in (ord("1"), ord("0")):
                labels[clip] = 1 if key == ord("1") else 0
                save_labels(labels)
                n_labelled += 1
                print(f"  {clip}: {'FALL' if labels[clip] else 'no fall'}")
                action = "next"
            elif key == ord("s"):
                action = "next"
            elif key == ord("b"):
                action = "back"
            elif key in (ord("q"), 27):
                action = "quit"
            elif key == ord(" "):
                paused = not paused
            elif key == ord("r"):
                idx, paused = 0, False
            elif key == ord("a"):
                idx = max(0, idx - int(fps))
            elif key == ord("d"):
                idx = min(len(frames) - 1, idx + int(fps))
            elif key in (ord("+"), ord("=")):
                speed_i = min(speed_i + 1, len(SPEEDS) - 1)
            elif key in (ord("-"), ord("_")):
                speed_i = max(speed_i - 1, 0)
            elif cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                action = "quit"

            # advance playback at the clip's own speed (x the chosen multiplier), looping
            now = time.perf_counter()
            if paused:
                last = now
            else:
                step = int((now - last) * fps * SPEEDS[speed_i])
                if step:
                    idx = (idx + step) % len(frames)
                    last += step / (fps * SPEEDS[speed_i])

        if action == "quit":
            break
        i = i - 1 if action == "back" and i > 0 else (i if action == "back" else i + 1)

    cv2.destroyAllWindows()
    remaining = sum(label_for(rel(v), labels)[0] is None for v in videos)
    print(f"Labelled {n_labelled} clip(s) this session. {remaining} clip(s) still unlabelled.")
    print("Re-score finished evaluation runs with:  python tools/evaluate.py --resume")


if __name__ == "__main__":
    main()
