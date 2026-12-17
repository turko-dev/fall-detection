"""
Mark WHEN each fall happens, so the classifier can tell the fall from the walking before it.
Saves to clips/fall_times.csv after every key, so you can quit and carry on later.

    python tools/mark_falls.py                  # every fall clip without a checked time
    python tools/mark_falls.py "clips/Room 2"   # only this folder (or these files)
    python tools/mark_falls.py --redo           # also show clips you've already done

Needs keypoints first (python tools/extract_keypoints.py). Each clip starts by looping the 3 seconds
around a suggested time, which is a guess made from the keypoints.

The moment to mark is the IMPACT: the first frame where the body hits the floor.

    ENTER  the suggestion (yellow mark) is right: save it
    f      the frame on screen is the impact: save that instead
    a / d  back / forward one frame (pauses)      A / D  back / forward 1 s (pauses)
    SPACE  pause / play        w  loop the whole clip / only the part around the mark
    s      skip       b  previous clip       x  this clip has NO fall (relabel it)
    q / ESC  quit
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

import _paths  # noqa: F401  (must come before the project imports)
from dataset import load_clips, load_fall_times, replay_rules, save_fall_times, suggest_fall_time
from evaluate import load_label_file
from label import load_frames, put, save_labels
from main import CLIPS_DIR

WINDOW = "Mark falls"


def render(frame, clip, i, n, idx, total, fps, mark, kind, paused, whole):
    img = frame.copy()
    h, w = img.shape[:2]
    put(img, f"[{i + 1}/{n}]  {clip}", (10, 28))
    if mark is not None:
        put(img, f"{kind}: {mark:.2f}s", (10, 58), 0.6, (0, 220, 255))
        if abs(idx / fps - mark) < 0.1:
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 220, 255), 8)
    put(img, f"{idx / fps:5.2f}s / {total / fps:.1f}s" + ("  PAUSED" if paused else "")
        + ("" if whole else "  (looping around the mark, w = whole clip)"), (10, h - 50), 0.55)
    put(img, "ENTER mark is right   f impact is NOW   a/d frame   A/D 1s   SPACE   s skip   b back   x no fall   q",
        (10, h - 20), 0.42, (220, 220, 220))
    cv2.rectangle(img, (0, h - 8), (int(w * (idx + 1) / total), h), (160, 160, 160), -1)
    if mark is not None:
        x = int(w * mark * fps / total)
        cv2.rectangle(img, (x - 2, h - 14), (x + 2, h), (0, 220, 255), -1)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="clip files or folders (default: all fall clips)")
    ap.add_argument("--redo", action="store_true", help="include clips that already have a time")
    args = ap.parse_args()

    times, labels = load_fall_times(), load_label_file()
    roots = [Path(p).resolve() for p in args.paths]
    queue = []
    for c in load_clips():
        path = CLIPS_DIR / c.name
        if c.label != 1 or not path.exists() or (c.name in times and not args.redo):
            continue
        if roots and not any(r == path.resolve() or r in path.resolve().parents for r in roots):
            continue
        queue.append(c)
    if not queue:
        print("Nothing to mark (have you run extract_keypoints.py? use --redo to review finished clips).")
        return
    print(f"{len(queue)} fall clip(s) to mark. Saving to clips/fall_times.csv")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    i, done = 0, 0
    while 0 <= i < len(queue):
        c = queue[i]
        frames, fps = load_frames(CLIPS_DIR / c.name)
        if not frames:
            i += 1
            continue
        n = len(frames)
        alerts = replay_rules(c)
        mark, kind = times.get(c.name), "saved"
        if mark is None:
            mark = suggest_fall_time(c, alerts)
            kind = "suggested" if alerts else "rough guess (the rules missed this one)"
        whole = mark is None or not alerts     # watch the whole clip when the guess is unreliable
        lo, hi = 0, n - 1
        if mark is not None:
            lo = min(max(0, int((mark - 1.5) * fps)), n - 1)
            hi = min(n - 1, int((mark + 1.5) * fps))
        idx, paused, action, last = (0 if whole else lo), False, None, time.perf_counter()

        while action is None:
            cv2.imshow(WINDOW, render(frames[idx], c.name, i, len(queue), idx, n, fps, mark, kind, paused, whole))
            key = cv2.waitKey(5) & 0xFF
            if key in (10, 13) and mark is not None or key == ord("f"):
                times[c.name] = idx / fps if key == ord("f") else mark
                save_fall_times(times)
                done += 1
                print(f"  {c.name}: {times[c.name]:.2f}s")
                action = "next"
            elif key == ord("x"):
                labels[c.name] = 0
                save_labels(labels)
                if times.pop(c.name, None) is not None:
                    save_fall_times(times)
                print(f"  {c.name}: relabelled as NO FALL")
                action = "next"
            elif key == ord("s"):
                action = "next"
            elif key == ord("b"):
                action = "back"
            elif key in (ord("q"), 27):
                action = "quit"
            elif key == ord(" "):
                paused = not paused
            elif key == ord("w"):
                whole = not whole
            elif key in (ord("a"), ord("d"), ord("A"), ord("D")):
                move = (1 if key in (ord("a"), ord("d")) else int(fps)) * (1 if key in (ord("d"), ord("D")) else -1)
                idx, paused = min(max(idx + move, 0), n - 1), True
            elif cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                action = "quit"

            now = time.perf_counter()
            if paused:
                last = now
            else:
                step = int((now - last) * fps)
                if step:
                    last += step / fps
                    idx += step
                    if idx > (n - 1 if whole else hi):
                        idx = 0 if whole else lo

        if action == "quit":
            break
        i = max(0, i - 1) if action == "back" else i + 1

    cv2.destroyAllWindows()
    print(f"Marked {done} clip(s) this session, {len(times)} in total.")


if __name__ == "__main__":
    main()
