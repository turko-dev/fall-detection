"""
Score the fall detector against labelled clips, without opening a video window.

    python tools/evaluate.py                          # every clip under clips/
    python tools/evaluate.py "clips/Room 1" clips/Nighttime   # only these folders (or files)
    python tools/evaluate.py --resume                 # skip clips already in results/summary.csv
                                                #   (and re-score them with the current labels)
    python tools/evaluate.py --sample 20              # 20 random clips (add --seed 7 to repeat a sample)
    python tools/evaluate.py --stride 2               # analyze every 2nd frame (about 2x faster)

Every frame is analyzed (no frame skipping), so results are repeatable and don't depend on
how fast your machine is.

Labels (does the clip contain a fall?):
  1. clips/labels.csv, if it exists, wins. Columns: path,fall  with path relative to clips/
     (e.g.  Room 2/video (1).avi,1 ) and fall = 1 or 0.
  2. Otherwise, CAUCAFall-style file names: Fall*  -> 1;  Hop/Kneel/Pickupobject/SitDown/Walk -> 0.
  3. Anything else is unlabelled: it still gets run and logged, but isn't scored.

Output (in results/):
  summary.csv          one row per clip: label, prediction, outcome (TP/FP/FN/TN/unlabelled),
                       first alert time, furthest state reached, and how often a person was seen
  frames/<clip>.csv    one row per detected person per frame: the signals behind every decision.
                       Open the file for a missed clip to see where it went wrong.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
import time
from pathlib import Path

import cv2

from _paths import ROOT
from detector import FallDetector, KP_CONF, L_HIP, L_SHOULDER, R_HIP, R_SHOULDER
from main import CLIPS_DIR, VIDEO_EXTS, load_pose_model, open_video

RESULTS_DIR = ROOT / "results"
SUMMARY = RESULTS_DIR / "summary.csv"
FRAMES_DIR = RESULTS_DIR / "frames"
LABELS_FILE = CLIPS_DIR / "labels.csv"

FALL_PREFIXES = ("Fall",)
NON_FALL_PREFIXES = ("Hop", "Kneel", "Pickupobject", "SitDown", "Walk")
STATE_RANK = {"NONE": 0, "UPRIGHT": 1, "FALLING": 2, "FALLEN": 3}

SUMMARY_COLS = [
    "clip", "label", "predicted", "outcome", "label_source", "first_alert_s", "n_alerts",
    "max_state", "duration_s", "frames", "person_frames_pct", "tilt_known_pct", "seconds_to_run",
]
FRAME_COLS = [
    "frame", "t", "n_people", "track_id", "state", "tilt_deg", "descent_speed", "aspect",
    "box_h", "conf_l_shoulder", "conf_r_shoulder", "conf_l_hip", "conf_r_hip", "new_alert", "axis",
]


def rel(path: Path) -> str:
    """Clip id used in every output: the path relative to clips/, with forward slashes."""
    try:
        return path.resolve().relative_to(CLIPS_DIR.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_label_file() -> dict[str, int]:
    if not LABELS_FILE.exists():
        return {}
    labels = {}
    with LABELS_FILE.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v = (row.get("fall") or "").strip()
            if v in ("0", "1"):
                labels[row["path"].strip().replace("\\", "/")] = int(v)
    return labels


def label_for(clip: str, label_file: dict[str, int]) -> tuple[int | None, str]:
    if clip in label_file:
        return label_file[clip], "labels.csv"
    name = clip.rsplit("/", 1)[-1].replace(" ", "")   # "Sit Down (1)" == "SitDown"
    if name.startswith(FALL_PREFIXES):
        return 1, "filename"
    if name.startswith(NON_FALL_PREFIXES):
        return 0, "filename"
    return None, ""


def frames_csv_path(clip: str) -> Path:
    # "Room 2/video (1).avi" -> "Room 2__video (1).avi.csv"; keeps names unique across folders
    return FRAMES_DIR / (re.sub(r'[\\/:*?"<>|]', "__", clip) + ".csv")


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def run_clip(path: Path, args, label, label_source) -> dict:
    clip = rel(path)
    model = load_pose_model(args.model)          # fresh model = fresh tracker per clip
    detector = FallDetector()
    cap = open_video(path)
    if not cap.isOpened():
        print(f"  could not open {clip}")
        return {}
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 240:
        fps = 30.0

    t_start = time.perf_counter()
    frame_idx = -1
    analyzed = person_frames = tilt_frames = 0
    alerts: list[float] = []
    max_state = "NONE"

    out = frames_csv_path(clip)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FRAME_COLS)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % args.stride:
                continue
            analyzed += 1
            t = frame_idx / fps
            r = model.track(frame, persist=True, verbose=False, imgsz=args.imgsz,
                            conf=args.conf, device=args.device)[0]

            people, kconf = [], None
            if r.boxes is not None and r.boxes.id is not None and r.keypoints is not None:
                kconf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
                people = detector.update(t, r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy(),
                                         r.keypoints.xy.cpu().numpy(), kconf)
            else:  # nobody detected: still tick the detector (lost-while-falling rule)
                people = detector.update(t, None, None, None, None)
            if not people:
                w.writerow([frame_idx, fmt(t), 0] + [""] * (len(FRAME_COLS) - 3))
                continue

            person_frames += 1
            if any(p.torso_angle is not None for p in people):
                tilt_frames += 1
            for i, p in enumerate(people):
                if STATE_RANK[p.state] > STATE_RANK[max_state]:
                    max_state = p.state
                if p.new_alert:
                    alerts.append(t)
                x1, y1, x2, y2 = p.box
                bw, bh = x2 - x1, y2 - y1
                kc = kconf[i] if kconf is not None and i < len(kconf) else None  # 'lost' rows have none
                confs = [fmt(float(kc[k])) if kc is not None else ""
                         for k in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)]
                w.writerow([frame_idx, fmt(t), len(people), p.track_id, p.state,
                            fmt(p.torso_angle, 1), fmt(p.descent_speed),
                            fmt(bw / max(bh, 1.0)), fmt(bh, 0), *confs, int(p.new_alert), p.axis or ""])
    cap.release()

    predicted = int(bool(alerts))
    if label is None:
        outcome = "unlabelled"
    else:
        outcome = {(1, 1): "TP", (0, 1): "FP", (1, 0): "FN", (0, 0): "TN"}[(label, predicted)]
    return {
        "clip": clip,
        "label": "" if label is None else label,
        "predicted": predicted,
        "outcome": outcome,
        "label_source": label_source,
        "first_alert_s": fmt(alerts[0]) if alerts else "",
        "n_alerts": len(alerts),
        "max_state": max_state,
        "duration_s": fmt((frame_idx + 1) / fps, 1),
        "frames": analyzed,
        "person_frames_pct": fmt(100.0 * person_frames / max(analyzed, 1), 0),
        "tilt_known_pct": fmt(100.0 * tilt_frames / max(person_frames, 1), 0),
        "seconds_to_run": fmt(time.perf_counter() - t_start, 1),
    }


def print_report(rows: list[dict]) -> None:
    scored = [r for r in rows if r["outcome"] in ("TP", "FP", "FN", "TN")]
    n = {k: sum(r["outcome"] == k for r in scored) for k in ("TP", "FP", "FN", "TN")}
    unlabelled = len(rows) - len(scored)

    print("\n" + "=" * 70)
    print(f"Scored clips: {len(scored)}   (unlabelled, not scored: {unlabelled})")
    if scored:
        recall = n["TP"] / max(n["TP"] + n["FN"], 1)
        precision = n["TP"] / max(n["TP"] + n["FP"], 1)
        print(f"  falls caught    TP={n['TP']:3d}   falls missed       FN={n['FN']:3d}"
              f"   -> recall    {recall:6.1%}")
        print(f"  false alarms    FP={n['FP']:3d}   correctly quiet    TN={n['TN']:3d}"
              f"   -> precision {precision:6.1%}")

        print("\nBy folder (TP/FN/FP/TN):")
        folders = sorted({r["clip"].rsplit("/", 1)[0] if "/" in r["clip"] else "." for r in scored})
        for folder in folders:
            fr = [r for r in scored if (r["clip"].rsplit("/", 1)[0] if "/" in r["clip"] else ".") == folder]
            c = [sum(r["outcome"] == k for r in fr) for k in ("TP", "FN", "FP", "TN")]
            print(f"  {folder:<20} {c[0]:3d} / {c[1]:3d} / {c[2]:3d} / {c[3]:3d}")

    misses = [r for r in scored if r["outcome"] == "FN"]
    if misses:
        print("\nMissed falls, by how far the detector got:")
        print("  (NONE = never saw a person, UPRIGHT = saw them but no sudden change,")
        print("   FALLING = saw the drop but they never counted as lying long enough)")
        for state in ("NONE", "UPRIGHT", "FALLING"):
            group = [r for r in misses if r["max_state"] == state]
            if group:
                print(f"  {state} ({len(group)}):")
                for r in group:
                    print(f"     {r['clip']:<45} person seen {r['person_frames_pct']:>3}% of frames,"
                          f" tilt known {r['tilt_known_pct']:>3}%")
    fps_ = [r for r in scored if r["outcome"] == "FP"]
    if fps_:
        print("\nFalse alarms:")
        for r in fps_:
            print(f"     {r['clip']:<45} first alert at {r['first_alert_s']}s")
    print(f"\nPer-clip results: {SUMMARY}")
    print(f"Per-frame signals: {FRAMES_DIR}{Path('/')}<clip>.csv   (tilt is blank when no body axis "
          f"has keypoints above KP_CONF={KP_CONF}; 'axis' says which one was used)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="clip files or folders (default: all of clips/)")
    ap.add_argument("--model", default="yolo11m-pose.pt", help="pose model in models/; auto-downloads")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--device", default=None, help="'cpu', '0' for first GPU, or empty for auto")
    ap.add_argument("--stride", type=int, default=1, help="analyze every Nth frame (default 1 = all)")
    ap.add_argument("--resume", action="store_true",
                    help="keep existing results/summary.csv rows and skip those clips")
    ap.add_argument("--labelled-only", action="store_true", help="skip clips that have no label")
    ap.add_argument("--out", default=None,
                    help="results folder (default results/); use another to compare two runs")
    ap.add_argument("--sample", type=int, default=None,
                    help="run only N randomly chosen clips (picked after the other filters)")
    ap.add_argument("--seed", type=int, default=None,
                    help="random seed for --sample; reuse it to get the same clips again")
    args = ap.parse_args()
    args.stride = max(1, args.stride)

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

    label_file = load_label_file()
    if args.out:
        global RESULTS_DIR, SUMMARY, FRAMES_DIR
        RESULTS_DIR = Path(args.out)
        SUMMARY, FRAMES_DIR = RESULTS_DIR / "summary.csv", RESULTS_DIR / "frames"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    if args.resume and SUMMARY.exists():
        with SUMMARY.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        # Re-score finished clips with the current labels, so adding labels.csv later
        # doesn't require re-running the model.
        for r in rows:
            label, source = label_for(r["clip"], label_file)
            r["label"], r["label_source"] = ("" if label is None else label), source
            r["outcome"] = ("unlabelled" if label is None else
                            {(1, 1): "TP", (0, 1): "FP", (1, 0): "FN", (0, 0): "TN"}[(label, int(r["predicted"]))])
    done = {r["clip"] for r in rows}

    todo = []
    for v in videos:
        clip = rel(v)
        label, source = label_for(clip, label_file)
        if clip in done or (args.labelled_only and label is None):
            continue
        todo.append((v, label, source))
    if args.sample is not None and args.sample < len(todo):
        seed = args.seed if args.seed is not None else random.randrange(10_000)
        todo = sorted(random.Random(seed).sample(todo, args.sample), key=lambda x: x[0])
        print(f"Random sample of {args.sample} clips (seed {seed}; pass --seed {seed} to repeat it)")
    print(f"{len(todo)} clip(s) to run, {len(done)} already done. "
          f"Labels: {len(label_file)} from labels.csv, the rest from file names.")

    # Write the summary as we go, so an interrupted run (Ctrl+C) keeps what it finished.
    with SUMMARY.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
        f.flush()
        try:
            for i, (v, label, source) in enumerate(todo, 1):
                print(f"[{i}/{len(todo)}] {rel(v)} ...", end=" ", flush=True)
                r = run_clip(v, args, label, source)
                if not r:
                    continue
                rows.append(r)
                w.writerow(r)
                f.flush()
                print(f"{r['outcome']:<10} max_state={r['max_state']:<8} ({r['seconds_to_run']}s)")
        except KeyboardInterrupt:
            print("\nInterrupted; results so far are saved. Continue with --resume.")

    print_report(rows)


if __name__ == "__main__":
    main()
