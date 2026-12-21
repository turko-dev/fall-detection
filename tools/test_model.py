"""
Final test: score the saved classifier (models/fall_classifier.pt) on clips it was never trained on.

    python tools/test_model.py                      # the clips listed in clips/holdout.txt
    python tools/test_model.py "clips/Room 8"       # or any folders / clips (warns if it trained on them)
    python tools/test_model.py --model models/fall_classifier_v1.pt   # an older model, to compare

How to keep a test set:
  1. Put the clips in a folder under clips/ (e.g. clips/Room 9), label them (label.py) and
     extract keypoints (extract_keypoints.py) as usual. Marking fall times is optional here:
     they are only used to spot alerts that came too early.
  2. Add the folder to clips/holdout.txt (one folder or clip per line).
  3. Run train.py: it leaves those clips out of both the cross-validation and the final model.
  4. Run this script. Look at the score ONCE you are done changing things: if you keep tweaking
     until this number goes up, the test set stops being a fair test.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import _paths  # noqa: F401  (must come before the project imports)
import dataset as ds
import train as tr
from _paths import ROOT
from classifier import MODEL_FILE, FallNet
from main import CLIPS_DIR

SCORES_FILE = ROOT / "results" / "test_scores.csv"


def clip_name(arg: str) -> str:
    """'clips\\Room 8', 'Room 8' or a full path -> 'Room 8' (relative to clips/)."""
    p = Path(arg)
    full = p.resolve() if p.exists() else (CLIPS_DIR / p).resolve()
    try:
        return full.relative_to(CLIPS_DIR.resolve()).as_posix()
    except ValueError:
        raise SystemExit(f"{arg} is not inside {CLIPS_DIR}")


def load_nets(path: Path, device) -> tuple[list[FallNet], float, int]:
    ck = torch.load(path, weights_only=True)
    if (ck["window"], ck["grid_fps"], ck["channels"]) != (ds.WINDOW, ds.GRID_FPS, ds.N_CHANNELS):
        raise SystemExit(f"{path} was trained on different windows than the current code makes")
    nets = []
    for sd in ck["nets"]:
        n = FallNet()
        n.load_state_dict(sd)
        nets.append(n.to(device).eval())
    return nets, float(ck["threshold"]), int(ck["confirm"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="clip folders or files (default: everything in clips/holdout.txt)")
    ap.add_argument("--model", type=Path, default=MODEL_FILE)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)

    holdout = ds.load_holdout()
    wanted = [clip_name(a) for a in args.paths] or holdout
    if not wanted:
        raise SystemExit(f"Nothing to test: give folders, or list them in {ds.HOLDOUT_FILE}")
    if trained_on := [w for w in wanted if not ds.is_held_out(w, holdout)]:
        print(f"WARNING: not in holdout.txt, so train.py may have trained on them: {', '.join(trained_on)}\n"
              f"         (fine for a quick look, but it is not a fair test)\n")

    all_clips = [c for c in ds.load_clips() if ds.is_held_out(c.name, wanted)]
    unlabelled = [c.name for c in all_clips if c.label is None]
    clips = [c for c in all_clips if c.label is not None]
    if unlabelled:
        print(f"Skipping {len(unlabelled)} unlabelled clips (python tools/label.py): {', '.join(unlabelled)}")
    on_disk = {f"{w}/{p.relative_to(CLIPS_DIR / w).as_posix()}" for w in wanted if (CLIPS_DIR / w).is_dir()
               for p in (CLIPS_DIR / w).rglob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")}
    if missing := sorted(on_disk - {c.name for c in all_clips}):
        print(f"No keypoints for {len(missing)} clips (python tools/extract_keypoints.py ...): "
              f"{', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
    if not clips:
        raise SystemExit("No labelled clips with keypoints to test.")

    nets, tr.THRESHOLD, tr.CONFIRM = load_nets(args.model, device)
    with torch.no_grad():
        data = tr.build(clips, checked_only=True)
        for d in data:
            d["score"], d["when"] = tr.clip_score(nets, d, device)
            d["clf"] = int(d["score"] >= tr.THRESHOLD)

    print(f"\nModel {args.model.name} on {len(data)} clips ({sum(d['label'] for d in data)} falls)\n")
    folders = sorted({d["name"].rpartition("/")[0] for d in data})
    for folder in folders + (["All"] if len(folders) > 1 else []):
        sub = [d for d in data if folder == "All" or d["name"].rpartition("/")[0] == folder]
        print(f"{folder:<12} classifier {ds.score([(d['label'], d['clf']) for d in sub])}")
        print(f"{'':<12} rules      {ds.score([(d['label'], d['rules']) for d in sub])}")

    def names(want):
        return ", ".join(f"{d['name']} ({d['score']:.2f})" for d in data if want(d)) or "none"
    print(f"\nMissed falls: {names(lambda d: d['label'] == 1 and not d['clf'])}")
    print(f"\nFalse alarms: {names(lambda d: d['label'] == 0 and d['clf'])}")
    early = [d["name"] for d in data if d["label"] == 1 and d["when"] is not None
             and d["impact"] is not None and d["when"] < d["impact"] - 1.0]
    print(f"\nCaught, but first alert over 1 s before the marked fall: {', '.join(early) or 'none'}")

    SCORES_FILE.parent.mkdir(exist_ok=True)
    with SCORES_FILE.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip", "label", "rules", "classifier", "score", "first_alert_s", "fall_time"])
        for d in data:
            w.writerow([d["name"], d["label"], d["rules"], d["clf"], f"{d['score']:.3f}",
                        "" if d["when"] is None else f"{d['when']:.2f}",
                        "" if d["impact"] is None else f"{d['impact']:.2f}"])
    print(f"\nPer-clip scores: {SCORES_FILE}")


if __name__ == "__main__":
    main()
