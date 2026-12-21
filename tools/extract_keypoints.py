"""
Run the pose model + tracker over the clips ONCE and save the keypoints, so that training and
re-scoring never have to touch the videos again.

    python tools/extract_keypoints.py                  # every clip under clips/ (skips finished ones)
    python tools/extract_keypoints.py "clips/Room 1"   # only these folders (or files)
    python tools/extract_keypoints.py --force          # redo clips that are already extracted
    python tools/extract_keypoints.py --variants night lowq   # ALSO night / low-quality copies

--variants makes altered copies of every labelled clip on the fly (see video_variants.py) and saves
their keypoints as "<clip>#night" / "<clip>#lowq". No video files are written. Clips held out in
clips/holdout.txt, unlabelled clips, and clips a variant makes no sense for are skipped.

Safe to stop with Ctrl+C: finished clips are kept, and the next run carries on.

Output: keypoints/<folder>__<clip>.npz, one row per detected person per frame:
  frame (N,)  track_id (N,)  box (N,4) xyxy  kps (N,17,2)  kconf (N,17)
plus clip, fps, n_frames, width, height, model, imgsz, conf.
Settings match evaluate.py, so replaying the rules on these files gives the same decisions.
"""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

import video_variants as vv
from _paths import ROOT
from evaluate import label_for, load_label_file, rel
from main import CLIPS_DIR, VIDEO_EXTS, load_pose_model, open_video

KEYPOINTS_DIR = ROOT / "keypoints"


def npz_path(clip: str, folder: Path | None = None) -> Path:
    return (folder or KEYPOINTS_DIR) / (re.sub(r'[\\/:*?"<>|]', "__", clip) + ".npz")


def extract(path: Path, args, name: str | None = None, folder: Path | None = None,
            variant: str | None = None) -> int:
    """
    Extract one clip. Returns the number of frames read (0 = unreadable, nothing saved;
    -1 = this variant doesn't apply to the clip, nothing saved).
    name/folder: save under another clip name / keypoints folder (test_model.py uses this for test/).
    variant: alter every frame first (video_variants.py); saved as "<clip>#<variant>".
    """
    name = name or rel(path)
    if variant:
        name = f"{name}{vv.SEP}{variant}"
    alter = None
    model = load_pose_model(args.model)          # fresh model = fresh tracker per clip
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 240:
        fps = 30.0

    frames, ids, boxes, kps, kconf = [], [], [], [], []
    n, shape = 0, (0, 0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        shape = frame.shape[:2]
        if variant and n == 0:
            alter = vv.make(variant, name.split(vv.SEP)[0], frame)
            if alter is None:
                cap.release()
                return -1
        if alter:
            frame = alter(frame)
        r = model.track(frame, persist=True, verbose=False, imgsz=args.imgsz,
                        conf=args.conf, device=args.device)[0]
        if r.boxes is not None and r.boxes.id is not None and r.keypoints is not None:
            k = len(r.boxes.id)
            frames.append(np.full(k, n, np.int32))
            ids.append(r.boxes.id.cpu().numpy().astype(np.int32))
            boxes.append(r.boxes.xyxy.cpu().numpy().astype(np.float32))
            kps.append(r.keypoints.xy.cpu().numpy().astype(np.float32))
            kconf.append(r.keypoints.conf.cpu().numpy().astype(np.float32))
        n += 1
    cap.release()
    if n == 0:
        return 0

    def cat(parts, empty_shape, dtype):
        return np.concatenate(parts) if parts else np.zeros(empty_shape, dtype)

    out = npz_path(name, folder)
    tmp = out.with_suffix(".tmp")     # write then rename, so Ctrl+C can't leave a broken file
    with tmp.open("wb") as f:
        np.savez_compressed(
            f, clip=name, fps=fps, n_frames=n, height=shape[0], width=shape[1],
            model=args.model, imgsz=args.imgsz, conf=args.conf,
            frame=cat(frames, (0,), np.int32), track_id=cat(ids, (0,), np.int32),
            box=cat(boxes, (0, 4), np.float32), kps=cat(kps, (0, 17, 2), np.float32),
            kconf=cat(kconf, (0, 17), np.float32))
    os.replace(tmp, out)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="clip files or folders (default: all of clips/)")
    ap.add_argument("--model", default="yolo11m-pose.pt", help="pose model in models/; auto-downloads")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--device", default=None, help="'cpu', '0' for first GPU, or empty for auto")
    ap.add_argument("--force", action="store_true", help="redo clips that are already extracted")
    ap.add_argument("--variants", nargs="+", choices=vv.VARIANTS, default=[],
                    help="also extract altered copies of every labelled clip: night, lowq")
    args = ap.parse_args()

    videos: set[Path] = set()
    for root in [Path(p) for p in args.paths] or [CLIPS_DIR]:
        if root.is_dir():
            videos |= {p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS}
        elif root.is_file():
            videos.add(root)
        else:
            print(f"Not found: {root}")

    KEYPOINTS_DIR.mkdir(exist_ok=True)
    todo = [(v, None) for v in sorted(videos) if args.force or not npz_path(rel(v)).exists()]
    print(f"{len(todo)} clip(s) to extract, {len(videos) - len(todo)} already done.", flush=True)

    if args.variants:
        from dataset import is_held_out, load_holdout     # here, not at the top: dataset imports this file
        labels, holdout = load_label_file(), load_holdout()
        skipped = load_skipped()
        usable = [v for v in sorted(videos)
                  if label_for(rel(v), labels)[0] is not None and not is_held_out(rel(v), holdout)]
        extra = [(v, var) for var in args.variants for v in usable
                 if f"{rel(v)}{vv.SEP}{var}" not in skipped
                 and (args.force or not npz_path(f"{rel(v)}{vv.SEP}{var}").exists())]
        print(f"Variants {', '.join(args.variants)}: {len(usable)} labelled clips (not held out), "
              f"{len(extra)} copies to extract", flush=True)
        todo += extra

    # time left, by frames rather than clips (clips range from 1 s to over a minute)
    def frames_of(v):
        f = npz_path(rel(v))
        if f.exists():
            with np.load(f) as d:
                return int(d["n_frames"])
        return int(open_video(v).get(cv2.CAP_PROP_FRAME_COUNT)) or 100
    sizes = [frames_of(v) for v, _ in todo]
    total, done = sum(sizes), 0

    failed, n_skipped = [], 0
    t0 = time.perf_counter()
    for i, ((v, var), size) in enumerate(zip(todo, sizes), 1):
        n = extract(v, args, variant=var)
        name = rel(v) + (f"{vv.SEP}{var}" if var else "")
        if n == -1:
            add_skipped(name)
            n_skipped += 1
        elif not n:
            failed.append(name)
        done += size
        left = (time.perf_counter() - t0) / done * (total - done) / 60
        print(f"[{i}/{len(todo)}] {name}  "
              f"{'not needed (already night-time / already low resolution)' if n == -1 else f'{n} frames'}"
              f"  (~{left:.0f} min left)", flush=True)
    if n_skipped:
        print(f"{n_skipped} variant(s) not needed for their clip (listed in {SKIPPED_FILE.name}, not retried)")
    if failed:
        print(f"Could not read {len(failed)} clip(s): {failed}")


SKIPPED_FILE = KEYPOINTS_DIR / "variants_skipped.txt"     # variants that don't apply, so reruns skip them


def load_skipped() -> set[str]:
    return set(SKIPPED_FILE.read_text(encoding="utf-8").splitlines()) if SKIPPED_FILE.exists() else set()


def add_skipped(name: str) -> None:
    with SKIPPED_FILE.open("a", encoding="utf-8") as f:
        f.write(name + "\n")

if __name__ == "__main__":
    main()
