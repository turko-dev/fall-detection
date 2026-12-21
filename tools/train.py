"""
Train a small neural network to recognise falls from keypoint movement.

    python tools/train.py                    # cross-validate, print the score, save models/fall_classifier.pt
    python tools/train.py --checked-only     # learn falls only from times checked in mark_falls.py

Needs keypoints (extract_keypoints.py). Fall times come from clips/fall_times.csv; falls without
a checked time use the suggested time, but only if the rules caught that fall. Falls the rules
missed have no reliable suggestion, so they teach nothing until you mark them.

How it is scored: the clips are split into FOLDS by person / room. Each fold is scored by a
model that never saw that person or room, so every clip gets an honest prediction. The final
model that gets saved is then trained on everything, EXCEPT the clips listed in clips/holdout.txt:
those are kept back for a final test with tools/test_model.py.
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np
import torch
from torch import nn

import dataset as ds
from _paths import ROOT
from classifier import MODEL_FILE, FallNet

PREDICTIONS_FILE = ROOT / "results" / "classifier_cv.csv"

# CAUCAFall people (S1..S10) and Le2i rooms. A fold is held out as a whole.
FOLDS = [["Room 2"], ["Room 3"], ["Room 4", "Misc"], ["Room 5"],
         ["Room 6", "Room 7"],  # same room, different people: keep together so neither leaks into the other
         ["Room 8"],
         ["S1", "S2", "S3"], ["S4", "S5", "S6"], ["S7", "S8", "S9", "S10"],
         # SBJ_nn dataset (clips/ADL): one group per person, but people filmed in the same location
         # share a fold, for the same reason as Rooms 6 and 7
         ["SBJ_06", "SBJ_19", "SBJ_20", "SBJ_23", "SBJ_24", "SBJ_25", "SBJ_26", "SBJ_27", "SBJ_28", "SBJ_29"],  # LOC1
         ["SBJ_04", "SBJ_05", "SBJ_13", "SBJ_14"],                                                          # LOC2
         ["SBJ_01", "SBJ_07", "SBJ_08", "SBJ_09", "SBJ_10"],                                                # LOC3
         ["SBJ_02", "SBJ_03"]]                                                                              # LOC4, LOC5

THRESHOLD = 0.5        # fixed up front, NOT tuned on the scores below
CONFIRM = 2            # this many windows in a row must be above it (0.2 s apart)
EPOCHS, BATCHES, BATCH_SIZE, LR = 25, 60, 128, 2e-3
SEEDS = 3              # average several networks: steadier than one

# augmentations against learning the room instead of the movement (see augment())
FAKE_START_P = 0.3     # share of windows given a fake "person appears k frames in" start
MIN_VISIBLE_AUG = 0.4  # ...always leaving at least this share visible (real windows need 0.3)
SQUASH_P = 0.5         # share of windows squashed vertically, by 0.6x..1.0x

# left/right keypoint swap for mirroring
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def augment(x: torch.Tensor) -> torch.Tensor:
    """
    Random mirrored / scaled / rotated / sped-up / noisy / partly hidden copies of a batch.
    The last three steps stop the model learning WHERE a clip was filmed instead of the movement:
    fake clip starts (short clips), squashed poses (camera height), confidence changes (picture quality).
    """
    b, _, t = x.shape
    dev = x.device
    r = lambda lo, hi, *s: torch.rand(*s, device=dev) * (hi - lo) + lo
    steps = torch.arange(t, device=dev)
    take = lambda x, i: x.gather(2, i.unsqueeze(1).expand_as(x))
    # speed 0.8x..1.25x: resample around the window's end
    pos = (t - 1) + (steps - (t - 1)) * r(0.8, 1.25, b, 1)
    pos = pos.clamp(0, t - 1)
    i0 = pos.floor().long().clamp(max=t - 2)
    w = (pos - i0).unsqueeze(1)
    x = take(x, i0) * (1 - w) + take(x, i0 + 1) * w

    # fake clip start: in some windows the person "only appears" k frames in, held still before that
    # and marked not visible, exactly as a real clip start looks. Short clips (like the 2 s SBJ ones)
    # always look like this, so it must not be a clue for "no fall".
    k = torch.randint(1, int(t * (1 - MIN_VISIBLE_AUG)) + 1, (b, 1), device=dev)
    k = torch.where(torch.rand(b, 1, device=dev) < FAKE_START_P, k, torch.zeros_like(k))
    x = take(x, torch.maximum(steps.expand(b, t), k))
    x[:, 55] *= (steps >= k).float()

    kp = x[:, :34].reshape(b, 17, 2, t)
    conf, box, vis = x[:, 34:51], x[:, 51:55], x[:, 55:]
    flip = torch.rand(b, device=dev) < 0.5
    sign = torch.where(flip, -1.0, 1.0)
    kp = torch.where(flip[:, None, None, None], kp[:, FLIP], kp)
    conf = torch.where(flip[:, None, None], conf[:, FLIP], conf)
    kx, ky = kp[:, :, 0] * sign[:, None, None], kp[:, :, 1]
    bx, by = box[:, 0:1] * sign[:, None, None], box[:, 1:2]
    # squash vertically, like a camera mounted higher up looking down (side-on vs ceiling corner)
    q = torch.where(torch.rand(b, 1, 1, device=dev) < SQUASH_P, r(0.6, 1.0, b, 1, 1), torch.ones(b, 1, 1, device=dev))
    ky, by = ky * q, by * q
    box = torch.cat([box[:, :3], box[:, 3:4] * q], 1)
    # picture quality: dark / blurry video gives lower keypoint confidences everywhere
    conf = (conf * r(0.7, 1.1, b, 1, 1) + torch.randn_like(conf) * 0.05).clamp(0, 1)
    # small camera roll
    a = torch.deg2rad(r(-10, 10, b, 1, 1))
    c, s = torch.cos(a), torch.sin(a)
    kx, ky = kx * c - ky * s, kx * s + ky * c
    bx, by = bx * c - by * s, bx * s + by * c
    z = r(0.85, 1.15, b, 1, 1)
    kp = torch.stack([kx, ky], 2) * z.unsqueeze(1)
    kp = kp + torch.randn_like(kp) * 0.015
    box = torch.cat([bx, by, box[:, 2:]], 1) * z
    # hide random keypoints for the whole window (furniture, frame edge)
    hide = torch.rand(b, 17, 1, device=dev) < r(0, 0.3, b, 1, 1)
    conf = torch.where(hide, conf * 0.1, conf)
    kp = torch.where(hide.unsqueeze(2), kp + torch.randn(b, 17, 2, 1, device=dev) * 0.2, kp)
    return torch.cat([kp.reshape(b, 34, t), conf, box, vis], 1)


def build(clips, checked_only: bool):
    """Per clip: windows of every person, and training labels (1 fall / 0 not / -1 don't use)."""
    times = ds.load_fall_times()
    data, n_checked, n_suggested, untimed = [], 0, 0, []
    suggested = {}                  # original clip -> suggested time, reused by its night/lowq copies
    for c in sorted(clips, key=lambda c: (c.variant != "", c.name)):     # originals first
        alerts = ds.replay_rules(c)
        impact = None
        if c.label == 1:
            if c.base in times:     # copies use their original's fall time: same video, same moment
                impact = times[c.base]
                n_checked += not c.variant
            elif c.variant:
                impact = suggested.get(c.base)
            elif alerts and not checked_only:
                impact = suggested[c.base] = ds.suggest_fall_time(c, alerts)
                n_suggested += impact is not None
            if impact is None and not c.variant:
                untimed.append(c.name)
        people = [(p, *ds.windows(p)) for p in ds.persons(c)]
        people = [q for q in people if len(q[1])]
        # the faller: whoever was seen most in the 2 s around the impact
        faller = None
        if impact is not None and people:
            faller = max(range(len(people)), key=lambda i: float(
                people[i][0].visible[np.abs(people[i][0].t - impact) <= 1.0].sum()))
        tracks = []
        for i, (_, ends, x) in enumerate(people):
            y = np.full(len(ends), -1)
            if c.label == 0:
                y[:] = 0
            elif impact is not None:
                y[ends <= impact - ds.NEG_BEFORE] = 0
                if i == faller:
                    y[(ends >= impact + ds.POS_FROM) & (ends <= impact + ds.POS_TO)] = 1
            tracks.append((ends, x, y))
        data.append(dict(name=c.name, label=c.label, group=ds.group_of(c.name), impact=impact,
                         rules=int(bool(alerts)), tracks=tracks, variant=c.variant))
    print(f"Fall times: {n_checked} checked by you, {n_suggested} suggested, {len(untimed)} without "
          f"(not used as fall examples)")
    return data


def fit(train, seed: int, device) -> FallNet:
    torch.manual_seed(seed)
    X, y, w = [], [], []
    for d in train:
        for _, x, lab in d["tracks"]:
            for v in (0, 1):
                m = lab == v
                if m.any():
                    X.append(x[m]); y.append(np.full(m.sum(), v)); w.append(np.full(m.sum(), m.sum() ** -0.5))
    X = torch.from_numpy(np.concatenate(X)).to(device)
    y = torch.from_numpy(np.concatenate(y)).float().to(device)
    w = torch.from_numpy(np.concatenate(w)).float().to(device)
    # half of every batch is falls; within each half, long clips don't drown out short ones
    w = torch.where(y == 1, w / w[y == 1].sum(), w / w[y == 0].sum())

    net = FallNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * BATCHES)
    loss_fn = nn.BCEWithLogitsLoss()
    net.train()
    for _ in range(EPOCHS * BATCHES):
        i = torch.multinomial(w, BATCH_SIZE, replacement=True)
        loss = loss_fn(net(augment(X[i])), y[i] * 0.95 + 0.025)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


@torch.no_grad()
def predict(nets, x: np.ndarray, device) -> np.ndarray:
    x = torch.from_numpy(x).to(device)
    return torch.stack([torch.sigmoid(n(x)) for n in nets]).mean(0).cpu().numpy()


def clip_score(nets, d, device) -> tuple[float, float | None]:
    """(highest score held for CONFIRM windows in a row, time it first passed THRESHOLD)."""
    best, when = 0.0, None
    for ends, x, _ in d["tracks"]:
        p = predict(nets, x, device)
        if len(p) < CONFIRM:
            continue
        held = np.lib.stride_tricks.sliding_window_view(p, CONFIRM).min(1)
        best = max(best, float(held.max()))
        hit = np.flatnonzero(held >= THRESHOLD)
        if len(hit):
            t = float(ends[hit[0] + CONFIRM - 1])
            when = t if when is None else min(when, t)
    return best, when


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checked-only", action="store_true",
                    help="don't use suggested fall times, only the ones in fall_times.csv")
    ap.add_argument("--no-variants", action="store_true",
                    help="ignore the night / low-quality copies (extract_keypoints.py --variants)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)

    holdout = ds.load_holdout()
    clips = [c for c in ds.load_clips(variants=not args.no_variants) if c.label is not None]
    if held := [c for c in clips if ds.is_held_out(c.name, holdout)]:
        clips = [c for c in clips if not ds.is_held_out(c.name, holdout)]
        print(f"Held out for test_model.py (never trained on): {len(held)} clips from {', '.join(holdout)}")
    originals = [c for c in clips if not c.variant]
    print(f"{len(originals)} labelled clips ({sum(c.label for c in originals)} falls)")
    for v in sorted({c.variant for c in clips} - {""}):
        cs = [c for c in clips if c.variant == v]
        print(f"  + {len(cs)} {v} copies ({sum(c.label for c in cs)} falls); a copy is always in its original's fold")
    data = build(clips, args.checked_only)
    labs = np.concatenate([y for d in data for _, _, y in d["tracks"]])
    print(f"Training windows: {(labs == 1).sum()} fall, {(labs == 0).sum()} not fall, "
          f"{(labs == -1).sum()} ambiguous (unused)")
    print(f"Model size: {sum(p.numel() for p in FallNet().parameters()):,} parameters\n")
    known = {g for f in FOLDS for g in f}
    if extra := {d["group"] for d in data} - known:
        raise SystemExit(f"Add these folders/people to FOLDS in train.py first: {sorted(extra)}")

    t0 = time.perf_counter()
    for k, fold in enumerate(FOLDS, 1):
        test = [d for d in data if d["group"] in fold]
        train = [d for d in data if d["group"] not in fold]
        if not test:
            continue
        nets = [fit(train, s, device) for s in range(SEEDS)]
        for d in test:
            d["score"], d["when"] = clip_score(nets, d, device)
            d["clf"] = int(d["score"] >= THRESHOLD)
        print(f"fold {k}/{len(FOLDS)}  held out {', '.join(fold):<18} "
              f"{ds.score([(d['label'], d['clf']) for d in test if not d['variant']])}", flush=True)

    copies = [d for d in data if d["variant"]]
    everything, data = data, [d for d in data if not d["variant"]]     # the scores below: real clips only
    print(f"\nAll {len(data)} clips, each scored by a model that never saw that person/room "
          f"({time.perf_counter() - t0:.0f}s)")
    either = [(d["label"], d["clf"] | d["rules"]) for d in data]
    print("  rules only        ", ds.score([(d["label"], d["rules"]) for d in data]))
    print("  classifier only   ", ds.score([(d["label"], d["clf"]) for d in data]))
    print("  either one alerts ", ds.score(either))
    print("  (The rules were tuned by hand on some of these clips, so their score is a bit flattering.)")
    early = [d["name"] for d in data if d["when"] is not None and d["impact"] is not None
             and d["when"] < d["impact"] - 1.0]
    print(f"\nCaught falls where the classifier's first alert came over 1 s BEFORE the fall "
          f"(right answer, wrong reason): {len(early)}")
    print("\nClassifier only, at other thresholds (for information; picking the best is cheating):")
    for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        print(f"  {th:.1f}  {ds.score([(d['label'], int(d['score'] >= th)) for d in data])}")
    for title, want in (("Missed by both", lambda d: d["label"] == 1 and not d["clf"] and not d["rules"]),
                        ("Missed by rules, caught by classifier", lambda d: d["label"] == 1 and d["clf"] and not d["rules"]),
                        ("Missed by classifier, caught by rules", lambda d: d["label"] == 1 and not d["clf"] and d["rules"]),
                        ("Classifier false alarms", lambda d: d["label"] == 0 and d["clf"])):
        names = [d["name"] for d in data if want(d)]
        print(f"\n{title} ({len(names)}): {', '.join(names) or 'none'}")
    for v in sorted({d["variant"] for d in copies}):
        cs = [d for d in copies if d["variant"] == v]
        print(f"\n{v} copies, classifier: {ds.score([(d['label'], d['clf']) for d in cs])}")
        print(f"{v} copies, rules:      {ds.score([(d['label'], d['rules']) for d in cs])}")
        missed = [d["name"] for d in cs if d["label"] == 1 and not d["clf"]]
        print(f"  missed ({len(missed)}): {', '.join(missed[:15]) or 'none'}{' ...' if len(missed) > 15 else ''}")

    PREDICTIONS_FILE.parent.mkdir(exist_ok=True)
    with PREDICTIONS_FILE.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip", "label", "rules", "classifier", "score", "first_alert_s", "fall_time_used"])
        for d in everything:
            w.writerow([d["name"], d["label"], d["rules"], d["clf"], f"{d['score']:.3f}",
                        "" if d["when"] is None else f"{d['when']:.2f}",
                        "" if d["impact"] is None else f"{d['impact']:.2f}"])

    nets = [fit(everything, s, device) for s in range(SEEDS)]
    MODEL_FILE.parent.mkdir(exist_ok=True)
    torch.save({"nets": [n.cpu().state_dict() for n in nets], "threshold": THRESHOLD, "confirm": CONFIRM,
                "window": ds.WINDOW, "grid_fps": ds.GRID_FPS, "channels": ds.N_CHANNELS}, MODEL_FILE)
    print(f"\nFinal model, trained on every clip: {MODEL_FILE}.  Per-clip scores: {PREDICTIONS_FILE}")


if __name__ == "__main__":
    main()
