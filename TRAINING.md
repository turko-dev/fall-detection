# Training the fall classifier

How to pick this up again. Written on 16 December 2026.

## Where things stand

- [x] Training scripts written and given a quick test on a few clips
- [x] Keypoints extracted from all 252 clips
- [x] Fall times checked
- [x] First model trained (17 December 2026)
- [x] Classifier added to `src/main.py`
- [ ] Tested on new clips
- [ ] Classifier added to `tools/evaluate.py`

Scores on 251 clips, each judged by a model that never saw that person or room:

| | Falls caught | False alarms |
|---|---|---|
| Rules only | 158 of 167 (94.6%) | 30 of 84 |
| **Classifier only** | **164 of 167 (98.2%)** | **12 of 84** |
| Either one alerts | 164 of 167 (98.2%) | 32 of 84 |

So `src/main.py` uses the classifier on its own.

## The idea

YOLO-pose stays as it is and keeps finding people's body points (keypoints). We train a small
second model that looks at 2 seconds of one person's movement and answers "fall or not?".

```
clips ─► extract_keypoints.py ─► mark_falls.py ─► train.py ─► models/fall_classifier.pt
         (once, ~1 hour)         (by hand)        (repeat as often as you like)
```

## Steps

Run everything from the project folder, with the environment active:

```powershell
.venv\Scripts\activate
```

### 1. Finish extracting keypoints

```powershell
python tools\extract_keypoints.py
```

It skips clips that are already done, so run it again if it was interrupted. When everything is
finished it prints `0 clip(s) to extract`. The results go into `keypoints/`.

#### Night-time and low-quality copies (optional)

```powershell
python tools\extract_keypoints.py --variants night lowq
```

This makes altered copies of every labelled clip while extracting, and saves only their keypoints
as `<clip>#night` and `<clip>#lowq`. No video files are written. The settings are in
`tools/video_variants.py`.

- **night**: half the copies look like an infrared camera (grey, grainy), half like a dim lamp-lit
  room. Skipped for clips that are night-time already: the Nighttime folder, grey video, or very dark video.
- **lowq**: shrunk and JPEG-compressed, like a cheaper camera. Skipped for clips 240 px tall (Rooms 2–4).

Clips held out in `holdout.txt` get no copies. A copy takes its label, fall time and fold from its
original, so you don't label or mark anything twice, and a copy is never tested by a model that
trained on its original.

`train.py` uses the copies automatically, but its main scores are still for the real clips only. The
copies get their own lines at the end. To train without them, add `--no-variants`.

It takes several hours (about 245,000 frames), and like normal extraction you can stop and restart
it. `keypoints/variants_skipped.txt` lists copies that didn't apply, so they aren't retried.

### 2. See how the rules do on every clip

```powershell
python tools\dataset.py
```

This replays the rules on the saved keypoints, without opening the videos. Two things to keep:

- the recall and precision, which are **the numbers the classifier has to beat**
- the `Missed:` list, which you need in step 3

### 3. Mark when each fall happens

```powershell
python tools\mark_falls.py
```

A fall clip is mostly ordinary walking, so the model needs to know which moment is the fall. Mark
the **impact**: the first frame where the body hits the floor. Each clip loops around a suggested
time, shown by a yellow mark.

| Key | Action |
|---|---|
| `Enter` | The suggestion is right |
| `f` | The frame on screen is the impact: use that instead |
| `a` / `d` | Back / forward one frame (`A` / `D`: one second) |
| `Space` | Pause / play |
| `w` | Loop the whole clip, or only the part around the mark |
| `x` | There is no fall in this clip |
| `s` / `b` / `q` | Skip / previous clip / quit |

Every answer is saved straight away to `clips/fall_times.csv`, so you can stop at any time.

**Start with the clips from the `Missed:` list.** You can pass them by name:

```powershell
python tools\mark_falls.py "clips\Room 3\Fall (31).avi" "clips\Room 4\Fall (17).avi"
```

They matter most. For falls the rules catch, training can use the suggested time. For falls the
rules miss, the suggestion is only a rough guess, so training ignores them until you mark them.
Without them, the model mostly learns falls you can already detect.

This step is optional for a first try: step 4 also runs with no checked times.

### 4. Train

```powershell
python tools\train.py
```

It prints the scores and saves two files:

- `models/fall_classifier.pt`: the trained model
- `results/classifier_cv.csv`: the score for every clip

Add `--checked-only` to learn falls only from the times you checked yourself.

### 5. Read the scores

`train.py` compares three options on the same clips: **rules only**, **classifier only**, and
**either one alerts**. Catching falls matters more than avoiding false alarms here, so look at
recall first.

Also check:

- **Missed by rules, caught by classifier**: what training adds. If this is empty, the classifier
  isn't helping yet.
- **Missed by both**: the clips to look at next.
- **First alert over 1 s before the fall**: should be close to 0. A high number means the model is
  reacting to something other than the fall.

The table of other thresholds is for information only. Picking the best row would make the score
look better than it really is.

### 6. Test on clips it never trained on

`train.py`'s scores already come from models that never saw that room or person. For a final check
of the saved model itself, keep a test set back:

1. Put the clips in their own folder in `clips/`, then label them and extract keypoints as usual.
   Fall times are optional. They're only used to spot alerts that came too early.
2. Add the folder to `clips/holdout.txt`, one folder, clip or pattern per line (`Room 9`, `ADL/SBJ_01_*`, or
   `Room 9/03.mp4`). `train.py` then leaves those clips out completely.
3. Train, then run:

```powershell
python tools\test_model.py
python tools\test_model.py --model models\fall_classifier_v1.pt   # compare with an older model
```

The per-clip scores go to `results/test_scores.csv`. Don't keep adjusting things until this score
improves: once you tune to the test set, it stops being a fair test.

### 7. Use the model

`src/main.py` loads `models/fall_classifier.pt` automatically, so a newly trained model is used the next
time you start it. To try it on new videos, put them in `test/`, not `clips/`, so they never end up
in the training data:

```powershell
python src\main.py test
```

`tools/evaluate.py` can't use the classifier yet. It still scores only the rules.

## Good to know

- **How the score is kept honest.** The clips are split into 6 groups by person (Room 1 and
  Nighttime) or by room (the rest). Each group is scored by a model that never saw it. The saved
  model is then trained on everything.
- **The rules have a small advantage.** They were tuned by hand on some of these same clips, so
  their score is a bit flattering.
- **The real test is new footage.** Keep a dataset that is never used for training or tuning, such
  as UR Fall or MCFD (links in the README), and only score on it.
- **There isn't much data:** 171 fall clips and 80 without a fall. More clips will probably help
  more than a bigger model, especially clips without a fall from Rooms 2 and 4.
- **If you add clips:** label them, then repeat steps 1, 3 and 4. A new folder also has to be added
  to `FOLDS` in `tools/train.py`, which stops with a message if you forget.
- **If you change the pose model or `--imgsz`:** redo the extraction with `--force`.
- **If you rename clips:** the saved keypoints and `fall_times.csv` use the old names. Delete the old
  files from `keypoints/`, then extract
  and mark those clips again.
- **Settings** are at the top of `tools/train.py` (training), `tools/dataset.py` (which moments count
  as a fall) and `src/classifier.py` (the network and window length; train again if you change these).
