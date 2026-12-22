# Rudimentary fall detection

Plays videos from `clips/` in real time, runs a pose model on them while they play,
and alerts when someone falls.

## Run

```powershell
.venv\Scripts\activate
python src\main.py                    # every video in clips/
python src\main.py clips\myclip.mp4   # one video
python src\main.py test                # every video in a folder
python src\main.py --detector rules    # use the hand-written rules, not the trained classifier
python src\main.py --every-frame      # analyze every frame (may play in slow motion)
python src\main.py --model yolo11n-pose.pt   # smaller, ~2x faster, but often misses people lying down
```

Each clip opens paused on its first frame. Keys: `SPACE` play/pause, `r` restart,
`n` next clip, `q`/`ESC` quit. Add `--autoplay` to start playing immediately.

When a fall is confirmed: the banner turns red, `[ALERT] ...` is printed in the terminal,
and Windows plays an alert sound.

## Project layout

```
src/      the fall detector: main.py (player), classifier.py (the trained fall classifier)
          and detector.py (the hand-written rules)
tools/    command-line tools for labelling, measuring and training
models/   the YOLO pose models and fall_classifier.pt (new YOLO models download here)
clips/    videos, labels.csv and fall_times.csv
results/  scores from the tools
```

| Tool | What it does |
|---|---|
| `src/server.py` | The fall detector as a local server for a browser dashboard (carebot-demo): frames in, people and fall scores out |
| `tools/label.py` | Label clips as fall / no fall |
| `tools/evaluate.py` | Score the detector on the labelled clips |
| `tools/extract_keypoints.py` | Save every clip's keypoints to `keypoints/`, once, for training |
| `tools/mark_falls.py` | Mark when each fall happens |
| `tools/dataset.py` | Build training examples; run directly, it scores the rules on the saved keypoints |
| `tools/train.py` | Train the fall classifier and compare it with the rules |
| `tools/test_model.py` | Score the saved classifier on held-out clips (`clips/holdout.txt`) |
| `tools/video_variants.py` | Night-time and low-quality copies of clips, used by `extract_keypoints.py --variants` |

Run everything from the project folder; add `--help` to any of them for its options.

## How it works

Falls are decided by one of two detectors, both working from the same body keypoints:

- **The trained classifier** (`classifier.py`, the default in `main.py`): a small neural network that
  scores the last 2 seconds of each person's movement, 5 times a second. It alerts when two scores
  in a row are 50% or higher. The score is shown above each person. See `TRAINING.md`.
- **The hand-written rules** (`detector.py`, `--detector rules`), described in steps 3 and 4 below.
  `tools/evaluate.py` still scores only these.

```
video frame ─► YOLO11-pose ─► tracker ─► per-person signals ─► state machine ─► alert
               (17 keypoints   (stable     (torso tilt, box      (UPRIGHT →
                per person)     IDs)        shape, drop speed)     FALLING → FALLEN)
```

1. **Pose estimation** (`ultralytics` YOLO11m-pose, pretrained on COCO): finds each person
   and their 17 body keypoints. We don't train anything; we reuse a general model.
   The model was trained mostly on upright people, so it is least sure about people lying
   down, which is exactly the moment we care about. That's why we use the medium model (`m`)
   rather than the nano one: on these clips it found lying people ~90% of the time vs ~47%.
2. **Tracking** (BoT-SORT, Ultralytics' default tracker, an extension of ByteTrack): matches detections across frames
   so each person keeps the same ID. We need that because a fall is about *change over time*.
   The detection cutoff is deliberately low (`--conf 0.1`): the tracker uses weak detections
   only to *continue* existing tracks (new tracks still need 0.25), which keeps it following
   someone mid-fall, when the model's confidence dips.
   If a track is still lost and comes back with a new ID, `detector.py` hands the old history
   to the new ID when it appears near where the old one vanished (simple *re-identification*).
3. **Signals** (`detector.py`):
   - *Torso tilt*: angle of the hips→shoulders line from vertical (0° upright, 90° flat).
     If shoulders or hips aren't visible, head→hips, shoulders→ankles or hips→ankles stand in.
   - *Box aspect ratio*: a fallback when no body axis is visible.
   - *Descent speed*: how fast the hips move down, in body-heights per second
     (normalized so it works whether the person is near or far from the camera).
   - *Tilt rate*: torso tilt growing by 45°+ within 1 s. Catches falls seen from low camera
     angles, where the hips barely move down the image.
   - *Height collapse*: the box getting 45%+ shorter within 1 s. Catches falls seen from
     high cameras, where falling away from the camera moves the hips *up* the image.
4. **State machine**: sudden change (fast drop, fast tilt *or* height collapse) → `FALLING`;
   then any of these → `FALLEN` (alert):
   - lying for 0.5 s (tilted past 55°, a wide box, or under 55% of standing height and
     tilted past 35°, which is how a lying body looks from above);
   - barely moving for 1.5 s (catches people lying behind furniture, whose keypoints are wrong);
   - vanishing for 1 s while low (hidden or too dark to detect).

   Lying down slowly (going to bed) doesn't alert. The rules favour catching falls over
   avoiding false alarms: sitting down fast and staying still can alert.

### Real-time playback

Inference runs at 960 px by default (`--imgsz`): it keeps small and half-hidden people that
640 px loses, at roughly 60 ms per frame on the RTX 3050 laptop GPU (about 40 ms at 640),
while a 30 fps video needs a new frame every 33 ms.
The model is warmed up before playback starts (the first GPU inference is slow).
Instead of slowing the video down, `main.py` checks a wall clock, works out which frame
*should* be on screen, and skips the ones it can't keep up with (`dropped=` in the HUD).
That's how a live camera behaves too. The detector uses *video* timestamps, so speed
calculations stay correct even when frames are skipped.

## Measuring (evaluate.py)

```powershell
python tools\evaluate.py                       # every clip under clips/, no window, every frame
python tools\evaluate.py "clips\Room 1"        # one folder
python tools\evaluate.py --resume              # skip finished clips, re-score them with current labels
```

Labels come from `clips/labels.csv` (`path,fall` with paths relative to `clips/`, e.g.
`Room 2/video (1).avi,1`), or else from CAUCAFall file names (`Fall*` = fall;
`Hop`/`Kneel`/`Pickupobject`/`SitDown`/`Walk` = no fall). Other clips run but aren't scored.
Fill in `labels.csv` with `python tools\label.py`: it loops each unlabelled clip and saves your
keypress (`1` fall, `0` no fall, `s` skip, `b` back, `q` quit) immediately.
It prints recall/precision per folder and lists missed falls by how far the detector got
(`NONE` = no person found, `UPRIGHT` = no sudden change seen, `FALLING` = never lying long
enough). `results/summary.csv` has one row per clip; `results/frames/<clip>.csv` has the
per-frame signals (tilt, speed, box shape, keypoint confidences) for digging into a miss.

The Le2i clips (Rooms 2–4) are uncompressed AVIs, which crash OpenCV's FFmpeg reader;
`open_video()` in `main.py` reads those through Windows Media Foundation instead.

## Tuning

All thresholds are at the top of `detector.py`. Labels on screen show `tilt` and `v`
(descent speed), which help you see why something did or didn't trigger.

## Speeding up with your GPU (optional)

`pip install -r requirements.txt` gives CPU-only PyTorch. To switch to the GPU build
(CUDA 13.0, needs an NVIDIA driver that supports CUDA 13 or newer; check with `nvidia-smi`):

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 --force-reinstall --no-deps
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

Ultralytics uses the GPU automatically once it's available. Force a device with
`--device cpu` or `--device 0`. On the RTX 3050 laptop GPU at 640 px: ~36 fps with the medium model (~59 fps with `yolo11n-pose.pt`, vs ~5 fps for that one on CPU).

## Known limitations (it's rudimentary!)

- Hand-written rules, not a learned model; expect false positives (e.g. bending/crawling,
  lying on the floor to exercise) and misses (falls toward/away from the camera, where the
  torso stays "vertical" in 2D).
- Occlusion and people partially out of frame make keypoints unreliable.
- Small, low-resolution people are basically invisible to the model once they're on the
  ground (e.g. `elderly_couple_1.mp4`: 640x360 fisheye, the person is a few pixels tall).
- Bending over quickly (e.g. to tie a shoe) can look like a fast tilt.
- Next steps: a small classifier (LSTM/1D-CNN) on keypoint sequences, trained on a fall
  dataset such as UR Fall or Le2i.


## Sources of falling clips

- CAUCAFall (2022) https://www.kaggle.com/datasets/tuyenldvn/caucafall
- UR Fall Detection (2014) https://fenix.ur.edu.pl/mkepski/ds/uf.html
- Le2i Fall Dataset (2012) https://www.kaggle.com/datasets/tuyenldvn/falldataset-imvia
- MCFD (2010) https://www.iro.umontreal.ca/~labimage/Dataset/
- Ekram Alam https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos
 - Ivan Ursul https://doi.org/10.6084/m9.figshare.28596332
 - Harvard Dataverse https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/75QPKK

## Carrying on from project initialisation

*This section will explain what the steps are following the initialisation of the project. So by 11/12/2026 the project has been created in a rudimentary fashion - to carry on we need to entail the following steps*

### *Measuring*

Label each clip with whether they include someone falling over or not. Run the pipeline on the list of clips and score how well it does against each clip and also note what the situation was for fall to not be detected.

### *Help the model see people better*

When the model is unable to classify, we can help it see better by optimising the pipeline to keep their ID through a fall, zooming in on smaller people (like elderly or children). Add a smoothing technique to the keypoints so that a small jitter of the shoulder does not cause a false flag. Finally, you can also fine-tune the pose model on images of people lying or fallen. It's weak spot is exactly those fallen poses anyway. This needs hundreds of labelled images which you can also choose to augment if necessary.

### More *things*

"Still on the ground" check can be beneficial. When a fall has happened, we can also choose to see if they are down for 10-30s more when they go down. This can point to something more serious.

### Zones

Zones are relevant - marking areas like a bed or sofa where lying down is normal is beneficial.

### Testing Round 1 (Base Model)

![alt text](image.png)