# Nail-detection

Virtual nail polish try-on. CS 415 final project.

The pipeline finds the hand with MediaPipe, cuts an upright crop around each
fingernail, segments the nail inside that crop, and repaints it in a chosen
color while keeping the original shading.

## Setup

Run every command from inside this folder.

### 1. Virtual environment

Python 3.12. MP3 and MP4 already use it, and MediaPipe 1.2.3 supports 3.9
through 3.14.

```
python3.12 -m venv .venv
source .venv/bin/activate
```

If `python3.12` is not found, check what you have with `ls /usr/local/bin/python3.*`
and `ls /opt/homebrew/bin/python3.*`, or use `python3.13` instead.

### 2. Packages

```
pip install --upgrade pip
pip install -r requirements.txt
```

Pinned versions:

| Package | Version | Why |
| --- | --- | --- |
| mediapipe | 1.2.3 | hand landmarks, released Nov 11 2026 |
| opencv-python | 5.1.0.95 | same as MP4 |
| numpy | 2.5.5 | same as MP4 |

If pip reports a conflict on numpy, delete the numpy line and let mediapipe
pick its own.

### 3. Hand landmark model

MediaPipe 1.x has no `mp.solutions` and does not ship a model inside the
package, so the Tasks API needs the model bundle on disk. Download it once,
into this folder. It is about 40 MB and is gitignored, so each person
downloads their own.

```
curl -L -o hand_landmarker.task \
  https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task
```

### 4. Check it works

```
python nail_landmarks.py
```

Two windows open and two files are written:

- `P1_boxes.png` — the frame with a green rotated box on each nail and a red
  dot at the fingertip landmark
- `P1_crops.png` — the extracted nail crops in a row

## Files

| File | What it does |
| --- | --- |
| `nail_landmarks.py` | hand landmarks, nail pose, oriented crop extraction |
| `tune_crop.py` | sweeps box size and position, writes a 3x3 grid to compare |
| `make_patches.py` | cuts nail and skin color patches from the clips into `patches/` |
| `nail_segment.py` | four segmentation methods inside the crop, compared side by side |
| `nail_recolor.py` | repaints the segmented nails, writes the before/after and swatches |
| `nail_live.py` | the live webcam demo |
| `make_eval.py` | picks the evaluation frames and the condition sheet |
| `evaluate.py` | scores every method against the labelled masks |
| `probe_detect.py` | diagnostic: which frames, confidences and paddings detect a hand |

## Constants in `nail_landmarks.py`

| Constant | Value | What it controls |
| --- | --- | --- |
| `SOURCE` | clip path | which video to read |
| `FRAME_COUNT` | 90 | how many frames to scan for a usable one |
| `NAIL_GAIN` | 1.50 | box size, as a multiple of the per-finger fraction of palm length |
| `NAIL_OFFSET` | -0.10 | how far the box center sits back from the fingertip landmark |
| `CONF` | 0.30 | MediaPipe detection threshold |
| `PAD_FRAC` | 0.25 | border added before detection |
| `CROP_W`, `CROP_H` | 64, 48 | output patch size; the sampled region keeps this aspect |

To retune size and position, run `python tune_crop.py`, pick the best tile,
and copy its two numbers into `NAIL_GAIN` and `NAIL_OFFSET`.

Err large on `NAIL_GAIN`. A mask can shrink inside the crop but can never grow
past it, so an over-sized box costs a little resolution while an under-sized
one loses the nail edge permanently.

## Segmentation

`python nail_segment.py` compares four methods on one frame and writes
`P2_masks.png`. Use `local`; the others are there for the comparison.

| Method | What it uses | Result |
| --- | --- | --- |
| `ratio` | nail histogram against pooled skin histogram | works on saturated polish, fails on muted |
| `gauss` | one Gaussian over pooled skin hue and saturation | same |
| `grab` | GrabCut from crop geometry, no color model | the reverse: good on muted, erratic on saturated |
| `local` | Gaussian over skin sampled from this frame's own hand | right region, but the boundary is a blob |
| `refine` | `local` seeds GrabCut, which snaps to the image's edges | the nail's actual outline |

`refine` is the one to use, and what `nail_recolor.py` calls. A color model
is reliable about the middle of a nail and vague about where it ends, so on
its own it yields a convex blob. GrabCut is the opposite: good at finding a
boundary, bad at knowing where to look. Seeding one with the other gives the
outline. The eroded color mask becomes certain foreground, a dilated copy
becomes the search region, and the crop border is background.

The seed prior (`PRIOR_AXES` 0.80) is deliberately tight. The refined mask is
allowed out to `PRIOR_OUT` 0.96, because by then the image edges are what
stop it.

Crops are 96x72 rather than 64x48. The nail is about 100 px across in a 720p
frame, so a 64-wide crop was throwing away boundary detail that the mask then
had to be upsampled from.

Every method is multiplied by an elliptical prior. The crop is sized to hold
the nail with margin, so its border is background by construction, and
without that prior the color methods label the background as nail.

### Why the pooled skin models fail

Measured over the patches, in OpenCV hue and saturation:

| Group | Hue | Saturation |
| --- | --- | --- |
| Taupe nail | 7.0 +- 1.2 | 98 +- 21 |
| Skin, that hand only | 11.6 +- 0.9 | 157 +- 14 |
| Skin, all four hands pooled | 10.1 +- 1.5 | 129 +- 25 |

Bhattacharyya overlap with pooled skin: red nail 0.05, purple 0.38, pink
0.39, taupe 0.39. Taupe against its own hand's skin: 0.12.

A taupe nail is nearly three standard deviations from its own hand's skin in
saturation and is easy to separate. Pooling skin across four people and four
lightings widens the model until that nail falls inside it. So the fix is not
more patches, it is a narrower model: `frame_skin_model` samples skin from
the middle phalanx of each finger in the current frame, using the landmarks,
and fits a Gaussian to that. It needs no training set and adapts to whoever
is in front of the camera.

## Recoloring

`python nail_recolor.py` writes `P3_recolor.png` (before and after),
`P3_colors.png` (six colors) and `P3_finishes.png` (matte, satin, gloss).

The nail is repainted in Lab, which separates lightness from color:

    L_out = L_target + (L_in - mean L over the mask) * gain
    a_out, b_out = the target color's a and b

The mean subtraction moves the nail to the target color's lightness; the
deviation term carries the original shading and the specular highlight into
the new color. Filling the mask with a flat BGR value instead looks like a
sticker, and everyone can tell.

The gain doubles as the finish. `GAIN_MATTE` 0.60 flattens the highlight,
`GAIN_SATIN` 1.10 is neutral, `GAIN_GLOSS` 1.45 exaggerates it.

The mask edge is blurred to a soft alpha over about 3 px before compositing.
A hard edge reads as cut and pasted; more than a few pixels and the color
bleeds onto the skin.

Masks are built in crop space and warped back to the frame with
`mask_to_frame`, the inverse of the crop matrix, so the color is composited
at full frame resolution rather than being resampled from the small patch.

## The live demo

```
python nail_live.py              webcam
python nail_live.py clip.mp4     a recorded clip, for testing
python nail_live.py clip.mp4 120 headless: 120 frames to live_test.mp4
```

Keys: `1`-`6` color, `m` finish, `t` method, `f` facing, `o` outline,
`space` pause, `r` record to demo.mp4, `q` quit. Colors are also clickable.

Four things in the loop are about time rather than accuracy, and each was
added to fix something visible:

| Problem | Fix |
| --- | --- |
| masks jitter frame to frame, and the jitter reads as flickering color | landmarks smoothed, each nail's mask averaged over 3 frames |
| fixed smoothing lags a moving hand, painting where the nail was | the smoothing weight rises with how far the hand moved |
| a stale mask no longer lines up after a fast movement | mask history is dropped when the hand moves more than 9 px |
| a missed detection makes the color pop off for one frame | the last position is held for up to 5 frames |
| the hand turns palm-up and the color floats in mid-air | nails are painted only when the back of the hand faces the camera |

The facing test takes the cross product of the two knuckle vectors, which is
the z component of the palm's normal, and reads its sign. Which sign means
which depends on left or right hand, and MediaPipe's handedness assumes a
mirrored image. So the webcam is flipped before anything else, which a
try-on app should do regardless. On an unmirrored recording the label can
come back inverted; press `f` if the polish lands on a palm.

Facing away is treated as a hard stop rather than a missed detection. Letting
the hold apply there leaves paint hanging in the air for five frames while
the hand turns.

### Speed

About 16 fps in a cloud container on a 720p clip, so a laptop with a 640x480
webcam should be comfortably faster. Measure it and put the number on a slide.

Two things got it there. `recolor` crops to the mask's bounding box before
converting to Lab, since converting a whole frame costs about 20 ms for a few
percent of its pixels. And `mask_to_frame` warps into the nail's own bounding
box rather than the whole frame, which was the single largest cost once there
were ten nails. Segmentation runs every other frame; the cached mask covers
the gap.

## Evaluation

```
python make_eval.py 50     frames into eval/frames, sheet at eval/conditions.csv
                           label them into eval/masks, same file names
python evaluate.py         writes eval/results.md and eval/results.csv
```

`make_eval.py` only keeps frames where a hand is detected with its nails
toward the camera, spreads them across all eight clips, and writes them at
the width the pipeline runs at, so a mask drawn on one lines up with what the
methods see.

Label into `eval/masks` with matching names: white for nail, black for
everything else, one file per frame. Roboflow's assisted polygon tool is the
quickest way, and because its model is unrelated to ours it does not bias the
comparison. Budget two to three hours. If that is too long, 30 frames is
enough as long as every condition still appears.

Fill in the blank columns of `eval/conditions.csv` — lighting, motion,
polish, pose — in whatever words you like. `evaluate.py` groups by whatever
it finds there, and the breakdown is the actual finding: one average hides
the fact that the colour methods win on saturated polish and lose on muted.

Reported per method: IoU, precision, recall, the share of frames it answered
at all, and milliseconds per frame. Precision and recall separate the two
failures that look alike in a single IoU number: polish on skin, and a
half-painted nail.

Coverage percentages are not accuracy. A mask over the whole crop scores
100% coverage and near-zero IoU. These numbers replace the ones quoted while
the methods were being built.

## If nothing is detected

`python probe_detect.py` prints a table of detections across frames,
confidence thresholds, paddings and resolutions.

The usual cause is framing. MediaPipe locates hands with a palm detector
trained on whole hands, so a hand that runs off the edge of the frame is
rejected outright, however clear the nails are. `pad_border` replicates the
edges to buy margin back, but the real fix is to shoot with the whole hand,
wrist included, inside the frame.

## Credit

- MediaPipe Hand Landmarker (Google) for the 21 hand landmarks
- OpenCV and NumPy
- Nail segmentation dataset: see the project document
