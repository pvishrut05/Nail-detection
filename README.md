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
| `label_nails.py` | paints the ground-truth masks |
| `make_crops.py` | turns labelled frames into training crops, split by clip |
| `make_dataset_crops.py` | turns a public nail dataset into crops in the same framing |
| `train_unet.py` | trains the small U-Net, writes nail_unet.pt |
| `make_eval.py` | picks the evaluation frames and the condition sheet |
| `evaluate.py` | scores every method against the labelled masks |
| `tune_cut.py` | sweeps the network's probability cut against the held-out labels |
| `check_masks.py` | draws the network's masks over the labels on the held-out people |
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
| `CROP_W`, `CROP_H` | 96, 72 | output patch size; the sampled region keeps this aspect |

To retune size and position, run `python tune_crop.py`, pick the best tile,
and copy its two numbers into `NAIL_GAIN` and `NAIL_OFFSET`.

Err large on `NAIL_GAIN`. A mask can shrink inside the crop but can never grow
past it, so an over-sized box costs a little resolution while an under-sized
one loses the nail edge permanently.

## Segmentation

`python nail_segment.py` compares the classical methods on one frame and
writes `P2_masks.png`. Use `unet`; the others are the comparison it is
measured against.

| Method | What it uses | Result |
| --- | --- | --- |
| `ratio` | nail histogram against pooled skin histogram | works on saturated polish, fails on muted |
| `gauss` | one Gaussian over pooled skin hue and saturation | same |
| `grab` | GrabCut from crop geometry, no color model | the reverse: good on muted, erratic on saturated |
| `local` | Gaussian over skin sampled from this frame's own hand | right region, but the boundary is a blob |
| `refine` | `local` seeds GrabCut, which snaps to the image's edges | the nail's actual outline |
| `unet` | a small network trained on the hand-drawn masks | the one to use; 0.669 held-out IoU against 0.411 for `refine` |

`refine` is the best of the classical methods, and the baseline `unet` has to
beat. It is what `nail_recolor.py` falls back to when there are no weights. A color model
is reliable about the middle of a nail and vague about where it ends, so on
its own it yields a convex blob. GrabCut is the opposite: good at finding a
boundary, bad at knowing where to look. Seeding one with the other gives the
outline. The eroded color mask becomes certain foreground, a dilated copy
becomes the search region, and the crop border is background.

The seed prior (`PRIOR_AXES` 0.80) is deliberately tight. The refined mask is
allowed out to `PRIOR_OUT` 0.96, because by then the image edges are what
stop it.

Crops are 96x72, raised from 64x48. The nail is about 100 px across in a 720p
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

## The trained method

The classical methods reach a ceiling at the cuticle: nail and skin differ by
a weak gradient there, and a color model has nothing else to go on. A network
sees shape and texture too.

```
pip install torch

# 1. pretrain on a public dataset, keeping only the unpolished nails:
#    variety we cannot film
python make_dataset_crops.py <dataset_dir> crops_bare --bare 18
python train_unet.py 25 --data crops_bare --out nail_unet_bare.pt

# 2. fine-tune on our own labelled crops: the hands and camera of the demo
python make_crops.py
python train_unet.py --init nail_unet_bare.pt --out nail_unet.pt

# 3. pick the probability cut against the held-out people, and look at it
python tune_cut.py nail_unet.pt
python check_masks.py
```

### The two constants that decide how the paint sits

Both live in `nail_segment.py`, and both were measured rather than chosen.

`UNET_CUT` (0.50) is where the network's probability becomes a mask. Lower
it and the paint reaches further onto the white free edge and further onto
skin; raise it and it pulls back off both. `tune_cut.py` sweeps it.

`UNET_MIN_CONF` (0.80) is how sure the network must be, averaged over the
pixels it chose, before the mask is used at all. A crop holding no nail --
a finger seen edge on, a hand caught mid-turn -- still produces a mask, and
that mask is a blob that lands on skin. On the held-out people, masks below
0.80 scored 0.22 IoU and the rest scored 0.72, so the floor costs almost
nothing and removes the worst thing the demo does. Dropping a mask is cheap
because the live loop keeps the last few frames of each nail.

The two interact: a lower cut pulls in uncertain pixels, which drags the
mask's mean confidence down and makes the floor reject it. `tune_cut.py`
sweeps them together through the same function the demo calls.

Either stage works alone. Training only on our own crops is a few hundred
patches from four hands. Training only on the public set never sees our
camera. Both, in that order, is the version to report, and the three-way
comparison is a result rather than an extra experiment.

Then `unet` appears alongside the other methods: press `t` in the live loop,
or set `METHOD = "unet"` in `nail_recolor.py`. Without `nail_unet.pt` it
falls back to `refine`, so nothing breaks if the weights are absent.

The crop is what makes this small enough to train in an evening. The network
never searches an image: every input is one upright nail at a known scale, so
a few hundred crops are enough, where full-frame segmentation would need
thousands of images. The net runs on every nail of a hand in one batch.

### Matching the framing

A public dataset cannot be dropped straight into training, because the model
runs on upright nail patches at a known scale and dataset images are whole
photos. `make_dataset_crops.py` cuts each labelled polygon the way a landmark
crop is cut, using `cv2.minAreaRect` for the centre, angle and size. It reads
either Roboflow export that carries polygons: YOLO segmentation (.txt per
image) or COCO Segmentation (`_annotations.coco.json` per split), picking
whichever it finds.

Do not export oriented bounding boxes. They give a rotated rectangle per
nail, which is the shape the whole project is trying to get away from.

The scale is matched by measurement rather than guesswork. In our own crops
the nail spans 0.74 of the frame, so each dataset polygon is scaled to span
the same; the crops it writes measure 0.75 by 0.73, which is the same
distribution the model meets at inference.

Dataset polygons carry no tip-to-cuticle direction, while a landmark crop
always points the fingertip one way, so every nail is written twice, once
each way round.

### Splitting honestly

`make_crops.py` splits by clip, not by frame. Frames from one clip are near
duplicates, so a frame split would put almost the same picture in both halves
and the validation score would be a lie. `VAL_CLIPS` names the held-out
clips, and the number worth reporting is what the model scores on a hand it
has never seen.

For the same reason, quote the `unet` column of `evaluate.py` only for the
clips in `VAL_CLIPS`. The per-clip table has them; the overall average
includes clips the model trained on and flatters it.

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
