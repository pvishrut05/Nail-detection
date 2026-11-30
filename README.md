# Live nail polish try-on

The default demo detects **nail pixels directly**, without requiring a visible
palm, wrist, or hand landmarks. It uses a pretrained nail instance segmentation
model, motion-compensated masks, and per-nail polish rendering. Six colors are
included. This is a prototype, not a guarantee of detection at every angle.

## Run on this Mac

```bash
cd "/Users/jay/Desktop/Folder/School/CS415/Nail-detection"
source .venv/bin/activate
python -m pip install -r requirements.txt
python nail_live.py
```

For a fresh environment, run `python3.13 -m venv .venv` first. Allow camera
access when macOS asks. The new live pipeline needs `models/nails.onnx`, supplied
with this upgrade. It does not need `hand_landmarker.task` or the patch folders.
The original experiments still use MediaPipe and the existing patches.

If the nail model is absent after a fresh Git clone, see MODEL_CARD.md for the
pinned source and reproducible export instructions. Missing models cause an
explicit startup error; there is no silent fallback to the old ellipse masks.

## Controls

- `1`–`6`, or click a swatch: color.
- `m`: matte / satin / gloss.
- `-` / `+`: decrease / increase polish coverage (sheer to opaque).
- `o`: show the actual segmentation contour.
- `p`: toggle the original image for comparison.
- Space: pause/resume.
- `r`: start/stop paired recording under `recordings/`: polished video, original
  camera frames in `*_raw.mp4`, and a frame timestamp CSV. Nothing is uploaded.
- `q`: quit.

The toolbar is below the image, with labelled color swatches, tracking status,
coverage, and a recording indicator. It does not cover fingertips. There is no
facing toggle: visible nails can be detected even when fingers curl toward the
palm. Hidden nails should not be painted.

## Video and repeatable tests

```bash
python nail_live.py /absolute/path/to/raw_clip.mp4
python nail_live.py /absolute/path/to/raw_clip.mp4 120 --output live_test.mp4
python nail_live.py --camera 1
python nail_live.py --width 640
python -m unittest discover -s tests -v
```

Use **raw** footage for accuracy tests. The included `demo.mp4` already contains
rendered polish, so processing it again tests execution, not accuracy.
Headless processing runs synchronously for repeatability, uses video timestamps,
and writes every processed frame at the source video's FPS. Interactive use runs
inference in a worker and follows image motion between results. `--sync` enables
synchronous interactive inference for comparisons; it will generally feel slower.
`--output` explicitly selects a recording path and overwrites existing output
files. It also saves a sibling `*_raw.mp4` and timestamp CSV.

Default maximum processing width is 960. `--width 640` reduces rendering/motion
cost on slower machines. `--confidence 0.55` is more conservative;
`--confidence 0.35` accepts more uncertain detections and may paint non-nail areas.
Default acquisition confidence is 0.45. Predictions down to 0.25 may refresh
an existing nail only when its outline and size agree; they cannot create new
paint. This avoids dropping an established nail just because confidence dips. `--no-mirror` disables webcam mirroring.

## What changed

1. `nail_model.py`: ONNX nail segmentation instead of elliptical crop/color
   heuristics. Successive live inferences alternate original, rotated, and
   padded views, mapping each result back into original image coordinates.
2. `nail_tracking.py`: bidirectional optical flow moves masks with the camera
   image. Delayed inference results are warped to the current frame before
   matching. A bounded queue avoids a backlog of old frames. Masks expire when
   detections stop or motion becomes unreliable; nothing is held indefinitely.
3. `nail_polish.py`: shading is computed separately for each nail. Original
   reflections become less saturated highlights; antialiasing stays inside the
   detected nail. No fixed oval highlight or ellipse is stamped onto a finger.
4. `nail_live.py`: new default demo, camera selection, original-image toggle,
   safe timestamped recording names, explicit model errors, and resource cleanup.
5. `evaluate_learned.py`: scores all labelled frames, including detector misses,
   without requiring MediaPipe or filtering for a particular hand pose.

## Accuracy evaluation

Place raw PNG frames in `eval/frames`, and matching white-nail/black-background
masks in `eval/masks`. Include bare nails, different skin tones, close-ups,
rotations, motion blur, occlusion, palm-only frames, and frames with no hands.

```bash
python label_nails.py
python evaluate_learned.py
```

Results go to `eval/learned_results.csv` (IoU, precision, recall, nail count,
inference time). Empty predictions on visible nails count as failures.
This evaluates single-frame segmentation, not live tracking. Check recorded
motion sequences separately for flicker, lag, missed nails, and paint on skin.
The old `make_eval.py` deliberately selects frames where MediaPipe succeeds;
do not use that selection to claim overall close-up/rotation reliability.

## Verified and remaining limits

Automated regression checks cover mask motion, rotation/scale warps, delayed
results, expiry, identity matching, optical-flow translation, error propagation,
and keeping polish inside masks. On the existing saved hand image, five nails
were detected at 0/90/180/270 degrees. A four-second simulated movement sequence
retained five tracks after warm-up. These are smoke/regression checks, not a
labelled accuracy study or a test of your actual webcam session.

The model can still miss extremely tight single-nail crops, edge-on nails,
blurred/occluded fingers, and unusual lighting. It may also produce false
positives. A missed detection can be bridged for up to 0.55 seconds, or 0.9 seconds
when optical flow is highly reliable and the mask area remains stable. Persisting forever would eventually paint skin or
background after a hand turns or leaves. The next accuracy step is collecting
representative raw failures and labels, then evaluating/fine-tuning on a separate
training split. Performance numbers depend on camera resolution and hardware.

## Original coursework experiments

The previous demo remains available as `python nail_live_legacy.py`.
See README_LEGACY.md for the original MediaPipe/color-model experiments and
source-video setup. Their image/evaluation scripts and outputs are preserved.
See MODEL_CARD.md for model attribution and export details.


## Second improvement pass

- Edge-guided refinement smooths coarse model boundaries using the current
  camera image. It keeps the learned shape prior and rejects large area changes.
- Matching weaker detections can maintain an existing nail without creating new
  false-positive paint. Aligned contours are blended more gently to reduce jitter.
- Optical consistency compensates for bounded global exposure changes.
- Nail shading is computed from nail pixels only; skin/background brightness can
  no longer leak into the shading blur. Fine surface texture is preserved.
- Recording saves raw frames alongside the effect for reproducible failures and
  future annotation. Run this after making a short recording with `r`:

```bash
python collect_frames.py recordings/YOUR_RECORDING_raw.mp4 --every 1 --limit 60
python label_nails.py
python evaluate_learned.py
```

`label_nails.py` lets you draw the actual nail areas: left-drag paints,
right-drag erases, `[`/`]` change brush size, `u` undoes, `n` saves/next,
and `q` saves/quits. Model predictions are not treated as ground-truth labels.

### Does it need more training?

Possibly. First collect representative failures: bare nails, short nails,
movement, close-ups, rotated hands, different lighting, and fingers obscuring
one another. A useful initial experiment could use roughly 100–200 carefully
labelled, diverse frames from several recording sessions; the required amount
is not guaranteed. Split by recording/person/session, not adjacent video frames.
Keep an untouched session for final validation, including no-nail/palm frames.
Training the existing model on those masks is fine-tuning. Merely adding photos
or feeding its own incorrect predictions back as labels will not fix the error.

This pass does **not** retrain the weights. Only three labelled development
images were available, so they were used to compare refinements, not to claim
held-out accuracy. See VALIDATION.md for the actual observations.


## Motion, detail, and appearance pass

- Tracking composes motion coordinates and samples the last confirmed mask once,
  rather than repeatedly blurring an already-warped mask. Tracks confirmed in the
  same frame share the motion transform.
- Duplicate detections are suppressed. Overlapping masks never apply multiple
  coats to the same pixel, preventing artificial darkening/extra saturation.
- When nails occupy very few model pixels, occasional focused passes use a
  larger view of the nail group while retaining surrounding-finger context.
  These passes may refine existing tracks only. Full-frame searches continue
  regularly so new hands can be discovered and movement can be recovered.
- Mask decoding batches prototype multiplication and avoids repeated full-image
  coordinate-grid allocation. The model and its acquisition threshold are unchanged.
- Gloss preserves broad reflections from the original nail and combines reflected
  light in linear RGB. No reflection is drawn onto a uniformly lit nail.
- Coverage is adjustable using `-` / `+` or `--opacity 0.85` on launch.
- Closing the preview window exits the app. Resolution changes clear incompatible
  tracking state, and resuming from pause resets the displayed timing history.

This pass uses existing examples and regression checks. No new footage, training
images, or dependency installation is required to run it. It does not retrain the
model or establish perfect accuracy on all hands/poses.
