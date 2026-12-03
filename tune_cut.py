"""Pick the probability cut that turns the network's output into a mask.

    python tune_cut.py                      sweeps nail_unet.pt
    python tune_cut.py other_weights.pt     sweeps another file

The network gives every pixel a probability of being nail. Turning that into
a mask needs a cut, and 0.5 is only the obvious choice, not the best one. The
two mistakes are not symmetric to the eye either:

  cut too low    the paint creeps past the cuticle onto skin, which reads as
                 a smudge and is the first thing anyone notices
  cut too high   the paint pulls back and leaves a rim of bare nail, which
                 reads as a bad manicure

So the sweep prints precision and recall beside IoU. IoU picks the cut, but
the other two say which way the errors fall at that cut.

The sweep runs on crops/val, the held-out people. Tuning on the training
clips would pick a cut that suits hands the model has already memorised.
"""

import glob
import os
import sys

import cv2
import numpy as np

import nail_segment as ns
from make_crops import VAL_CLIPS

CROP_DIR = "crops"
CUTS = np.arange(0.30, 0.76, 0.05)


def load_split(split="val"):
    """The crops and their labels, as two stacked arrays."""
    files = sorted(glob.glob(os.path.join(CROP_DIR, split, "img", "*.png")))
    crops, truth = [], []

    for path in files:
        crop = cv2.imread(path)
        mask = cv2.imread(path.replace(os.sep + "img" + os.sep, os.sep + "msk" + os.sep),
                          cv2.IMREAD_GRAYSCALE)
        if crop is None or mask is None:
            continue
        crops.append(crop)
        truth.append(mask > 127)

    return crops, truth, files


def score(truth, guess):
    hit = np.logical_and(truth, guess).sum()
    union = np.logical_or(truth, guess).sum()
    return (hit / union if union > 0 else np.nan,
            hit / guess.sum() if guess.sum() > 0 else np.nan,
            hit / truth.sum() if truth.sum() > 0 else np.nan)


def sweep(probs, truth):
    """IoU, precision and recall at every cut, averaged over the crops.

    This goes through ns.mask_from_prob rather than thresholding here, so the
    cut it recommends is measured against the same code the demo runs,
    confidence floor included.
    """
    rows = []
    for cut in CUTS:
        masks = [ns.mask_from_prob(p, cut) for p in probs]
        marks = [score(t, m > 0) for m, t in zip(masks, truth)]
        dropped = sum(1 for m in masks if not m.any())
        rows.append((cut,) + tuple(np.nanmean([m[i] for m in marks]) for i in range(3))
                    + (dropped,))
    return rows


if __name__ == "__main__":
    weights = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else ns.WEIGHTS
    if not os.path.exists(weights):
        raise SystemExit(f"no weights at {weights}. Train first.")

    ns.use_weights(weights)

    crops, truth, files = load_split("val")
    if len(crops) == 0:
        raise SystemExit(f"no crops in {CROP_DIR}/val. Run make_crops.py first.")

    people = sorted({os.path.basename(f).split("_")[0] for f in files})
    print(f"{len(crops)} held-out crops from {', '.join(people)} "
          f"(VAL_CLIPS = {', '.join(VAL_CLIPS)})\n")

    for flip in (False, True):
        ns.TTA_FLIP = flip
        probs = ns.unet_probs(crops)
        if probs is None:
            raise SystemExit("the network did not load; see the message above")

        rows = sweep(probs, truth)
        best = max(rows, key=lambda r: r[1])

        print(f"{'with' if flip else 'without'} mirror averaging:")
        print("   cut    IoU  precision  recall  dropped")
        for cut, iou, prec, rec, dropped in rows:
            star = "  <-- best" if cut == best[0] else ""
            print(f"  {cut:.2f}  {iou:.3f}      {prec:.3f}   {rec:.3f}   "
                  f"{dropped:3d}/{len(crops)}{star}")
        print(f"  best IoU {best[1]:.3f} at cut {best[0]:.2f}\n")

        if flip:
            print(f"put this in nail_segment.py:  UNET_CUT = {best[0]:.2f}")
