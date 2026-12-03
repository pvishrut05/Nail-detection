"""Look at what the trained model does on the people it never saw.

    python check_masks.py                 writes check_masks.png
    python check_masks.py 24              24 crops instead of 16

Four rows per crop, so the two failures the eye cares about are separable:

  crop            what the network is given
  hand label      where the nail actually ends
  network         where the network says it ends
  both            the label in green over the network's fill in red, so
                  paint on skin shows as red outside green and bare nail
                  shows as green with no red under it

The crops come from crops/val, which make_crops.py fills with the held-out
people. A sheet built from the training clips would look better and mean
nothing.
"""

import glob
import os
import sys

import cv2
import numpy as np

import nail_segment as ns

CROP_DIR = "crops"
SHOW = 16
SCALE = 3


def tile(image, text=None):
    out = image.copy()
    if text:
        cv2.putText(out, text, (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 2)
        cv2.putText(out, text, (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    return out


def edge(crop, mask, color):
    out = crop.copy()
    contours, _ = cv2.findContours(np.uint8(mask) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 1)
    return out


def both(crop, truth, guess):
    """Red where the network paints, green outline where the nail really is."""
    out = crop.copy()
    out[guess] = (0.45 * out[guess] + 0.55 * np.array([40, 40, 235])).astype(np.uint8)
    contours, _ = cv2.findContours(np.uint8(truth) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (80, 255, 80), 1)
    return out


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else SHOW

    files = sorted(glob.glob(os.path.join(CROP_DIR, "val", "img", "*.png")))
    if len(files) == 0:
        raise SystemExit(f"no crops in {CROP_DIR}/val. Run make_crops.py first.")

    step = max(1, len(files) // count)
    files = files[::step][:count]

    crops, truth = [], []
    for path in files:
        crops.append(cv2.imread(path))
        label = cv2.imread(path.replace(os.sep + "img" + os.sep, os.sep + "msk" + os.sep),
                           cv2.IMREAD_GRAYSCALE)
        truth.append(label > 127)

    guesses = ns.unet_masks(crops)
    if guesses is None:
        raise SystemExit(f"no weights at {ns.WEIGHTS}; train first")

    columns = []
    scores = []
    for path, crop, label, guess in zip(files, crops, truth, guesses):
        guess = guess > 0
        hit = np.logical_and(label, guess).sum()
        union = np.logical_or(label, guess).sum()
        iou = hit / union if union > 0 else 0.0
        scores.append(iou)

        columns.append(np.vstack([
            tile(crop, os.path.basename(path).split("_")[0]),
            tile(edge(crop, label, (80, 255, 80)), "label"),
            tile(edge(crop, guess, (40, 40, 235)), f"net {iou:.2f}"),
            tile(both(crop, label, guess))]))

    wide = 8
    while len(columns) % wide != 0:
        columns.append(np.zeros_like(columns[0]))

    sheet = np.vstack([np.hstack(columns[i:i + wide]) for i in range(0, len(columns), wide)])
    sheet = cv2.resize(sheet, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite("check_masks.png", sheet)

    print(f"{len(scores)} held-out crops, mean IoU {np.mean(scores):.3f}, "
          f"worst {min(scores):.3f}")
    print(f"cut {ns.UNET_CUT:.2f}, mirror averaging {'on' if ns.TTA_FLIP else 'off'}")
    print("wrote check_masks.png")
