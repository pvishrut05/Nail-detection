"""Turn the labelled evaluation frames into nail crops for training.

    python make_crops.py

Reads eval/frames and eval/masks, runs the landmarks on each frame, and for
every nail writes the crop and the matching piece of the hand-drawn mask into
crops/train or crops/val.

The split is by person, not by frame or by file. Frames from one clip are
near duplicates, and two clips of the same hand are nearly as close, so
either would put almost the same picture in both halves and the validation
score would be a lie.

VAL_CLIPS names the held-out groups, which make_eval.py writes as the part
of each file name before the first underscore. Holding out whole people
means the number measures what the model does on a hand it has never seen,
which is the only number worth reporting.
"""

import glob
import os
import shutil

import cv2
import numpy as np

import nail_landmarks as nl

EVAL_DIR = "eval"
OUT_DIR = "crops"
VAL_CLIPS = ("handD", "handE")
MIN_NAIL = 0.02

# A crop the nail fills completely holds no cuticle and no fingertip, so there
# is no boundary in it to learn from, only the lesson that everything is nail.
MAX_NAIL = 0.95


def clip_of(name):
    """The group a frame belongs to: everything before the first underscore."""
    return name.split("_")[0]


if __name__ == "__main__":
    frames = sorted(glob.glob(os.path.join(EVAL_DIR, "frames", "*.png")))
    if len(frames) == 0:
        raise SystemExit(f"no frames in {EVAL_DIR}/frames. Run make_eval.py first.")

    # the crop name carries the frame name, so a rerun after the labels change
    # overwrites nothing it did not write this time: crops from frames that are
    # gone would stay behind and train the model on pictures no longer in the
    # set. Clear the folder rather than let the two generations mix.
    if os.path.isdir(OUT_DIR):
        stale = len(glob.glob(os.path.join(OUT_DIR, "*", "img", "*.png")))
        if stale > 0:
            print(f"clearing {stale} crops from the previous run in {OUT_DIR}/")
        shutil.rmtree(OUT_DIR)

    for split in ("train", "val"):
        os.makedirs(os.path.join(OUT_DIR, split, "img"), exist_ok=True)
        os.makedirs(os.path.join(OUT_DIR, split, "msk"), exist_ok=True)

    landmarker = nl.make_landmarker(nl.MODEL)
    counts = {"train": 0, "val": 0}
    missing = 0
    blank = 0
    filled = 0

    for path in frames:
        name = os.path.basename(path)
        label = os.path.join(EVAL_DIR, "masks", name)
        if not os.path.exists(label):
            missing += 1
            continue

        frame = nl.pad_border(cv2.imread(path), nl.PAD_FRAC)

        drawn = cv2.imread(label, cv2.IMREAD_GRAYSCALE)
        down = round(drawn.shape[0] * nl.PAD_FRAC)
        side = round(drawn.shape[1] * nl.PAD_FRAC)
        truth = cv2.copyMakeBorder(drawn, down, down, side, side, cv2.BORDER_CONSTANT, value=0)

        h, w = frame.shape[:2]
        split = "val" if clip_of(name) in VAL_CLIPS else "train"

        for _, hand in nl.detect_named(landmarker, frame):
            pts = nl.hand_points(hand, w, h)
            for finger, tip, center, ang, samp_w in nl.nail_poses(pts):
                crop = nl.extract_crop(frame, center, ang, samp_w)
                piece = nl.extract_crop(truth, center, ang, samp_w)
                piece = np.uint8(piece > 127) * 255

                # a crop the labeller left empty is a nail that was not visible
                share = (piece > 0).mean()
                if share < MIN_NAIL:
                    blank += 1
                    continue
                if share > MAX_NAIL:
                    filled += 1
                    continue

                stem = f"{name[:-4]}_{finger}"
                cv2.imwrite(os.path.join(OUT_DIR, split, "img", stem + ".png"), crop)
                cv2.imwrite(os.path.join(OUT_DIR, split, "msk", stem + ".png"), piece)
                counts[split] += 1

    print(f"train {counts['train']} crops, val {counts['val']} crops")
    print(f"{missing} frames had no mask, {blank} crops had no nail in them, "
          f"{filled} were filled by one")
    print(f"held out: {', '.join(VAL_CLIPS)}")

    if counts["val"] == 0:
        print("\nNothing in the held-out split. Either those groups are not "
              "labelled yet, or VAL_CLIPS names groups that do not exist.")
