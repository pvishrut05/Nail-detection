"""Score every segmentation method against the hand-labelled masks.

    python evaluate.py

Reads eval/frames, eval/masks and eval/conditions.csv, runs each method over
each frame, and writes eval/results.md and eval/results.csv.

Reported per method:

  IoU        intersection over union against the labelled mask, averaged
             over frames. The headline number.
  precision  of the pixels painted, how many were nail. Low means polish on
             skin, which is what the eye notices first.
  recall     of the nail pixels, how many were painted. Low means a
             half-painted nail.
  found      frames where the method produced any mask at all. A method with
             high IoU on the third of frames it answers is not better than
             one that answers all of them.
  ms         time per frame for segmentation only.

Coverage percentages are not accuracy: a mask over the whole crop scores
100% coverage and near-zero IoU. These numbers replace them.
"""

import csv
import glob
import os
import time

import cv2
import numpy as np

import nail_landmarks as nl
import nail_segment as ns
import nail_recolor as nr
from make_crops import VAL_CLIPS

EVAL_DIR = "eval"
METHODS = ("ratio", "gauss", "grab", "local", "refine", "unet")
GROUPS = ("group", "source", "lighting", "motion", "pose")


def load_conditions(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as handle:
        return {row["file"]: row for row in csv.DictReader(handle)}


def scores(truth, guess):
    hit = np.logical_and(truth, guess).sum()
    union = np.logical_or(truth, guess).sum()
    iou = hit / union if union > 0 else np.nan
    precision = hit / guess.sum() if guess.sum() > 0 else np.nan
    recall = hit / truth.sum() if truth.sum() > 0 else np.nan
    return iou, precision, recall


def mean(values):
    clean = [v for v in values if v == v]
    return float(np.mean(clean)) if len(clean) > 0 else float("nan")


def table(rows, header):
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    frames = sorted(glob.glob(os.path.join(EVAL_DIR, "frames", "*.png")))
    if len(frames) == 0:
        raise SystemExit(f"no frames in {EVAL_DIR}/frames. Run make_eval.py first.")

    conditions = load_conditions(os.path.join(EVAL_DIR, "conditions.csv"))
    landmarker = nl.make_landmarker(nl.MODEL)
    pooled = (ns.hs_histo(ns.load_patches("nail")),
              ns.hs_histo(ns.load_patches("skin")),
              ns.gauss_model(ns.load_patches("skin")))

    records = []
    skipped = 0

    for path in frames:
        name = os.path.basename(path)
        mask_path = os.path.join(EVAL_DIR, "masks", name)
        if not os.path.exists(mask_path):
            skipped += 1
            continue

        frame = nl.pad_border(cv2.imread(path), nl.PAD_FRAC)

        # the frame's border is replicated, but a mask's must be empty, or a
        # nail touching the edge would smear into the padding as a white band
        drawn = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        down = round(drawn.shape[0] * nl.PAD_FRAC)
        side = round(drawn.shape[1] * nl.PAD_FRAC)
        truth = cv2.copyMakeBorder(drawn, down, down, side, side,
                                   cv2.BORDER_CONSTANT, value=0) > 127

        h, w = frame.shape[:2]
        hands = [nl.hand_points(hand, w, h) for _, hand in nl.detect_named(landmarker, frame)]
        if len(hands) == 0:
            skipped += 1
            continue

        models = (pooled[0], pooled[1], pooled[2], ns.frame_skin_model(frame, hands))

        for method in METHODS:
            start = time.time()
            guess = nr.nail_mask(frame, hands, models, method) > 0
            spent = 1000.0 * (time.time() - start)

            iou, precision, recall = scores(truth, guess)
            record = {"file": name, "method": method, "iou": iou, "precision": precision,
                      "recall": recall, "found": 1.0 if guess.any() else 0.0, "ms": spent}
            record.update({g: conditions.get(name, {}).get(g, "") for g in GROUPS})

            # the held-out split is by person, and the group is the part of
            # the file name before the first underscore even without the sheet
            record["clip"] = record.get("group") or name.split("_")[0]
            records.append(record)

        print(f"{name}: scored")

    if len(records) == 0:
        raise SystemExit(f"no labelled masks found in {EVAL_DIR}/masks")

    with open(os.path.join(EVAL_DIR, "results.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    done = len({r["file"] for r in records})
    lines = ["# Segmentation results",
             "",
             f"{done} labelled frames, {skipped} skipped for want of a mask or a detection.",
             "",
             "## Overall",
             ""]

    rows = []
    for method in METHODS:
        mine = [r for r in records if r["method"] == method]
        rows.append([method,
                     f"{mean([r['iou'] for r in mine]):.3f}",
                     f"{mean([r['precision'] for r in mine]):.3f}",
                     f"{mean([r['recall'] for r in mine]):.3f}",
                     f"{100 * mean([r['found'] for r in mine]):.0f}%",
                     f"{mean([r['ms'] for r in mine]):.0f}"])
    lines.append(table(rows, ["method", "IoU", "precision", "recall", "found", "ms"]))

    held = [r for r in records if r["clip"] in VAL_CLIPS]
    if len(held) > 0:
        clips = sorted({r["clip"] for r in held})
        lines += ["", f"## Held out: {', '.join(clips)}", "",
                  "The trained methods never saw these clips. Quote this table, not the",
                  "one above: most frames above come from clips the model trained on.", ""]

        rows = []
        for method in METHODS:
            mine = [r for r in held if r["method"] == method]
            rows.append([method,
                         f"{mean([r['iou'] for r in mine]):.3f}",
                         f"{mean([r['precision'] for r in mine]):.3f}",
                         f"{mean([r['recall'] for r in mine]):.3f}"])
        lines.append(table(rows, ["method", "IoU", "precision", "recall"]))

        trained = [r for r in records if r["clip"] not in VAL_CLIPS]
        if len(trained) > 0:
            gap = (mean([r["iou"] for r in trained if r["method"] == "unet"])
                   - mean([r["iou"] for r in held if r["method"] == "unet"]))
            lines += ["", f"unet scores {gap:+.3f} higher on the clips it trained on "
                          f"than on the held-out ones.", ""]

    for group in GROUPS:
        values = sorted({r[group] for r in records if r[group]})
        if len(values) < 2:
            continue

        lines += ["", f"## By {group}", ""]
        rows = []
        for value in values:
            row = [value]
            for method in METHODS:
                mine = [r for r in records if r["method"] == method and r[group] == value]
                row.append(f"{mean([r['iou'] for r in mine]):.3f}")
            rows.append(row)
        lines.append(table(rows, [group] + list(METHODS)))

    report = os.path.join(EVAL_DIR, "results.md")
    with open(report, "w") as handle:
        handle.write("\n".join(lines) + "\n")

    print("\n".join(lines[4:]))
    print(f"\nwrote {report} and {EVAL_DIR}/results.csv")
