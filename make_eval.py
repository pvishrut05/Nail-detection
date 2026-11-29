"""Pick the evaluation frames and write the condition sheet to fill in.

Frames are spread across every clip and only kept where a hand is detected
with its nails toward the camera, since a frame nobody can label is not worth
labelling. They are written at the same width the pipeline runs at, so a mask
drawn on one lines up with what the methods see.

    python make_eval.py            50 frames into eval/frames
    python make_eval.py 30         30 instead

Then label the nails in eval/frames and save one binary mask per frame into
eval/masks, with the same file name, white for nail and black for everything
else. Roboflow's assisted polygon tool is the quickest way; its SAM-based
labelling is a different model from ours, so it does not bias the comparison.

Fill in the blank columns of eval/conditions.csv as you go. Those columns are
what turns one average into the table that says where each method breaks.
"""

import csv
import glob
import os
import sys

import cv2

import nail_landmarks as nl
import nail_live_legacy as nv

VIDEO_DIR = "../Nail Video"
OUT_DIR = "eval"
WIDTH = 640
STRIDE = 6
TOTAL = 50

COLUMNS = ["file", "clip", "frame", "sharpness", "lighting", "motion", "polish", "pose"]


def candidates(path, landmarker):
    """Frames of one clip that a hand is detected in, with nails in view."""
    cap = cv2.VideoCapture(path)
    found = []
    i = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % STRIDE == 0:
            if frame.shape[1] > WIDTH:
                frame = cv2.resize(frame, (WIDTH, round(frame.shape[0] * WIDTH / frame.shape[1])))

            hands = nl.detect_named(landmarker, nl.pad_border(frame, nl.PAD_FRAC))
            h, w = nl.pad_border(frame, nl.PAD_FRAC).shape[:2]
            facing = [1 for name, hand in hands
                      if nv.shows_nails(nl.hand_points(hand, w, h), name, nv.FACING)]

            if len(facing) > 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                found.append((i, frame, cv2.Laplacian(gray, cv2.CV_64F).var()))
        i += 1

    cap.release()
    return found


def spread(items, count):
    if len(items) <= count:
        return items
    step = len(items) / count
    return [items[round(i * step)] for i in range(count)]


if __name__ == "__main__":
    total = int(sys.argv[1]) if len(sys.argv) > 1 else TOTAL

    clips = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.MP4")) +
                   glob.glob(os.path.join(VIDEO_DIR, "*.mov")))
    if len(clips) == 0:
        raise SystemExit(f"no clips found in {VIDEO_DIR}")

    os.makedirs(os.path.join(OUT_DIR, "frames"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "masks"), exist_ok=True)

    landmarker = nl.make_landmarker(nl.MODEL)
    per_clip = max(1, total // len(clips))
    rows = []

    for path in clips:
        clip = os.path.basename(path)[:8]
        picked = spread(candidates(path, landmarker), per_clip)
        print(f"{clip}: {len(picked)} frames")

        for num, frame, sharpness in picked:
            name = f"{clip}_f{num:04d}.png"
            cv2.imwrite(os.path.join(OUT_DIR, "frames", name), frame)
            rows.append({"file": name, "clip": clip, "frame": num,
                         "sharpness": round(sharpness), "lighting": "",
                         "motion": "", "polish": "", "pose": ""})

    sheet = os.path.join(OUT_DIR, "conditions.csv")
    with open(sheet, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{len(rows)} frames in {OUT_DIR}/frames, sheet at {sheet}")
    print("label them into eval/masks with matching names, then run evaluate.py")
