"""Pick the frames to label, from both the photos and the videos.

    python make_eval.py           about 70 frames into eval/frames
    python make_eval.py 100       100 instead

Frames are balanced across the five groups below rather than across files,
so one group with many files cannot swamp the set. Within a video only
frames where a hand is detected with its nails toward the camera are kept,
since a frame nobody can label is not worth labelling.

Everything is written at EXPORT_W wide. Wider than the 640 the live loop
runs at, on purpose: a nail is easier to trace accurately at 100 px than at
55, and train_unet.py throws resolution away again as augmentation, so the
model still sees the webcam's version.

Group names carry into the file name and are what make_crops.py and
evaluate.py split on, so they must not contain an underscore.
"""

import csv
import glob
import os
import sys

import cv2

import nail_landmarks as nl
import nail_live as nv

VIDEO_DIR = "../Nail Video"
OUT_DIR = "eval"
EXPORT_W = 960
STRIDE = 6
TOTAL = 70

# group name -> the files it covers, as glob patterns
GROUPS = {
    "photos": ["IMG_*.jpeg", "IMG_*.jpg", "IMG_*.JPG"],
    "me": ["Video1.*", "Video2.*", "Video3.*", "Video4.*"],
    "handC": ["Video5.*", "Video6.*"],
    "handD": ["Video7.*", "Video8.*"],
    "handE": ["Video9.*"],
}

COLUMNS = ["file", "group", "source", "frame", "sharpness",
           "lighting", "motion", "pose", "notes"]
STILLS = (".jpeg", ".jpg", ".png", ".bmp")


def shrink(frame):
    if frame.shape[1] <= EXPORT_W:
        return frame
    return cv2.resize(frame, (EXPORT_W, round(frame.shape[0] * EXPORT_W / frame.shape[1])))


def nails_in_view(frame, landmarker):
    """True when a hand is found with the back of it toward the camera."""
    padded = nl.pad_border(frame, nl.PAD_FRAC)
    h, w = padded.shape[:2]

    for name, hand in nl.detect_named(landmarker, padded):
        if nv.shows_nails(nl.hand_points(hand, w, h), name, nv.FACING):
            return True
    return False


def sharpness(frame):
    return cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def usable_frames(path, landmarker):
    """(frame number, image, sharpness) for the frames worth labelling."""
    if path.lower().endswith(STILLS):
        frame = cv2.imread(path)
        if frame is None:
            return []
        frame = shrink(frame)
        if not nails_in_view(frame, landmarker):
            return []
        return [(0, frame, sharpness(frame))]

    cap = cv2.VideoCapture(path)
    found = []
    i = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % STRIDE == 0:
            frame = shrink(frame)
            if nails_in_view(frame, landmarker):
                found.append((i, frame, sharpness(frame)))
        i += 1

    cap.release()
    return found


def spread(items, count):
    """Count items spaced evenly through the list, not the first count."""
    if len(items) <= count:
        return items
    step = len(items) / count
    return [items[round(i * step)] for i in range(count)]


def files_in(group):
    found = []
    for pattern in GROUPS[group]:
        found += glob.glob(os.path.join(VIDEO_DIR, pattern))
    return sorted(found)


if __name__ == "__main__":
    total = int(sys.argv[1]) if len(sys.argv) > 1 else TOTAL
    per_group = max(1, round(total / len(GROUPS)))

    os.makedirs(os.path.join(OUT_DIR, "frames"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "masks"), exist_ok=True)

    landmarker = nl.make_landmarker(nl.MODEL)
    rows = []

    for group in GROUPS:
        sources = files_in(group)
        if len(sources) == 0:
            print(f"{group}: no files matched, skipping")
            continue

        per_source = max(1, round(per_group / len(sources)))
        kept = 0

        for path in sources:
            stem = os.path.splitext(os.path.basename(path))[0].replace("_", "")
            for num, frame, sharp in spread(usable_frames(path, landmarker), per_source):
                name = f"{group}_{stem}f{num:04d}.png"
                cv2.imwrite(os.path.join(OUT_DIR, "frames", name), frame)
                rows.append({"file": name, "group": group, "source": stem, "frame": num,
                             "sharpness": round(sharp), "lighting": "", "motion": "",
                             "pose": "", "notes": ""})
                kept += 1

        print(f"{group}: {kept} frames from {len(sources)} file(s)")

    sheet = os.path.join(OUT_DIR, "conditions.csv")
    with open(sheet, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{len(rows)} frames in {OUT_DIR}/frames at {EXPORT_W} px wide")
    print(f"condition sheet at {sheet}")
    print("next: python label_nails.py")
