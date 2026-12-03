"""Cut nail and skin color patches out of the clips, using the landmarks.

MP3 collected skin patches by hand. Here the landmarks already say where each
nail is and where the bare finger below it is, so the patches are cut
automatically: the middle of each nail crop is nail, the middle phalanx of the
same finger is skin.

Only the sharpest frames of each clip are used. On a blurred frame the
landmarks drift, the box lands beside the nail, and the patch is skin or
background with a nail label on it, which poisons the color model.
"""

import glob
import os
import cv2
import numpy as np

import nail_landmarks as nl

VIDEO_DIR = "../Nail Video"
OUT_DIR = "patches"
POOL_STRIDE = 4
FRAMES_PER_CLIP = 10
PER_CLASS = 48

PATCH_CONF = 0.60
SKIN_FRAC = 0.11
NAIL_INSET = 0.33
DARK_LEVEL = 35
TILE = 96
COLS = 8

# finger, pip, dip: the middle phalanx between these two is bare skin
SKIN_SPOTS = [("index", 6, 7), ("middle", 10, 11), ("ring", 14, 15), ("pinky", 18, 19)]


def sharp_frames(path, stride, keep):
    """The sharpest frames of a clip, by variance of the Laplacian."""
    cap = cv2.VideoCapture(path)
    scored = []
    i = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            scored.append((cv2.Laplacian(gray, cv2.CV_64F).var(), i, frame))
        i += 1

    cap.release()
    scored.sort(key=lambda s: s[0], reverse=True)
    return [(num, frame) for _, num, frame in scored[:keep]]


def usable(patch):
    """Reject patches that ran off the frame or sit in deep shadow."""
    if patch is None or patch.size == 0:
        return False
    if patch.min() == 0 and (patch == 0).mean() > 0.02:
        return False
    return patch.mean() >= DARK_LEVEL


def nail_patch(crop):
    """The middle of the crop, which is nail even when the box is loose."""
    h, w = crop.shape[:2]
    dy = round(h * NAIL_INSET)
    dx = round(w * NAIL_INSET)
    return crop[dy:h - dy, dx:w - dx]


def square_patch(image, point, side):
    h, w = image.shape[:2]
    half = round(side / 2)
    x = round(point[0])
    y = round(point[1])

    if x - half < 0 or y - half < 0 or x + half >= w or y + half >= h:
        return None
    return image[y - half:y + half, x - half:x + half]


def skin_patches(image, pts):
    """Patches on the middle phalanx of each finger, below the nail."""
    palm = nl.palm_length(pts)
    side = SKIN_FRAC * palm
    out = []

    for name, pip_id, dip_id in SKIN_SPOTS:
        pip = pts[pip_id]
        dip = pts[dip_id]
        patch = square_patch(image, (pip + dip) / 2, side)
        if usable(patch):
            out.append((name, patch))

    return out


def spread(items, count):
    """Take count items spaced evenly through the list, not the first count."""
    if len(items) <= count:
        return items
    step = len(items) / count
    return [items[round(i * step)] for i in range(count)]


def contact_sheet(patches, cols=COLS):
    tiles = []
    for i, patch in enumerate(patches):
        tile = cv2.resize(patch, (TILE, TILE), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, str(i), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(tile, str(i), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(tile)

    while len(tiles) % cols != 0:
        tiles.append(np.zeros((TILE, TILE, 3), dtype=np.uint8))

    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


if __name__ == "__main__":
    if not os.path.exists(nl.MODEL):
        raise SystemExit(f"{nl.MODEL} not found. See README.md for the download command.")

    # .MOV and .mov both appear in the folder, and a case-sensitive glob
    # would silently take half the clips
    wanted = (".mp4", ".mov", ".m4v")
    clips = sorted(p for p in glob.glob(os.path.join(VIDEO_DIR, "*"))
                   if p.lower().endswith(wanted))
    if len(clips) == 0:
        raise SystemExit(f"no clips found in {VIDEO_DIR}")

    landmarker = nl.make_landmarker(nl.MODEL, PATCH_CONF)
    nails = []
    skins = []

    for path in clips:
        clip = os.path.basename(path)[:8]
        before = len(nails)

        for frame_num, frame in sharp_frames(path, POOL_STRIDE, FRAMES_PER_CLIP):
            padded = nl.pad_border(frame, nl.PAD_FRAC)
            hands = nl.detect_hands(landmarker, padded)
            h, w = padded.shape[:2]

            for hand in hands:
                for finger, tip, center, ang, samp_w in nl.nail_poses(nl.hand_points(hand, w, h)):
                    patch = nail_patch(nl.extract_crop(padded, center, ang, samp_w))
                    if usable(patch):
                        nails.append((f"{clip}_f{frame_num}_{finger}", patch))

                for finger, patch in skin_patches(padded, nl.hand_points(hand, w, h)):
                    skins.append((f"{clip}_f{frame_num}_{finger}", patch))

        print(f"{clip}: {len(nails) - before} nail patches")

    nails = spread(nails, PER_CLASS)
    skins = spread(skins, PER_CLASS)

    for kind, items in (("nail", nails), ("skin", skins)):
        folder = os.path.join(OUT_DIR, kind)

        # the clip name is part of each patch's file name, so patches cut from
        # footage that has since been replaced would sit here unnoticed and go
        # on feeding the color model
        if os.path.isdir(folder):
            old = glob.glob(os.path.join(folder, "*.png"))
            if len(old) > 0:
                print(f"{kind}: clearing {len(old)} patches from the previous run")
            for path in old:
                os.remove(path)

        os.makedirs(folder, exist_ok=True)
        for i, (label, patch) in enumerate(items):
            cv2.imwrite(os.path.join(folder, f"{kind}{i:02d}_{label}.png"), patch)

        cv2.imwrite(os.path.join(OUT_DIR, f"contact_{kind}.png"), contact_sheet([p for _, p in items]))
        print(f"{kind}: wrote {len(items)} patches to {folder}")

    print("Open the contact sheets and delete any patch that is not what its "
          "folder says it is. The color model is only as good as these.")
