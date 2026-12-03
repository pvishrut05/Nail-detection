"""Turn a public nail segmentation dataset into crops in our own framing.

    python make_dataset_crops.py <dataset_dir> [out_dir] [--limit N] [--bare D]

--limit caps how many crops are written. The images are shuffled with a
fixed seed first, so a cap samples the whole dataset rather than the first
few hundred file names.

--bare keeps only unpolished nails. The dataset carries no polish label, but
it does not need one: a bare nail sits close in color to the skin around it,
while polish of any color, black included, sits far from it. So each nail is
compared in Lab against a ring of skin just outside its own polygon, and
those further than D are dropped. The run always prints the distribution of
that distance, so D can be chosen from the data rather than guessed, and
writes bare_preview.png to check by eye.

Two Roboflow exports are read, whichever the dataset offers:

  YOLO segmentation   folders of images beside a folder of .txt labels, one
                      polygon per line, <class> x1 y1 ... xn yn, normalized
  COCO Segmentation   _annotations.coco.json per split, polygons in pixels

Do not export oriented bounding boxes. Those give a rotated rectangle per
nail, and a rectangle is the thing we are trying to get away from. A YOLO
line with four numbers after the class is a plain box and five pairs that
close a rectangle is an oriented one; the script stops rather than train on
either.

Why crops rather than whole images: the model runs on upright nail patches at
a known scale, because that is what the landmarks hand it. Training on whole
dataset images would teach it to find nails in a photo, a harder problem we
do not have, and the patch it then sees at inference would be out of
distribution. So each polygon is cut out the same way a landmark crop is cut.

The framing is matched by measurement, not by guesswork: in our own crops the
nail spans about 0.74 of the frame, so each dataset polygon is scaled to span
the same fraction.

Dataset polygons carry no tip-to-cuticle direction, while a landmark crop
always points the fingertip one way. Rather than guess, every nail is written
twice, once each way round, which removes the ambiguity and doubles the set.
"""

import glob
import json
import os
import sys

import cv2
import numpy as np

import nail_landmarks as nl

NAIL_SPAN = 0.74
SEED = 0
RING_PX = 6
PREVIEW = 40
VAL_SHARE = 0.06
MIN_SIDE = 12
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def coco_polygons(root):
    """{image path: [polygon, ...]} from every _annotations.coco.json found."""
    found = {}

    for sheet in glob.glob(os.path.join(root, "**", "_annotations.coco.json"), recursive=True):
        folder = os.path.dirname(sheet)
        with open(sheet) as handle:
            book = json.load(handle)

        names = {entry["id"]: entry["file_name"] for entry in book.get("images", [])}
        for note in book.get("annotations", []):
            shape = note.get("segmentation")
            if not isinstance(shape, list) or len(shape) == 0:
                continue

            for part in shape:
                if not isinstance(part, list) or len(part) < 6:
                    continue
                pts = np.array(part, dtype=np.float32).reshape(-1, 2)
                path = os.path.join(folder, names.get(note["image_id"], ""))
                found.setdefault(path, []).append(pts)

    return found


def label_for(image_path):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    folder = os.path.dirname(image_path)
    guess = os.path.join(os.path.dirname(folder), "labels", stem + ".txt")
    return guess if os.path.exists(guess) else None


def polygons(label_path, w, h):
    """Every polygon in one label file, in pixels."""
    found = []
    with open(label_path) as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 7:
                if len(parts) == 5:
                    raise SystemExit(
                        f"{label_path} holds bounding boxes, not polygons.\n"
                        f"This dataset cannot train a segmentation model. "
                        f"Check with: awk '{{print NF}}' <labels>/*.txt | sort -u")
                continue
            nums = np.array([float(v) for v in parts[1:]], dtype=float)
            if len(nums) % 2 != 0:
                continue
            pts = nums.reshape(-1, 2) * [w, h]
            found.append(pts.astype(np.float32))
    return found


def skin_gap(image, polygon):
    """How far this nail sits from the skin around it, as a Lab distance.

    Small means bare: the nail is close to its own finger in color. Large
    means polish, whatever the color, because no polish matches skin.
    """
    inside = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(inside, [polygon.astype(np.int32)], 255)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RING_PX + 1,) * 2)
    ring = cv2.subtract(cv2.dilate(inside, kernel), inside)

    if (inside > 0).sum() < 30 or (ring > 0).sum() < 30:
        return None

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(float)
    nail = lab[inside > 0].mean(axis=0)
    skin = lab[ring > 0].mean(axis=0)
    return float(np.linalg.norm(nail - skin))


def crop_pair(image, polygon):
    """The crop and its mask, framed the way a landmark crop is framed."""
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(polygon)
    long_side, short_side = max(rw, rh), min(rw, rh)
    if short_side < MIN_SIDE:
        return None

    # minAreaRect reports the angle of one side; turn so the long axis lies
    # along x, which is where the finger direction puts it in a landmark crop
    if rw < rh:
        angle = angle + 90.0

    samp_w = long_side / NAIL_SPAN
    centre = np.array([cx, cy], dtype=float)
    radians = np.deg2rad(angle)

    stencil = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(stencil, [polygon.astype(np.int32)], 255)

    crop = nl.extract_crop(image, centre, radians, samp_w)
    mask = nl.extract_crop(stencil, centre, radians, samp_w)
    return crop, np.uint8(mask > 127) * 255


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)

    root = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else "crops_pre"

    limit = 0
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])

    bare = 0.0
    if "--bare" in sys.argv:
        spot = sys.argv.index("--bare") + 1
        bare = float(sys.argv[spot]) if spot < len(sys.argv) else 18.0
        print(f"keeping only nails within {bare:.0f} Lab of their surrounding skin")

    coco = coco_polygons(root)
    if len(coco) > 0:
        images = sorted(coco)
        print(f"COCO export: {len(images)} images carrying polygons")
    else:
        images = sorted(p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                        if p.lower().endswith(EXTS) and os.sep + "images" + os.sep in p)
        print(f"YOLO export: {len(images)} images")

    if len(images) == 0:
        raise SystemExit(f"no annotated images found under {root}. "
                         f"Expected either **/images/ with **/labels/, "
                         f"or _annotations.coco.json beside the images.")

    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, split, "img"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, split, "msk"), exist_ok=True)

    np.random.default_rng(SEED).shuffle(images)

    counts = {"train": 0, "val": 0}
    skipped = 0
    unlabelled = 0
    polished = 0
    gaps = []
    preview = []

    for i, path in enumerate(images):
        if len(coco) > 0:
            shapes = coco[path]
        else:
            label = label_for(path)
            if label is None:
                unlabelled += 1
                continue
            shapes = None

        image = cv2.imread(path)
        if image is None:
            unlabelled += 1
            continue

        h, w = image.shape[:2]
        if shapes is None:
            shapes = polygons(label, w, h)

        split = "val" if (i % round(1 / VAL_SHARE)) == 0 else "train"

        for n, polygon in enumerate(shapes):
            gap = skin_gap(image, polygon)
            if gap is not None:
                gaps.append(gap)
                if bare > 0 and gap > bare:
                    polished += 1
                    continue

            pair = crop_pair(image, polygon)
            if pair is None:
                skipped += 1
                continue

            crop, mask = pair
            if len(preview) < PREVIEW:
                preview.append(crop)
            stem = f"{os.path.splitext(os.path.basename(path))[0]}_{n}"

            for turn, tag in ((None, "a"), (cv2.ROTATE_180, "b")):
                one = crop if turn is None else cv2.rotate(crop, turn)
                two = mask if turn is None else cv2.rotate(mask, turn)
                cv2.imwrite(os.path.join(out_dir, split, "img", f"{stem}{tag}.png"), one)
                cv2.imwrite(os.path.join(out_dir, split, "msk", f"{stem}{tag}.png"), two)
                counts[split] += 1

        if i % 200 == 0 and i > 0:
            print(f"{i} images, {counts['train'] + counts['val']} crops")

        if limit > 0 and counts["train"] + counts["val"] >= limit:
            print(f"reached the {limit} crop limit after {i + 1} images")
            break

    print(f"\ntrain {counts['train']} crops, val {counts['val']} crops in {out_dir}")
    print(f"{skipped} polygons too small, {unlabelled} images had no label file")

    if len(gaps) > 0:
        marks = np.percentile(gaps, [5, 25, 50, 75, 95])
        print("\nnail-to-skin Lab distance across the dataset:")
        print("  5%% %.0f   25%% %.0f   median %.0f   75%% %.0f   95%% %.0f" % tuple(marks))
        if bare > 0:
            print(f"  dropped {polished} nails as polished, kept {counts['train'] + counts['val']}")
        else:
            print("  pass --bare with a number near the lower quartile to keep only bare nails")

    if len(preview) > 0:
        wide = 8
        while len(preview) % wide != 0:
            preview.append(np.zeros_like(preview[0]))
        sheet = np.vstack([np.hstack(preview[i:i + wide]) for i in range(0, len(preview), wide)])
        cv2.imwrite(os.path.join(out_dir, "bare_preview.png"), sheet)
        print(f"\ncheck {out_dir}/bare_preview.png before training on these")
    print(f"\nnext: python train_unet.py 25 --data {out_dir} --out nail_unet_pre.pt")
    print("      (25 epochs is enough on a set this size; the default 80 is for "
          "the much smaller set of your own crops)")
    print("\nthen, once your own frames are labelled and make_crops.py has run:")
    print("      python train_unet.py --init nail_unet_pre.pt")
