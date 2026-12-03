"""Build the figures for the slide deck, from the pipeline as it stands.

    python make_figures.py

Writes fig_*.png. Everything is drawn on the current code and the current
footage, so no figure shows a clip or a setting the project no longer uses.
"""

import glob
import os

import cv2
import numpy as np

import nail_landmarks as nl
import nail_segment as ns
import nail_recolor as nr

OUT = "."
BG = 255
PICK = "eval/frames/me_Video3f0054.png"


def upscale(img, factor):
    return cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)


def caption(img, text, pad=34, scale=0.6):
    """A white strip under the image with a short label on it."""
    strip = np.full((pad, img.shape[1], 3), BG, dtype=np.uint8)
    cv2.putText(strip, text, (6, pad - 11), cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), 1,
                cv2.LINE_AA)
    return np.vstack([img, strip])


def gap(h, w=26):
    return np.full((h, w, 3), BG, dtype=np.uint8)


def row(tiles, space=26):
    tall = max(t.shape[0] for t in tiles)
    out = []
    for i, t in enumerate(tiles):
        if t.shape[0] < tall:
            t = np.vstack([t, np.full((tall - t.shape[0], t.shape[1], 3), BG, dtype=np.uint8)])
        if i > 0:
            out.append(gap(tall, space))
        out.append(t)
    return np.hstack(out)


def pick_frame():
    if os.path.exists(PICK):
        return cv2.imread(PICK)
    found = sorted(glob.glob("eval/frames/me_*.png")) or sorted(glob.glob("eval/frames/*.png"))
    return cv2.imread(found[len(found) // 2])


def fig_landmarks(frame, pts):
    """The 21 landmarks, and the oriented box each nail gets from them."""
    vis = frame.copy()

    bones = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
             (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
             (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
    for a, b in bones:
        cv2.line(vis, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), (210, 210, 210), 2,
                 cv2.LINE_AA)
    for p in pts:
        cv2.circle(vis, tuple(p.astype(int)), 4, (90, 90, 90), -1, cv2.LINE_AA)

    for finger, tip, center, ang, samp_w in nl.nail_poses(pts):
        box = nl.box_corners(center, ang, samp_w).astype(np.int32)
        cv2.polylines(vis, [box], True, (60, 90, 240), 3, cv2.LINE_AA)

    cv2.imwrite(f"{OUT}/fig_landmarks.png", vis)
    return vis


def fig_crops(frame, pts):
    """The same five nails, cut upright and to one scale."""
    tiles = []
    for finger, tip, center, ang, samp_w in nl.nail_poses(pts):
        crop = upscale(nl.extract_crop(frame, center, ang, samp_w), 3)
        tiles.append(caption(crop, finger))
    sheet = row(tiles)
    cv2.imwrite(f"{OUT}/fig_crops.png", sheet)
    return sheet


def fig_methods(frame, pts, models):
    """Every method's boundary on the same three nails, one method per row."""
    crops = [nl.extract_crop(frame, c, a, s) for _, _, c, a, s in nl.nail_poses(pts)][1:4]

    rows = []
    for method in ("ratio", "gauss", "local", "refine", "unet"):
        if method == "unet":
            masks = ns.unet_masks(crops)
            if masks is None:
                continue
        else:
            masks = [ns.segment(c, models, method) for c in crops]

        tiles = []
        for crop, mask in zip(crops, masks):
            vis = crop.copy()
            edges, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, edges, -1, (60, 90, 240), 1)
            tiles.append(upscale(vis, 3))

        label = np.full((tiles[0].shape[0], 150, 3), BG, dtype=np.uint8)
        cv2.putText(label, method, (8, tiles[0].shape[0] // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (30, 30, 30), 2, cv2.LINE_AA)
        rows.append(row([label] + tiles, 18))

    sheet = np.vstack([np.vstack([r, gap(20, rows[0].shape[1]).reshape(20, -1, 3)])
                       for r in rows])
    cv2.imwrite(f"{OUT}/fig_methods.png", sheet)
    return sheet


def fig_blob_vs_nail(frame, pts, models):
    """The wrong turn: a convex hull over the nail, against the real outline."""
    crops = [nl.extract_crop(frame, c, a, s) for _, _, c, a, s in nl.nail_poses(pts)][1:4]

    was = ns.USE_HULL
    pairs = []
    for label, hull, method in (("convex hull over a colour blob", True, "local"),
                                ("the network, trained on hand labels", False, "unet")):
        ns.USE_HULL = hull
        masks = ns.unet_masks(crops) if method == "unet" else \
            [ns.segment(c, models, method) for c in crops]

        tiles = []
        for crop, mask in zip(crops, masks):
            painted = nr.recolor(crop, mask, nr.COLORS[0][1])
            tiles.append(upscale(painted, 3))
        pairs.append(caption(row(tiles, 18), label, scale=0.7))

    ns.USE_HULL = was
    sheet = np.vstack([pairs[0], gap(26, pairs[0].shape[1]).reshape(26, -1, 3), pairs[1]])
    cv2.imwrite(f"{OUT}/fig_blob_vs_nail.png", sheet)
    return sheet


def fig_recolor(frame, pts, models):
    """One frame, before and after, and the palette."""
    mask = nr.nail_mask(frame, [pts], models, "unet")

    before = caption(frame, "input frame", scale=0.9)
    after = caption(nr.recolor(frame, mask, nr.COLORS[0][1]), "crimson, satin", scale=0.9)
    cv2.imwrite(f"{OUT}/fig_recolor.png", row([before, after]))

    swatches = [caption(nr.recolor(frame, mask, bgr), name, scale=0.9)
                for name, bgr in nr.COLORS[:3]]
    cv2.imwrite(f"{OUT}/fig_palette.png", row(swatches))


if __name__ == "__main__":
    frame = pick_frame()
    if frame is None:
        raise SystemExit("no evaluation frame to draw on; run make_eval.py first")

    frame = nl.pad_border(frame, nl.PAD_FRAC)
    landmarker = nl.make_landmarker(nl.MODEL)
    h, w = frame.shape[:2]

    hands = [nl.hand_points(hand, w, h) for _, hand in nl.detect_named(landmarker, frame)]
    if len(hands) == 0:
        raise SystemExit("no hand detected in the chosen frame")
    pts = hands[0]

    models = (ns.hs_histo(ns.load_patches("nail")),
              ns.hs_histo(ns.load_patches("skin")),
              ns.gauss_model(ns.load_patches("skin")),
              ns.frame_skin_model(frame, hands))

    fig_landmarks(frame, pts)
    fig_crops(frame, pts)
    fig_methods(frame, pts, models)
    fig_blob_vs_nail(frame, pts, models)
    fig_recolor(frame, pts, models)

    for name in sorted(glob.glob("fig_*.png")):
        img = cv2.imread(name)
        print(f"{name:28s} {img.shape[1]}x{img.shape[0]}")
