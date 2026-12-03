"""Repaint the segmented nails in a chosen color.

Filling the mask with a flat BGR value looks like a sticker, because a real
nail is not one color: it carries a lightness gradient across its curve and a
specular highlight where the light source reflects. Lab separates lightness
from color, so the recolor keeps both.

    L_out = L_target + (L_in - mean L over the mask) * gain
    a_out, b_out = the target color's a and b

The mean subtraction moves the nail to the target color's lightness, and the
deviation term carries the original shading into the new color. The gain also
gives the finish for free: raise it and the highlight is exaggerated, which
reads as gloss; drop it and the nail flattens to matte.
"""

import cv2
import numpy as np

import nail_landmarks as nl
import nail_segment as ns

# "unet" when nail_unet.pt is present, and it falls back to "refine" on its
# own when the file is missing, so this stays the right default either way
METHOD = "unet"
FEATHER = 3.0

GAIN_GLOSS = 1.45
GAIN_SATIN = 1.10
GAIN_MATTE = 0.60

# name, BGR
COLORS = [("crimson", (46, 32, 196)),
          ("plum", (120, 40, 110)),
          ("navy", (112, 54, 36)),
          ("nude", (150, 168, 198)),
          ("mint", (168, 196, 128)),
          ("black", (38, 36, 34))]

FINISHES = [("matte", GAIN_MATTE), ("satin", GAIN_SATIN), ("gloss", GAIN_GLOSS)]


def lab_of(bgr):
    """The Lab value of one BGR color."""
    return cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)


def feather(mask, sigma=FEATHER):
    """A soft alpha in 0..1. A hard edge reads as cut and pasted."""
    return cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigma / 2.0)


def recolor(image, mask, bgr, gain=GAIN_SATIN):
    """Repaint the masked pixels, working only in the region that holds them.

    Converting a whole 720p frame to Lab costs about 20 ms, and the nails
    occupy a few percent of it. Cropping to the mask's bounding box first,
    with room for the feather, makes the live loop viable.
    """
    rows, cols = np.where(mask > 0)
    if len(rows) == 0:
        return image

    edge = int(3 * FEATHER) + 1
    h, w = image.shape[:2]
    y0 = max(0, rows.min() - edge)
    y1 = min(h, rows.max() + edge + 1)
    x0 = max(0, cols.min() - edge)
    x1 = min(w, cols.max() + edge + 1)

    region = image[y0:y1, x0:x1]
    mask = mask[y0:y1, x0:x1]
    inside = mask > 0

    lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB).astype(np.float32)
    target = lab_of(bgr)

    shade = lab[:, :, 0] - lab[:, :, 0][inside].mean()
    painted = lab.copy()
    painted[:, :, 0] = np.clip(target[0] + shade * gain, 0, 255)
    painted[:, :, 1] = target[1]
    painted[:, :, 2] = target[2]
    painted = cv2.cvtColor(painted.astype(np.uint8), cv2.COLOR_LAB2BGR)

    alpha = feather(mask)[:, :, None]
    out = image.copy()
    out[y0:y1, x0:x1] = np.uint8(alpha * painted + (1.0 - alpha) * region)
    return out


def nail_mask(frame, hands_pts, models, method=METHOD):
    """One mask over the whole frame, covering every nail found in it."""
    h, w = frame.shape[:2]
    whole = np.zeros((h, w), dtype=np.uint8)

    places = []
    crops = []
    for pts in hands_pts:
        for finger, tip, center, ang, samp_w in nl.nail_poses(pts):
            places.append((center, ang, samp_w))
            crops.append(nl.extract_crop(frame, center, ang, samp_w))

    # the net runs on every nail in one batch; the classical methods do not
    patches = ns.unet_masks(crops) if method == "unet" else None
    if patches is None:
        patches = [ns.segment(crop, models, method) for crop in crops]

    for (center, ang, samp_w), patch in zip(places, patches):
        nl.mask_to_frame(patch, center, ang, samp_w, frame.shape, whole)

    return whole


def label(image, text):
    out = image.copy()
    cv2.putText(out, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
    cv2.putText(out, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return out


def fit(image, width):
    return cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])))


if __name__ == "__main__":
    landmarker = nl.make_landmarker(nl.MODEL)
    frame, hands, frame_num, _ = nl.best_frame(nl.SOURCE, nl.FRAME_START, nl.FRAME_COUNT, landmarker)
    if frame is None:
        raise SystemExit(f"no hand detected in {nl.SOURCE}")

    h, w = frame.shape[:2]
    hands_pts = [nl.hand_points(hand, w, h) for hand in hands]
    models = (ns.hs_histo(ns.load_patches("nail")),
              ns.hs_histo(ns.load_patches("skin")),
              ns.gauss_model(ns.load_patches("skin")),
              ns.frame_skin_model(frame, hands_pts))

    mask = nail_mask(frame, hands_pts, models)
    print(f"frame {frame_num}, nail pixels {int((mask > 0).sum())}")

    before_after = np.hstack([fit(label(frame, "before"), 420),
                              fit(label(recolor(frame, mask, COLORS[0][1]), COLORS[0][0]), 420)])
    cv2.imwrite("P3_recolor.png", before_after)

    swatches = [fit(label(recolor(frame, mask, bgr), name), 300) for name, bgr in COLORS]
    grid = np.vstack([np.hstack(swatches[:3]), np.hstack(swatches[3:])])
    cv2.imwrite("P3_colors.png", grid)

    finishes = [fit(label(recolor(frame, mask, COLORS[1][1], gain), f"{name} {gain}"), 340)
                for name, gain in FINISHES]
    cv2.imwrite("P3_finishes.png", np.hstack(finishes))

    print("wrote P3_recolor.png, P3_colors.png, P3_finishes.png")

    cv2.imshow("P3_recolor", before_after)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
