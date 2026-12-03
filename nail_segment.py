"""Segment the nail inside each crop with a color model, as in MP3.

Four methods are compared. Use "local"; the rest are the comparison that
shows why it is the one worth using.

  ratio   nail histogram against pooled skin histogram, pick the larger
  gauss   a single Gaussian over pooled skin hue and saturation, MP3's
          second model, thresholded on Mahalanobis distance
  grab    GrabCut seeded from the crop geometry: the border is background,
          the middle is foreground. No color model at all
  local   the same Gaussian, but fitted to skin sampled from the hand in
          this frame instead of from the patch set. Pooling skin across
          people widens the model until a muted polish falls inside it
  refine  two stages: the local color model says roughly where the nail is,
          then GrabCut is seeded from that and pulls the boundary onto the
          image's own edges. The colour model alone gives a blob; this
          gives the nail's outline

A trained net is also available as method "unet" when nail_unet.pt exists,
but it is not in METHODS and nothing selects it by default.

Every color model is multiplied by an elliptical prior. The crop is cut to
contain the nail with margin, so its border is background by construction,
and without that prior the color methods happily label the blanket behind
the hand as nail.

Hue and saturation only. Value is dropped so that shading and the
specular highlight on the nail do not move a pixel between classes.
"""

import glob
import os
import cv2
import numpy as np

import nail_landmarks as nl
import make_patches as mkp

PATCH_DIR = "patches"
BIN_SIZE = 8
SMOOTH = 1.0
MAHAL_CUT = 2.5
PRIOR_AXES = 0.80
PRIOR_OUT = 0.96
WEIGHTS = "nail_unet.pt"

# Where to cut the network's probability into a mask. 0.5 is the obvious
# choice and not usually the best one: lower it and the paint reaches further
# up the cuticle, raise it and it pulls back off the skin. tune_cut.py sweeps
# it against the held-out labels and prints the value to put here.
UNET_CUT = 0.50
TTA_FLIP = True

# How sure the network has to be, averaged over the pixels it chose, before
# the mask is used at all. A crop holding no nail -- a finger seen edge on, a
# hand caught mid-turn -- still produces a mask, and that mask is a blob that
# lands on skin. Confidence separates those cleanly: on the held-out people,
# masks the network was less than 0.80 sure of scored 0.22 IoU, and the rest
# scored 0.72. Dropping one is cheap, because the live loop keeps the last
# few frames of each nail and paints those instead.
UNET_MIN_CONF = 0.80

BORDER_FRAC = 0.12
USE_HULL = False
SEED_ERODE = 3
SEED_GROW = 3
SHOW = 4
METHODS = ("gauss", "grab", "local", "refine")


def load_patches(kind):
    paths = sorted(glob.glob(os.path.join(PATCH_DIR, kind, "*.png")))
    if len(paths) == 0:
        raise SystemExit(f"no patches in {PATCH_DIR}/{kind}. Run make_patches.py first.")
    return [cv2.imread(p) for p in paths]


def hs_pixels(patches):
    """Every pixel of every patch, as hue and saturation pairs."""
    rows = []
    for patch in patches:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        rows.append(hsv[:, :, :2].reshape(-1, 2))
    return np.vstack(rows).astype(float)


def hs_histo(patches, bin_size=BIN_SIZE):
    """Normalized 2D hue-saturation histogram, as in MP3.

    Blurred afterwards so a bin that happens to be empty in 18 patches is
    unlikely rather than impossible.
    """
    hist = np.zeros((180 // bin_size + 1, 256 // bin_size + 1), dtype=float)

    for patch in patches:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h = (hsv[:, :, 0] // bin_size).ravel()
        s = (hsv[:, :, 1] // bin_size).ravel()
        np.add.at(hist, (h, s), 1.0)

    hist = cv2.GaussianBlur(hist, (0, 0), SMOOTH)
    return hist / hist.sum()


def histo_prob(image, hist, bin_size=BIN_SIZE):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return hist[hsv[:, :, 0] // bin_size, hsv[:, :, 1] // bin_size]


def gauss_model(patches):
    pixels = hs_pixels(patches)
    mean = pixels.mean(axis=0)
    cov = np.cov(pixels.T) + np.eye(2) * 1e-6
    return mean, np.linalg.inv(cov)


def mahalanobis(image, model):
    mean, inv = model
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    d = hsv[:, :, :2].astype(float) - mean
    return np.sqrt(np.einsum("...i,ij,...j->...", d, inv, d))


def prior_ellipse(shape, axes=None):
    axes = PRIOR_AXES if axes is None else axes
    # nails sit in the middle of their crop; everything else is not nail
    h, w = shape[:2]
    prior = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(prior, (w // 2, h // 2), (round(w * axes / 2), round(h * axes / 2)),
                0, 0, 360, 255, -1)
    return prior > 0


def grab_cut(crop):
    """Segment by crop geometry alone: border is background, middle is nail."""
    h, w = crop.shape[:2]
    state = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    state[prior_ellipse(crop.shape, PRIOR_AXES)] = cv2.GC_PR_FGD
    state[prior_ellipse(crop.shape, 0.30)] = cv2.GC_FGD

    edge = round(min(h, w) * BORDER_FRAC)
    state[:edge, :] = cv2.GC_BGD
    state[-edge:, :] = cv2.GC_BGD
    state[:, :edge] = cv2.GC_BGD
    state[:, -edge:] = cv2.GC_BGD

    try:
        cv2.grabCut(crop, state, None, np.zeros((1, 65), np.float64),
                    np.zeros((1, 65), np.float64), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.zeros((h, w), dtype=bool)

    return (state == cv2.GC_FGD) | (state == cv2.GC_PR_FGD)


def frame_skin_model(frame, hands_pts):
    """A skin model built from this frame's own hand, not from the patch set.

    Pooling skin across people and lighting makes the model so broad that a
    muted polish falls inside it. The landmarks hand you a guaranteed skin
    sample in every frame, so the comparison can be local and no skin patches
    are needed at all.
    """
    patches = []
    for pts in hands_pts:
        patches += [patch for _, patch in mkp.skin_patches(frame, pts)]

    if len(patches) == 0:
        return None
    return gauss_model(patches)


def refine_edges(crop, seed):
    """Let the image's own edges place the boundary the color model guessed.

    The color model is reliable about the middle of the nail and vague about
    where it ends. GrabCut is the opposite: it finds a boundary well but needs
    telling where to look. So the eroded color mask becomes certain
    foreground, a dilated copy becomes the search region, and everything
    outside that is background.
    """
    if (seed > 0).sum() < 20:
        return seed > 0

    kernel = np.ones((3, 3), np.uint8)
    sure = cv2.erode(seed, kernel, iterations=SEED_ERODE)
    near = cv2.dilate(seed, kernel, iterations=SEED_GROW)

    state = np.full(seed.shape, cv2.GC_BGD, dtype=np.uint8)
    state[near > 0] = cv2.GC_PR_FGD
    state[seed > 0] = cv2.GC_PR_FGD
    state[sure > 0] = cv2.GC_FGD

    edge = round(min(seed.shape) * BORDER_FRAC)
    state[:edge, :] = cv2.GC_BGD
    state[-edge:, :] = cv2.GC_BGD
    state[:, :edge] = cv2.GC_BGD
    state[:, -edge:] = cv2.GC_BGD

    if not (state == cv2.GC_FGD).any():
        return seed > 0

    try:
        cv2.grabCut(crop, state, None, np.zeros((1, 65), np.float64),
                    np.zeros((1, 65), np.float64), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return seed > 0

    return (state == cv2.GC_FGD) | (state == cv2.GC_PR_FGD)


_NET = {"model": None, "device": None, "tried": False}


def use_weights(path):
    """Point the net at a different weights file and drop the cached one."""
    global WEIGHTS
    WEIGHTS = path
    _NET["model"] = None
    _NET["device"] = None
    _NET["tried"] = False


def load_net():
    """Load the trained net once, and only if someone asks for it.

    Torch is not needed to run any of the classical methods, so it is
    imported here rather than at the top of the file.
    """
    if _NET["tried"]:
        return _NET["model"]
    _NET["tried"] = True

    if not os.path.exists(WEIGHTS):
        return None

    try:
        import torch
        from train_unet import UNet
    except ImportError:
        print(f"{WEIGHTS} found but torch is missing, falling back to refine")
        return None

    saved = torch.load(WEIGHTS, map_location="cpu")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = UNet(saved.get("base", 16))
    model.load_state_dict(saved["state"])
    model.to(device).eval()

    _NET["model"] = model
    _NET["device"] = device

    # the file name never changes while several models are compared, so print
    # something that does: swapping weights and forgetting to is easy
    import hashlib
    with open(WEIGHTS, "rb") as handle:
        stamp = hashlib.md5(handle.read()).hexdigest()[:8]
    print(f"loaded {WEIGHTS} on {device}  [{stamp}, "
          f"{os.path.getsize(WEIGHTS) / 1e6:.1f} MB]")
    return model


def unet_probs(crops):
    """The network's per-pixel nail probability for a whole hand at once."""
    model = load_net()
    if model is None or len(crops) == 0:
        return None

    import torch

    batch = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops])
    x = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div(255.0).to(_NET["device"])

    with torch.no_grad():
        prob = torch.sigmoid(model(x))

        # The crop is normalised for rotation but not for which way the hand
        # is turned, and the network is a little better on one than the other.
        # Averaging the frame with its mirror costs one more pass over a batch
        # of five small crops and steadies the boundary, which is where the
        # eye looks. Set TTA_FLIP = False to spend the time elsewhere.
        if TTA_FLIP:
            mirrored = torch.sigmoid(model(torch.flip(x, dims=[3])))
            prob = 0.5 * (prob + torch.flip(mirrored, dims=[3]))

        prob = prob.cpu().numpy()[:, 0]

    return prob


def unet_masks(crops, cut=None):
    """Masks for a whole hand at once. Batching matters in the live loop."""
    prob = unet_probs(crops)
    if prob is None:
        return None

    cut = UNET_CUT if cut is None else cut
    return [mask_from_prob(p, cut) for p in prob]


def mask_from_prob(prob, cut=None, floor=None):
    """One probability map to one mask: cut it, clean it, then trust it or not.

    The cut and the confidence floor are not independent. A lower cut pulls
    in more uncertain pixels, which drags the mask's mean confidence down and
    makes the floor reject it. So the two have to be swept together, and
    tune_cut.py calls this rather than thresholding on its own.
    """
    cut = UNET_CUT if cut is None else cut
    floor = UNET_MIN_CONF if floor is None else floor

    mask = clean_mask(np.uint8(prob > cut) * 255)
    chosen = mask > 0

    # an empty mask says "no nail here", which is the honest answer for a crop
    # the network could not read, and leaves the last good one in place
    if chosen.any() and prob[chosen].mean() < floor:
        return np.zeros_like(mask)

    return mask


def clean_mask(mask, use_hull=None):
    """Open, close, keep the largest blob, then fill it out to its hull."""
    use_hull = USE_HULL if use_hull is None else use_hull
    kernel = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if count > 1:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = np.uint8(labels == biggest) * 255

    if use_hull:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            hull = cv2.convexHull(max(contours, key=cv2.contourArea))
            m = np.zeros_like(m)
            cv2.fillConvexPoly(m, hull, 255)

    return m


def segment(crop, models, method):
    """Binary nail mask for one crop, by the named color model."""
    nail_hist, skin_hist, skin_gauss, local_gauss = models

    if method == "ratio":
        raw = histo_prob(crop, nail_hist) > histo_prob(crop, skin_hist)
    elif method == "gauss":
        raw = mahalanobis(crop, skin_gauss) > MAHAL_CUT
    elif method == "grab":
        raw = grab_cut(crop)
    elif method == "local":
        if local_gauss is None:
            raw = grab_cut(crop)
        else:
            raw = mahalanobis(crop, local_gauss) > MAHAL_CUT
    elif method == "unet":
        found = unet_masks([crop])
        if found is None:
            return segment(crop, models, "refine")
        return found[0]
    elif method == "refine":
        if local_gauss is None:
            raw = grab_cut(crop)
        else:
            seed = clean_mask(np.uint8((mahalanobis(crop, local_gauss) > MAHAL_CUT) &
                                       prior_ellipse(crop.shape)) * 255, use_hull=False)
            raw = refine_edges(crop, seed)
    else:
        raise ValueError(method)

    # the seed prior is deliberately tight; the refined boundary is allowed
    # to grow past it, because GrabCut has the image edges to stop it
    axes = PRIOR_OUT if method == "refine" else PRIOR_AXES
    return clean_mask(np.uint8(raw & prior_ellipse(crop.shape, axes)) * 255)


def outline(crop, mask, color=(0, 255, 0)):
    vis = crop.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, color, 1)
    return vis


if __name__ == "__main__":
    landmarker = nl.make_landmarker(nl.MODEL)
    frame, hands, frame_num, _ = nl.best_frame(nl.SOURCE, nl.FRAME_START, nl.FRAME_COUNT, landmarker)
    if frame is None:
        raise SystemExit(f"no hand detected in {nl.SOURCE}")

    h, w = frame.shape[:2]
    models = (hs_histo(load_patches("nail")),
              hs_histo(load_patches("skin")),
              gauss_model(load_patches("skin")),
              frame_skin_model(frame, [nl.hand_points(hd, w, h) for hd in hands]))
    print("built nail histogram, pooled skin models and this frame's own skin model")
    crops = []
    for hand in hands:
        for finger, tip, center, ang, samp_w in nl.nail_poses(nl.hand_points(hand, w, h)):
            crops.append(nl.extract_crop(frame, center, ang, samp_w))

    crops = crops[:SHOW] if len(crops) > SHOW else crops
    print(f"frame {frame_num}, segmenting {len(crops)} nails")

    scale = 4
    rows = []
    for method in METHODS:
        tiles = []
        for crop in crops:
            mask = segment(crop, models, method)
            cover = 100.0 * (mask > 0).mean()
            tile = cv2.resize(outline(crop, mask), (nl.CROP_W * scale, nl.CROP_H * scale),
                              interpolation=cv2.INTER_NEAREST)
            cv2.putText(tile, f"{method} {cover:.0f}%", (6, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(tile, f"{method} {cover:.0f}%", (6, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(tile)
        rows.append(np.hstack(tiles))

    sheet = np.vstack(rows)
    cv2.imwrite("P2_masks.png", sheet)
    print("wrote P2_masks.png")

    cv2.imshow("P2_masks", sheet)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
