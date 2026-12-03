"""Run every method and every trained model on one frame of your own hand.

    python compare_live.py                 grab a frame from the webcam
    python compare_live.py shot.png        use a saved frame instead

Writes compare.png: one tile per method, and one per nail_unet*.pt file in the
folder, all recoloured from the same frame.

The point is to settle which to demo by looking rather than by arguing. The
IoU table ranks methods on the eight clips, and every one of those clips has
polish on. A bare nail, a hand further from the camera, or a dim room is not
in that table, so the table cannot answer what to use in the room on the day.
"""

import glob
import os
import sys

import cv2
import numpy as np

import nail_landmarks as nl
import nail_segment as ns
import nail_recolor as nr

CAM_FRAMES = 20
TILE_W = 420
COLOR = 0


def grab_frame(source):
    """The sharpest frame with a hand in it, from the camera or a file."""
    if source is not None:
        found = cv2.imread(source)
        if found is None:
            raise SystemExit(f"could not read {source}")
        return found

    cap = cv2.VideoCapture(nl.CAM_INDEX if hasattr(nl, "CAM_INDEX") else 0)
    if not cap.isOpened():
        raise SystemExit("could not open the webcam")

    print(f"hold your hand up, grabbing {CAM_FRAMES} frames...")
    best = None
    best_score = -1.0

    for _ in range(CAM_FRAMES):
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        if frame.shape[1] > 640:
            frame = cv2.resize(frame, (640, round(frame.shape[0] * 640 / frame.shape[1])))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if score > best_score:
            best_score = score
            best = frame

    cap.release()
    if best is None:
        raise SystemExit("no frames came off the webcam")
    return best


def tile(frame, mask, label):
    painted = nr.recolor(frame, mask, nr.COLORS[COLOR][1])
    cover = 100.0 * (mask > 0).mean()

    edges, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(painted, edges, -1, (0, 255, 0), 1)

    scale = TILE_W / painted.shape[1]
    painted = cv2.resize(painted, (TILE_W, round(painted.shape[0] * scale)))

    text = f"{label}  {cover:.1f}%"
    cv2.rectangle(painted, (0, 0), (painted.shape[1], 26), (20, 20, 20), -1)
    cv2.putText(painted, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return painted


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else None
    frame = nl.pad_border(grab_frame(source), nl.PAD_FRAC)

    landmarker = nl.make_landmarker(nl.MODEL)
    h, w = frame.shape[:2]
    hands = [nl.hand_points(hand, w, h) for _, hand in nl.detect_named(landmarker, frame)]
    if len(hands) == 0:
        cv2.imwrite("compare_frame.png", frame)
        raise SystemExit("no hand detected in that frame, saved it as compare_frame.png")

    palms = [nl.palm_length(pts) for pts in hands]
    nails = sum(1 for pts in hands for _ in nl.nail_poses(pts))
    print(f"{len(hands)} hand(s), {nails} nails, palm {palms[0]:.0f} px, "
          f"nail box about {nl.NAILS[2][4] * nl.NAIL_GAIN * palms[0]:.0f} px")

    models = (ns.hs_histo(ns.load_patches("nail")),
              ns.hs_histo(ns.load_patches("skin")),
              ns.gauss_model(ns.load_patches("skin")),
              ns.frame_skin_model(frame, hands))

    tiles = []
    for method in ("local", "grab", "refine"):
        tiles.append(tile(frame, nr.nail_mask(frame, hands, models, method), method))

    for path in sorted(glob.glob("nail_unet*.pt")):
        ns.use_weights(path)
        if ns.load_net() is None:
            continue
        name = os.path.splitext(os.path.basename(path))[0].replace("nail_unet", "unet") or "unet"
        tiles.append(tile(frame, nr.nail_mask(frame, hands, models, "unet"), name))

    while len(tiles) % 3 != 0:
        tiles.append(np.zeros_like(tiles[0]))

    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    cv2.imwrite("compare.png", np.vstack(rows))
    print(f"\nwrote compare.png with {len(tiles)} tiles")
    print("pick the one that looks right on your hand, not the one with the best IoU")
