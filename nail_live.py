"""Live nail polish try-on from the webcam.

    python nail_live.py              webcam
    python nail_live.py <clip.mp4>   a recorded clip, for testing
    python nail_live.py <clip> 120   headless: 120 frames to live_test.mp4

Keys: 1-6 color, m finish, t method, f facing, o outline, space pause,
r record, q quit.

Two things make this look like a product rather than a demo, and both are
about time rather than accuracy:

  SEG_EVERY   1 segments every frame. Raise it to 2 or 3 on a slow machine:
              the cached mask covers the gap, at the cost of lagging a
              moving hand.
  smoothing   A mask computed independently per frame jitters, and the jitter
              reads as flickering color. Landmarks are smoothed with an
              exponential moving average and each nail's mask is averaged
              over the last few frames.
  holding     Nails do not disappear; detections do. When a hand is missed
              for a frame or two its last position is reused rather than the
              color popping off.
"""

import sys
import time
from collections import deque, defaultdict

import cv2
import numpy as np

import nail_landmarks as nl
import nail_segment as ns
import nail_recolor as nr

CAM_INDEX = 0
CAP_W = 640
CAP_H = 480

SEG_EVERY = 1
SMOOTH_POS = 0.55
MASK_FRAMES = 3
HOLD_FRAMES = 5
MOVE_FAST = 9.0
MIRROR = True
FACING = 1
# How much of its crop a mask may fill before it is thrown away as a failure.
# These are not free parameters: measured against the 386 hand-labelled nails,
# a window of 0.06 to 0.70 rejects 7.3% of correct masks, and a rejected mask
# is not repainted, so that nail drops its colour for a frame. Hands held
# close to the camera are what the old upper bound was cutting off, which is
# exactly when someone is showing their nails. 0.03 to 0.90 rejects 0.8%.
AREA_MIN = 0.03
AREA_MAX = 0.90

BAR_H = 64
FPS_OVER = 20
METHODS = ("unet", "refine", "local", "grab")


def open_source(arg):
    if arg is None:
        cap = cv2.VideoCapture(CAM_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_H)
        return cap
    return cv2.VideoCapture(arg)


def smooth_points(old, new, alpha=SMOOTH_POS):
    """Exponential moving average that gets out of the way when the hand moves.

    Fixed smoothing trades one artifact for another: it removes the jitter of
    a still hand but lags a moving one, so the color is painted where the nail
    was rather than where it is. Weighting the new measurement by how far the
    hand travelled keeps both cases right.

    Returns the smoothed points and how far they moved, in pixels.
    """
    if old is None or old.shape != new.shape:
        return new, 0.0

    moved = float(np.linalg.norm(new - old, axis=1).mean())
    blend = min(1.0, alpha + moved / MOVE_FAST)
    return blend * new + (1.0 - blend) * old, moved


def shows_nails(pts, handed, facing=1):
    """True when we are looking at the back of the hand, where the nails are.

    The cross product of the two knuckle vectors is the z component of the
    palm's normal, so its sign says which side of the hand faces the camera.
    Which sign means which depends on whether it is a left or a right hand.

    MediaPipe's handedness assumes a mirrored image, the way a selfie camera
    shows you. Feed it an unmirrored recording and the label comes back
    inverted, so the webcam is flipped before anything else happens. Press f
    if the polish appears on a palm instead of on nails.
    """
    across = pts[5] - pts[0]
    down = pts[17] - pts[0]
    turn = across[0] * down[1] - across[1] * down[0]
    return (turn > 0) == (handed == "Right") if facing > 0 else (turn > 0) != (handed == "Right")


def usable_mask(mask):
    """Reject a mask that found almost nothing, or most of the crop."""
    cover = (mask > 0).mean()
    return AREA_MIN <= cover <= AREA_MAX


def average_mask(history):
    """Mean of the recent crop-space masks, thresholded.

    Crops are normalized, so the same finger lands in the same place in every
    frame's crop and the masks can simply be averaged.
    """
    stack = np.mean([m.astype(np.float32) for m in history], axis=0)
    return np.uint8(stack > 127) * 255


def draw_bar(frame, colors, chosen, finish, method, fps):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - BAR_H), (w, h), (24, 24, 24), -1)

    box = min(BAR_H - 16, w // (len(colors) + 4))
    for i, (name, bgr) in enumerate(colors):
        x = 12 + i * (box + 10)
        y = h - BAR_H + 8
        cv2.rectangle(frame, (x, y), (x + box, y + box), bgr, -1)
        if i == chosen:
            cv2.rectangle(frame, (x - 3, y - 3), (x + box + 3, y + box + 3), (255, 255, 255), 2)
        cv2.putText(frame, str(i + 1), (x + 4, y + box - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    text = f"{colors[chosen][0]}  {finish}  {method}  {fps:.0f} fps"
    cv2.putText(frame, text, (12 + len(colors) * (box + 10) + 10, h - BAR_H // 2 + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return frame


def swatch_hit(x, y, frame_shape, count):
    h, w = frame_shape[:2]
    if y < h - BAR_H:
        return None
    box = min(BAR_H - 16, w // (count + 4))
    i = (x - 12) // (box + 10)
    return int(i) if 0 <= i < count else None


def main():
    args = [a for a in sys.argv[1:]]
    source = args[0] if len(args) > 0 else None
    headless = int(args[1]) if len(args) > 1 else 0

    cap = open_source(source)
    if not cap.isOpened():
        raise SystemExit(f"could not open {'the webcam' if source is None else source}")

    landmarker = nl.make_landmarker(nl.MODEL)
    pooled = (ns.hs_histo(ns.load_patches("nail")),
              ns.hs_histo(ns.load_patches("skin")),
              ns.gauss_model(ns.load_patches("skin")))

    chosen = 0
    finish_at = 1
    method_at = 0
    outline = False
    paused = False
    facing = FACING
    writer = None

    tracks = {}
    masks = defaultdict(lambda: deque(maxlen=MASK_FRAMES))
    times = deque(maxlen=FPS_OVER)
    count = 0

    state = {"click": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x, y)

    if headless == 0:
        cv2.namedWindow("nail try-on")
        cv2.setMouseCallback("nail try-on", on_mouse)

    while True:
        start = time.time()

        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            # a 1080p camera costs three times the work for no visible gain
            if source is None and MIRROR:
                frame = cv2.flip(frame, 1)
            if frame.shape[1] > CAP_W:
                frame = cv2.resize(frame, (CAP_W, round(frame.shape[0] * CAP_W / frame.shape[1])))
            count += 1

        h, w = frame.shape[:2]
        found = nl.detect_named(landmarker, frame)

        facing_up = [(name, nl.hand_points(hand, w, h)) for name, hand in found]
        facing_up = [(name, pts) for name, pts in facing_up if shows_nails(pts, name, facing)]

        # a hand turned away is not a missed detection, it is a hand with no
        # nails in view, so the hold does not apply and the tracks go at once
        if len(found) > 0 and len(facing_up) == 0:
            tracks.clear()
            masks.clear()

        seen = set()
        for name, pts in facing_up:
            smoothed, moved = smooth_points(tracks.get(name, {}).get("pts"), pts)
            tracks[name] = {"pts": smoothed, "missing": 0}
            seen.add(name)

            # a mask from before a fast movement no longer lines up with the nail
            if moved > MOVE_FAST:
                for entry in nl.NAILS:
                    masks.pop((name, entry[0]), None)

        for name in list(tracks):
            if name not in seen:
                tracks[name]["missing"] += 1
                if tracks[name]["missing"] > HOLD_FRAMES:
                    del tracks[name]

        live = [t["pts"] for t in tracks.values()]
        skin = ns.frame_skin_model(frame, live) if len(live) > 0 else None
        models = (pooled[0], pooled[1], pooled[2], skin)
        method = METHODS[method_at]

        whole = np.zeros((h, w), dtype=np.uint8)

        places = []
        due = []
        due_crops = []
        for name, track in tracks.items():
            for finger, tip, center, ang, samp_w in nl.nail_poses(track["pts"]):
                key = (name, finger)
                places.append((key, center, ang, samp_w))
                if count % SEG_EVERY == 0 or len(masks[key]) == 0:
                    due.append(key)
                    due_crops.append(nl.extract_crop(frame, center, ang, samp_w))

        # the net takes every nail due this frame in one batch; the classical
        # methods have nothing to gain from that and go one at a time
        if len(due_crops) > 0:
            found = ns.unet_masks(due_crops) if method == "unet" else None
            if found is None:
                found = [ns.segment(crop, models, method) for crop in due_crops]
            for key, mask in zip(due, found):
                if usable_mask(mask):
                    masks[key].append(mask)

        for key, center, ang, samp_w in places:
            if len(masks[key]) > 0:
                nl.mask_to_frame(average_mask(masks[key]), center, ang, samp_w, frame.shape, whole)

        gain = nr.FINISHES[finish_at][1]
        shown = nr.recolor(frame, whole, nr.COLORS[chosen][1], gain)

        if outline:
            edges, _ = cv2.findContours(whole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(shown, edges, -1, (0, 255, 0), 1)

        times.append(time.time() - start)
        fps = 1.0 / max(float(np.mean(times)), 1e-6)
        shown = draw_bar(shown, nr.COLORS, chosen, nr.FINISHES[finish_at][0], method, fps)

        if writer is not None:
            writer.write(shown)

        if headless > 0:
            if writer is None:
                writer = cv2.VideoWriter("live_test.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                         20.0, (shown.shape[1], shown.shape[0]))
            if count >= headless:
                break
            continue

        cv2.imshow("nail try-on", shown)

        if state["click"] is not None:
            hit = swatch_hit(state["click"][0], state["click"][1], shown.shape, len(nr.COLORS))
            if hit is not None:
                chosen = hit
            state["click"] = None

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif ord("1") <= key <= ord("9"):
            pick = key - ord("1")
            if pick < len(nr.COLORS):
                chosen = pick
        elif key == ord("m"):
            finish_at = (finish_at + 1) % len(nr.FINISHES)
        elif key == ord("t"):
            method_at = (method_at + 1) % len(METHODS)
            masks.clear()
        elif key == ord("f"):
            facing = -facing
            masks.clear()
            print(f"facing rule flipped to {facing}")
        elif key == ord("o"):
            outline = not outline
        elif key == ord(" "):
            paused = not paused
        elif key == ord("r"):
            if writer is None:
                writer = cv2.VideoWriter("demo.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                         20.0, (shown.shape[1], shown.shape[0]))
                print("recording to demo.mp4")
            else:
                writer.release()
                writer = None
                print("stopped recording")

    if writer is not None:
        writer.release()
    cap.release()

    # no window was opened in headless mode, and tearing one down on a build
    # of OpenCV without a GUI raises rather than doing nothing
    if headless == 0:
        cv2.destroyAllWindows()

    print(f"{count} frames, {1.0 / max(float(np.mean(times)), 1e-6):.1f} fps average")


if __name__ == "__main__":
    main()
