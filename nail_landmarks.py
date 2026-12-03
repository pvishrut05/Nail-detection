"""Hand landmarks to upright nail crops.

MediaPipe gives 21 landmarks per hand. The last two landmarks of each finger
fix where that nail is, how big it is and which way it points, so the crop is
cut with a rotation matrix instead of searching the image for a nail.
"""

import math
import os
import cv2
import numpy as np
import mediapipe as mp

MODEL = "hand_landmarker.task"
# the clip the one-frame demos run on, here and in nail_segment.py,
# nail_recolor.py, tune_crop.py and probe_detect.py
SOURCE = "../Nail Video/Video1.MOV"
FRAME_START = 0
FRAME_COUNT = 90

CROP_W = 96
CROP_H = 72

NAIL_GAIN = 1.50
NAIL_OFFSET = -0.10
SHORT_FRAC = 0.18
CONF = 0.30
PAD_FRAC = 0.25

# name, joint below the nail, fingertip, fallback joint, nail size as a fraction of palm length
NAILS = [("thumb", 3, 4, 2, 0.24),
         ("index", 7, 8, 6, 0.22),
         ("middle", 11, 12, 10, 0.23),
         ("ring", 15, 16, 14, 0.21),
         ("pinky", 19, 20, 18, 0.17)]


def make_landmarker(model, conf=CONF):
    base = mp.tasks.BaseOptions(model_asset_path=model)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=conf,
        min_hand_presence_confidence=conf,
        min_tracking_confidence=conf)

    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def pad_border(image, frac):
    """Grow the frame outward by replicating its edges.

    The palm detector looks for a whole hand. A hand running off the edge of
    the frame is not one, and detection fails outright, so the frame is grown
    until the hand sits inside it with margin.
    """
    h, w = image.shape[:2]
    return cv2.copyMakeBorder(image, round(h * frac), round(h * frac),
                              round(w * frac), round(w * frac), cv2.BORDER_REPLICATE)


def detect_hands(landmarker, image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    frame_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return landmarker.detect(frame_mp).hand_landmarks


def detect_named(landmarker, image):
    """Detected hands as (name, landmarks), where name is Left or Right.

    The live loop needs a stable key to carry smoothing state between frames,
    and handedness is steadier than the order of the result list.
    """
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    frame_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    found = landmarker.detect(frame_mp)

    names = []
    for i, votes in enumerate(found.handedness):
        names.append(votes[0].category_name if len(votes) > 0 else str(i))

    return list(zip(names, found.hand_landmarks))


def best_frame(path, start, count, landmarker, pad=PAD_FRAC):
    """Sharpest padded frame in the range that a hand is actually detected in.

    Sharpness alone picks badly: the sharpest frame is often one where the
    hand runs off the edge, and nothing is detected there at all.
    """
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    best = None
    best_hands = None
    best_score = -1.0
    best_num = -1
    hits = 0

    for i in range(count):
        ok, frame = cap.read()
        if not ok:
            break

        padded = pad_border(frame, pad)
        hands = detect_hands(landmarker, padded)
        if len(hands) == 0:
            continue

        hits += 1
        gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
        score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if score > best_score:
            best_score = score
            best = padded
            best_hands = hands
            best_num = start + i

    cap.release()
    print(f"detected a hand in {hits} of {count} frames, best is frame {best_num}")
    return best, best_hands, best_num, best_score


def hand_points(hand, w, h):
    """MediaPipe's normalized landmarks as a (21, 2) array of pixels.

    Everything downstream works in pixels, and keeping it as one array means
    the live loop can smooth the landmarks across frames in a single step.
    """
    return np.array([[lm.x * w, lm.y * h] for lm in hand], dtype=float)


def palm_length(pts):
    """Wrist to middle knuckle. Scale reference that survives finger curl."""
    return np.linalg.norm(pts[9] - pts[0])


def nail_poses(pts):
    """Yield (name, fingertip, center, angle, box size) for each nail."""
    palm = palm_length(pts)

    for name, joint_id, tip_id, back_id, size in NAILS:
        joint = pts[joint_id]
        tip = pts[tip_id]
        v = tip - joint

        # the finger points at the camera, so this segment has collapsed in 2D
        if np.linalg.norm(v) < SHORT_FRAC * palm:
            v = tip - pts[back_id]

        length = np.linalg.norm(v)
        if length < 1.0:
            continue

        u = v / length
        samp_w = NAIL_GAIN * size * palm

        yield name, tip, tip + NAIL_OFFSET * samp_w * u, math.atan2(u[1], u[0]), samp_w


def crop_matrix(center, ang, samp_w):
    """Move the nail center to the origin, turn it upright, scale it to fit."""
    s = CROP_W / samp_w

    ori = np.array([[1, 0, -center[0]],
                    [0, 1, -center[1]],
                    [0, 0, 1]], dtype=float)
    rot = np.array([[math.cos(-ang), -math.sin(-ang), 0],
                    [math.sin(-ang), math.cos(-ang), 0],
                    [0, 0, 1]], dtype=float)
    sca = np.array([[s, 0, 0],
                    [0, s, 0],
                    [0, 0, 1]], dtype=float)
    cen = np.array([[1, 0, CROP_W / 2],
                    [0, 1, CROP_H / 2],
                    [0, 0, 1]], dtype=float)

    return np.matmul(cen, np.matmul(sca, np.matmul(rot, ori)))


def extract_crop(image, center, ang, samp_w):
    return cv2.warpAffine(image, crop_matrix(center, ang, samp_w)[:2], (CROP_W, CROP_H))


def mask_to_frame(mask, center, ang, samp_w, shape, out=None):
    """Put a crop-space mask back where the crop came from in the frame.

    Only the nail's own bounding box is touched. Warping the whole frame once
    per nail was the single biggest cost in the live loop, and the nail covers
    a fraction of a percent of it. Pass `out` to accumulate several nails into
    one mask without allocating a frame each time.
    """
    corners = box_corners(center, ang, samp_w)
    x0 = max(0, int(corners[:, 0].min()) - 2)
    x1 = min(shape[1], int(corners[:, 0].max()) + 3)
    y0 = max(0, int(corners[:, 1].min()) - 2)
    y1 = min(shape[0], int(corners[:, 1].max()) + 3)

    if out is None:
        out = np.zeros(shape[:2], dtype=np.uint8)
    if x1 <= x0 or y1 <= y0:
        return out

    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=float)
    back = np.matmul(shift, np.linalg.inv(crop_matrix(center, ang, samp_w)))

    piece = cv2.warpAffine(mask, back[:2], (x1 - x0, y1 - y0))
    np.maximum(out[y0:y1, x0:x1], piece, out=out[y0:y1, x0:x1])
    return out


def box_corners(center, ang, samp_w):
    samp_h = samp_w * CROP_H / CROP_W

    rot = np.array([[math.cos(ang), -math.sin(ang)],
                    [math.sin(ang), math.cos(ang)]], dtype=float)
    pts = np.array([[-samp_w / 2, -samp_h / 2],
                    [samp_w / 2, -samp_h / 2],
                    [samp_w / 2, samp_h / 2],
                    [-samp_w / 2, samp_h / 2]], dtype=float)

    return (np.matmul(pts, rot.T) + center).astype(np.int32)


if __name__ == "__main__":
    if not os.path.exists(MODEL):
        raise SystemExit(f"{MODEL} not found. See README.md for the download command.")

    landmarker = make_landmarker(MODEL)
    frame, hands, frame_num, sharpness = best_frame(SOURCE, FRAME_START, FRAME_COUNT, landmarker)
    if frame is None:
        raise SystemExit(f"no hand detected in {FRAME_COUNT} frames from {SOURCE}. "
                         f"Raise FRAME_COUNT, lower CONF, or use a clip with the whole hand in view.")

    h, w = frame.shape[:2]
    print(f"frame {frame_num}, {w}x{h}, sharpness {sharpness:.0f}, hands: {len(hands)}")

    vis = frame.copy()
    crops = []
    labels = []

    for hand_num, hand in enumerate(hands):
        for name, tip, center, ang, samp_w in nail_poses(hand_points(hand, w, h)):
            cv2.polylines(vis, [box_corners(center, ang, samp_w)], True, (0, 255, 0), 2)
            cv2.circle(vis, (round(tip[0]), round(tip[1])), 4, (0, 0, 255), -1)

            crops.append(extract_crop(frame, center, ang, samp_w))
            labels.append(f"{hand_num}_{name}")

    cv2.imwrite("P1_boxes.png", vis)
    print(f"nails cropped: {len(crops)}")

    if len(crops) > 0:
        strip = np.hstack([cv2.resize(c, (CROP_W * 3, CROP_H * 3), interpolation=cv2.INTER_NEAREST)
                           for c in crops])
        cv2.imwrite("P1_crops.png", strip)

        for name, crop in zip(labels, crops):
            cv2.imwrite(f"crop_{name}.png", crop)

        cv2.imshow("P1_crops", strip)

    cv2.imshow("P1_boxes", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
