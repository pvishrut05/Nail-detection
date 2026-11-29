"""Sweep NAIL_GAIN and NAIL_OFFSET over one frame and tile the results.

One run shows every combination at once, so the constants in nail_landmarks.py
can be read off a single picture instead of edited and re-run one at a time.
"""

import cv2
import numpy as np

import nail_landmarks as nl

GAINS = [1.3, 1.5, 1.8]
OFFSETS = [-0.18, -0.10, -0.02]
TILE_W = 360


def draw_boxes(image, hands, gain, offset):
    nl.NAIL_GAIN = gain
    nl.NAIL_OFFSET = offset

    h, w = image.shape[:2]
    vis = image.copy()

    for hand in hands:
        for name, tip, center, ang, samp_w in nl.nail_poses(nl.hand_points(hand, w, h)):
            cv2.polylines(vis, [nl.box_corners(center, ang, samp_w)], True, (0, 255, 0), 3)
            cv2.circle(vis, (round(tip[0]), round(tip[1])), 5, (0, 0, 255), -1)

    label = f"gain {gain:.1f}  offset {offset:+.2f}"
    cv2.putText(vis, label, (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
    cv2.putText(vis, label, (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

    scale = TILE_W / vis.shape[1]
    return cv2.resize(vis, (TILE_W, round(vis.shape[0] * scale)))


landmarker = nl.make_landmarker(nl.MODEL)
frame, hands, frame_num, sharpness = nl.best_frame(nl.SOURCE, nl.FRAME_START, nl.FRAME_COUNT, landmarker)
if frame is None:
    raise SystemExit(f"no hand detected in {nl.FRAME_COUNT} frames from {nl.SOURCE}")

print(f"tuning on frame {frame_num}, hands: {len(hands)}")

grid = np.vstack([np.hstack([draw_boxes(frame, hands, gain, offset) for gain in GAINS])
                  for offset in OFFSETS])

cv2.imwrite("P1_tune.png", grid)
print("wrote P1_tune.png")

cv2.imshow("P1_tune", grid)
cv2.waitKey(0)
cv2.destroyAllWindows()
