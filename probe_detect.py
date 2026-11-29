"""Which frames, confidences and paddings does MediaPipe detect a hand in?

Kept as a diagnostic: when a clip finds nothing, this says whether the cause
is the framing, the confidence threshold or the resolution.
"""

import cv2

import nail_landmarks as nl

FRAMES = [0, 15, 30, 60, 90, 120, 150]
CONFS = [0.50, 0.30, 0.10]
PADS = [0.00, 0.25, 0.50]
WIDTHS = [0, 640, 480]


def grab(path, num):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, num)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return frame


def variant(image, pad, width):
    out = image
    if pad > 0:
        out = nl.pad_border(out, pad)
    if width > 0:
        scale = width / out.shape[1]
        out = cv2.resize(out, (width, round(out.shape[0] * scale)))
    return out


frames = {}
for num in FRAMES:
    f = grab(nl.SOURCE, num)
    if f is not None:
        frames[num] = f

print(f"{len(frames)} frames loaded from {nl.SOURCE}")
print(f"{'conf':>5} {'pad':>5} {'width':>6}  " + " ".join(f"f{n:<4}" for n in frames))

best = None
for conf in CONFS:
    landmarker = nl.make_landmarker(nl.MODEL, conf)
    for pad in PADS:
        for width in WIDTHS:
            counts = []
            for num, frame in frames.items():
                hands = nl.detect_hands(landmarker, variant(frame, pad, width))
                counts.append(len(hands))
                if len(hands) > 0 and best is None:
                    best = (conf, pad, width, num)
            shown = "   ".join(f"{c:<3}" for c in counts)
            print(f"{conf:>5.2f} {pad:>5.2f} {width if width else 'full':>6}  {shown}")

if best is None:
    raise SystemExit("no hands detected in any variant")

conf, pad, width, num = best
print(f"\nfirst hit: conf {conf}, pad {pad}, width {width if width else 'full'}, frame {num}")

landmarker = nl.make_landmarker(nl.MODEL, conf)
image = variant(frames[num], pad, width)
hands = nl.detect_hands(landmarker, image)

h, w = image.shape[:2]
vis = image.copy()
for hand in hands:
    for lm in hand:
        cv2.circle(vis, (round(lm.x * w), round(lm.y * h)), 4, (0, 255, 0), -1)

cv2.imwrite("P1_probe.png", vis)
print("wrote P1_probe.png")
