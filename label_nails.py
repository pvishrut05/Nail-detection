"""Paint the ground-truth nail masks for the evaluation frames.

    python label_nails.py

Walks eval/frames, skipping any frame already labelled, and writes a binary
mask per frame into eval/masks under the same name. White is nail, black is
everything else.

Mouse: drag to paint, right-drag to erase.
Keys:  [ ] brush size, u undo, c clear, n save and next, b back,
       s save without moving, h hide the overlay, q save and quit.

Paint every nail you can see, including the parts of one that a finger
overlaps. Leave out any nail you cannot actually see, however sure you are
that it is there: the mask is what the methods are judged against, so
guessing at a hidden nail punishes a method for being right.
"""

import glob
import os

import cv2
import numpy as np

EVAL_DIR = "eval"
VIEW = 1.6
BRUSH = 9
UNDO_DEPTH = 24
TINT = (60, 220, 60)


def frame_list():
    paths = sorted(glob.glob(os.path.join(EVAL_DIR, "frames", "*.png")))
    if len(paths) == 0:
        raise SystemExit(f"no frames in {EVAL_DIR}/frames. Run make_eval.py first.")
    return paths


def mask_path(frame_path):
    return os.path.join(EVAL_DIR, "masks", os.path.basename(frame_path))


def load_mask(frame_path, shape):
    existing = mask_path(frame_path)
    if os.path.exists(existing):
        found = cv2.imread(existing, cv2.IMREAD_GRAYSCALE)
        if found is not None and found.shape == shape:
            return np.uint8(found > 127) * 255
    return np.zeros(shape, dtype=np.uint8)


def overlay(frame, mask, brush, where, index, total, name, shown):
    view = cv2.resize(frame, (round(frame.shape[1] * VIEW), round(frame.shape[0] * VIEW)))

    if shown:
        big = cv2.resize(mask, (view.shape[1], view.shape[0]), interpolation=cv2.INTER_NEAREST)
        paint = np.zeros_like(view)
        paint[big > 0] = TINT
        view = cv2.addWeighted(view, 1.0, paint, 0.45, 0)

        edges, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view, edges, -1, (255, 255, 255), 1)

    if where is not None:
        cv2.circle(view, where, max(1, round(brush * VIEW)), (255, 255, 255), 1)

    done = 100.0 * (mask > 0).mean()
    text = f"{index + 1}/{total}  {name}  brush {brush}  painted {done:.1f}%"
    cv2.rectangle(view, (0, 0), (view.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(view, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    return view


def main():
    paths = frame_list()
    os.makedirs(os.path.join(EVAL_DIR, "masks"), exist_ok=True)

    start = 0
    for i, path in enumerate(paths):
        if not os.path.exists(mask_path(path)):
            start = i
            break

    index = start
    brush = BRUSH
    shown = True
    state = {"paint": 0, "where": None, "undo": []}

    frame = cv2.imread(paths[index])
    mask = load_mask(paths[index], frame.shape[:2])

    def stroke(x, y, value):
        cv2.circle(mask, (round(x / VIEW), round(y / VIEW)), brush, value, -1)

    def on_mouse(event, x, y, flags, param):
        state["where"] = (x, y)

        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            state["undo"].append(mask.copy())
            del state["undo"][:-UNDO_DEPTH]
            state["paint"] = 255 if event == cv2.EVENT_LBUTTONDOWN else 1
            stroke(x, y, 255 if state["paint"] == 255 else 0)
        elif event == cv2.EVENT_MOUSEMOVE and state["paint"]:
            stroke(x, y, 255 if state["paint"] == 255 else 0)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            state["paint"] = 0

    cv2.namedWindow("label nails")
    cv2.setMouseCallback("label nails", on_mouse)

    def save():
        cv2.imwrite(mask_path(paths[index]), mask)

    def move(step):
        nonlocal index, frame, mask
        save()
        index = max(0, min(len(paths) - 1, index + step))
        frame = cv2.imread(paths[index])
        mask = load_mask(paths[index], frame.shape[:2])
        state["undo"].clear()

    while True:
        cv2.imshow("label nails", overlay(frame, mask, brush, state["where"],
                                          index, len(paths),
                                          os.path.basename(paths[index]), shown))
        key = cv2.waitKey(16) & 0xFF

        if key == ord("q"):
            save()
            break
        elif key == ord("n"):
            move(1)
        elif key == ord("b"):
            move(-1)
        elif key == ord("s"):
            save()
            print(f"saved {os.path.basename(paths[index])}")
        elif key == ord("["):
            brush = max(1, brush - 2)
        elif key == ord("]"):
            brush = min(60, brush + 2)
        elif key == ord("c"):
            state["undo"].append(mask.copy())
            mask[:] = 0
        elif key == ord("h"):
            shown = not shown
        elif key == ord("u") and len(state["undo"]) > 0:
            mask[:] = state["undo"].pop()

    cv2.destroyAllWindows()
    labelled = len(glob.glob(os.path.join(EVAL_DIR, "masks", "*.png")))
    print(f"{labelled} of {len(paths)} frames labelled")


if __name__ == "__main__":
    main()
