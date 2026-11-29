"""Evaluate image segmentation on ALL labelled frames, including detector misses.

python evaluate_learned.py --frames eval/frames --masks eval/masks
Use representative raw footage; old make_eval.py selects detectable hands and
is unsuitable for measuring failure rates on close-ups or unusual poses.
"""
import argparse
import csv
from pathlib import Path
import time

import cv2
import numpy as np

from nail_model import NailDetector, MODEL


def scores(truth, guess):
    hit = np.count_nonzero(truth & guess)
    union = np.count_nonzero(truth | guess)
    tp, pp = np.count_nonzero(truth), np.count_nonzero(guess)
    return (hit/union if union else 1.0,
            hit/pp if pp else float(tp == 0),
            hit/tp if tp else float(pp == 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, default=Path('eval/frames'))
    parser.add_argument('--masks', type=Path, default=Path('eval/masks'))
    parser.add_argument('--output', type=Path, default=Path('eval/learned_results.csv'))
    parser.add_argument('--model', type=Path, default=MODEL)
    args = parser.parse_args()
    paths = sorted(args.frames.glob('*.png'))
    if not paths:
        parser.error(f'No PNG frames in {args.frames}')
    model = NailDetector(args.model)
    rows = []
    missing = 0
    for path in paths:
        mask_path = args.masks / path.name
        if not mask_path.is_file():
            missing += 1
            continue
        frame = cv2.imread(str(path))
        truth = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if frame is None or truth is None or frame.shape[:2] != truth.shape:
            raise ValueError(f'Unreadable or mismatched image/mask: {path.name}')
        start = time.perf_counter()
        detections = model.detect(frame)
        elapsed = (time.perf_counter()-start)*1000
        guess = np.zeros(truth.shape, bool)
        for detection in detections:
            guess |= detection.mask >= .5
        iou, precision, recall = scores(truth > 127, guess)
        rows.append(dict(file=path.name, iou=iou, precision=precision, recall=recall,
                         nails=len(detections), inference_ms=elapsed))
    if not rows:
        parser.error('No matching labelled masks found')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} labelled frames scored; {missing} unlabelled frames skipped.')
    for key in ('iou', 'precision', 'recall', 'inference_ms'):
        print(f'{key}: {np.mean([row[key] for row in rows]):.3f}')
    print(f'Wrote {args.output}. This measures segmentation, not temporal tracking.')


if __name__ == '__main__':
    main()
