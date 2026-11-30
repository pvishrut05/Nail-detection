"""Sample RAW footage for manual nail annotation, not automatic training labels.

python collect_frames.py recordings/example_raw.mp4 --every 1 --limit 60
python label_nails.py

Use different recording sessions for training and final evaluation. Adjacent
frames of the same recording are not an independent validation set.
"""
import argparse
import hashlib
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--out', type=Path, default=Path('eval/frames'))
    parser.add_argument('--every', type=float, default=1.0, help='Seconds between samples')
    parser.add_argument('--limit', type=int, default=60)
    args = parser.parse_args()
    if args.every <= 0 or args.limit < 1:
        parser.error('every must be positive; limit must be >=1')
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        parser.error(f'Could not open {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        parser.error('Video has no valid frame rate')
    stride = max(1, round(args.every*fps))
    session = hashlib.sha256(str(args.video.resolve()).encode()).hexdigest()[:8]
    args.out.mkdir(parents=True, exist_ok=True)
    count = index = 0
    try:
        while count < args.limit:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                name = f'{args.video.stem}_{session}_{index:06d}.png'
                path = args.out / name
                if not path.exists() and not cv2.imwrite(str(path), frame):
                    raise RuntimeError(f'Could not save {path}')
                count += 1
            index += 1
    finally:
        cap.release()
    print(f'{count} frames available in {args.out}. Draw the actual visible nail outlines before training.')


if __name__ == '__main__':
    main()
