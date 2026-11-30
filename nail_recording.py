"""Paired raw/rendered recording for reproducible debugging and future labels."""
import csv
from pathlib import Path

import cv2


class PairedRecorder:
    def __init__(self, path, fps, raw_shape, shown_shape):
        self.path = Path(path)
        self.raw_path = self.path.with_name(self.path.stem + '_raw' + self.path.suffix)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rendered = self.raw = self.timestamps = None
        self.count = 0
        try:
            code = cv2.VideoWriter_fourcc(*'mp4v')
            self.rendered = cv2.VideoWriter(str(self.path), code, fps, (shown_shape[1], shown_shape[0]))
            self.raw = cv2.VideoWriter(str(self.raw_path), code, fps, (raw_shape[1], raw_shape[0]))
            if not self.rendered.isOpened() or not self.raw.isOpened():
                raise RuntimeError(f'Could not create paired recording: {self.path}')
            self.timestamps = self.path.with_suffix('.csv').open('w', newline='')
            self.csv = csv.writer(self.timestamps)
            self.csv.writerow(['frame', 'timestamp_seconds'])
        except Exception:
            self.release()
            raise

    def write(self, raw, shown, stamp):
        self.raw.write(raw)
        self.rendered.write(shown)
        self.csv.writerow([self.count, f'{stamp:.6f}'])
        self.count += 1

    def release(self):
        if self.raw is not None:
            self.raw.release()
        if self.rendered is not None:
            self.rendered.release()
        if self.timestamps is not None:
            self.timestamps.close()
