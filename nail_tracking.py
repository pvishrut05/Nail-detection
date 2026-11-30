"""Motion-compensated nail masks with bounded, confidence-checked persistence."""
from collections import deque
from dataclasses import dataclass
from threading import Thread
from queue import Queue, Empty, Full
import time

import cv2
import numpy as np

from nail_model import Detection


@dataclass
class Motion:
    map_x: np.ndarray
    map_y: np.ndarray
    reliable: np.ndarray

    def warp(self, mask):
        return cv2.remap(mask, self.map_x, self.map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)


class OpticalMotion:
    def __init__(self):
        self.previous = None
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.flow.setUseSpatialPropagation(True)

    def update(self, frame):
        h, w = frame.shape[:2]
        # Half resolution keeps motion estimation cheap; masks retain full resolution.
        gray = cv2.cvtColor(cv2.resize(frame, (max(16, w // 2), max(16, h // 2))),
                            cv2.COLOR_BGR2GRAY)
        if self.previous is None or self.previous.shape != gray.shape:
            self.previous = gray
            return None
        backward = self.flow.calc(gray, self.previous, None)
        forward = self.flow.calc(self.previous, gray, None)
        sh, sw = gray.shape
        gx, gy = np.meshgrid(np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32))
        bx, by = gx + backward[:, :, 0], gy + backward[:, :, 1]
        inverse = cv2.remap(forward, bx, by, cv2.INTER_LINEAR)
        error = np.linalg.norm(backward + inverse, axis=2)
        old = cv2.remap(self.previous, bx, by, cv2.INTER_LINEAR)
        difference = gray.astype(np.float32) - old.astype(np.float32)
        # Camera auto-exposure changes are not object motion/occlusion. Remove
        # only a bounded global brightness offset before testing local residuals.
        exposure = np.clip(np.median(difference), -25, 25)
        difference = np.abs(difference - exposure)
        valid = (error < 1.8) & (difference < 38) & (bx >= 0) & (by >= 0) & (bx < sw-1) & (by < sh-1)
        full = cv2.resize(backward, (w, h))
        x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        motion = Motion(x + full[:, :, 0] * w / sw, y + full[:, :, 1] * h / sh,
                        cv2.resize(valid.astype(np.float32), (w, h)))
        self.previous = gray
        return motion


@dataclass
class Track:
    mask: np.ndarray
    confidence: float
    last_seen: float
    weak_since: float | None = None
    flow_supported: bool = False
    anchor: np.ndarray | None = None
    anchor_id: int = -1


class NailTracker:
    def __init__(self, max_age=0.55, acquire_confidence=0.45):
        self.tracks = {}
        self.next_id = 0
        self.max_age = max_age
        self.history = deque(maxlen=24)
        self.min_source_id = 0
        self.acquire_confidence = acquire_confidence
        self.transforms = {}
        self.current_frame_id = 0

    def anchor_track(self, track):
        track.anchor = track.mask.copy()
        track.anchor_id = self.current_frame_id

    def lifetime(self, track):
        # Extra persistence is earned by reliable motion, never by a fixed
        # "hold forever" timer. Semantic confirmation is still required.
        return max(self.max_age, 0.9) if track.flow_supported else self.max_age

    def reset(self, min_source_id=0):
        self.tracks.clear()
        self.history.clear()
        self.min_source_id = min_source_id
        self.transforms.clear()

    def advance(self, frame_id, now, motion):
        self.current_frame_id = frame_id
        self.history.append((frame_id, motion))
        active_anchors = {track.anchor_id for track in self.tracks.values()}
        self.transforms = {key: value for key, value in self.transforms.items() if key in active_anchors}
        if motion is not None:
            for anchor_id in active_anchors:
                previous = self.transforms.get(anchor_id)
                if previous is None:
                    self.transforms[anchor_id] = (motion.map_x, motion.map_y)
                else:
                    self.transforms[anchor_id] = tuple(
                        cv2.remap(axis, motion.map_x, motion.map_y, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
                        for axis in previous)
        for key, track in list(self.tracks.items()):
            if motion is not None:
                old_area = np.count_nonzero(track.mask > .5)
                if track.anchor is None:
                    track.anchor = track.mask.copy()
                mx, my = self.transforms[track.anchor_id]
                # Compose coordinates, not repeatedly blurred probability masks.
                # Tracks confirmed together share the same accumulated transform.
                track.mask = cv2.remap(track.anchor, mx, my, cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT)
                inside = track.mask > 0.5
                quality = float(motion.reliable[inside].mean()) if inside.any() else 0.0
                ratio = np.count_nonzero(inside) / max(old_area, 1)
                track.flow_supported = quality >= .8 and .75 < ratio < 1.35
                if quality < 0.55:
                    if track.weak_since is None:
                        track.weak_since = now
                else:
                    track.weak_since = None
            else:
                track.flow_supported = False
            if (now - track.last_seen > self.lifetime(track) or
                    (track.weak_since is not None and now - track.weak_since > 0.10) or
                    np.count_nonzero(track.mask > 0.5) < 12):
                del self.tracks[key]

    def incorporate(self, detections, source_id, source_time, now):
        # An asynchronous result is in an older frame's coordinates. Warp it through
        # every intervening flow field before associating it with current masks.
        if source_id < self.min_source_id or now - source_time > self.max_age:
            return
        if self.history and source_id < self.history[0][0] - 1:
            return
        aligned = []
        for detection in detections:
            mask = detection.mask
            valid = True
            for frame_id, motion in self.history:
                if frame_id > source_id and motion is not None:
                    mask = motion.warp(mask)
                    inside = mask > 0.5
                    if not inside.any() or motion.reliable[inside].mean() < 0.45:
                        valid = False
                        break
            if valid and np.count_nonzero(mask > 0.5) >= 12:
                aligned.append(Detection(mask, detection.confidence, getattr(detection, 'can_start', True)))

        unmatched = set(self.tracks)
        for detection in sorted(aligned, key=lambda d: d.confidence, reverse=True):
            foreground = detection.mask > 0.5
            weak = detection.confidence < self.acquire_confidence or not detection.can_start
            best_key, best_iou = None, 0.50 if weak else 0.15
            for key in unmatched:
                previous = self.tracks[key].mask > 0.5
                if weak:
                    ratio = np.count_nonzero(foreground)/max(1, np.count_nonzero(previous))
                    if not .65 <= ratio <= 1.5:
                        continue
                union = np.count_nonzero(foreground | previous)
                iou = np.count_nonzero(foreground & previous) / max(1, union)
                if iou > best_iou:
                    best_key, best_iou = key, iou
            if best_key is not None:
                track = self.tracks[best_key]
                # Blend only agreeing, motion-aligned outlines, never fixed positions.
                weight = 0.30 if best_iou > 0.75 else (0.55 if best_iou > 0.55 else 1.0)
                if weak:
                    weight = min(weight, .20)
                track.mask = weight * detection.mask + (1 - weight) * track.mask
                track.last_seen = source_time
                track.confidence = detection.confidence
                track.weak_since = None
                self.anchor_track(track)
                unmatched.remove(best_key)
            elif not weak:
                # A fragmented duplicate should not create another coat on the
                # same nail while the original instance is still tracked.
                duplicate = any(
                    np.count_nonzero(foreground & (track.mask > .5)) /
                    max(1, min(np.count_nonzero(foreground), np.count_nonzero(track.mask > .5))) > .65
                    for track in self.tracks.values())
                if not duplicate:
                    track = Track(detection.mask, detection.confidence, source_time)
                    self.anchor_track(track)
                    self.tracks[self.next_id] = track
                    self.next_id += 1

    def masks(self, now):
        result = []
        for track in self.tracks.values():
            age = now - track.last_seen
            fade = np.clip((self.lifetime(track) - age) / 0.15, 0, 1)
            result.append((track.mask, float(fade)))
        return result


class DetectorWorker:
    """One inference in flight; replace queued input instead of growing latency."""
    def __init__(self, detector):
        self.detector = detector
        self.inputs = Queue(maxsize=1)
        self.results = Queue(maxsize=1)
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            item = self.inputs.get()
            if item is None:
                return
            frame_id, stamp, frame = item
            try:
                start = time.perf_counter()
                detect = getattr(self.detector, 'detect_live', self.detector.detect)
                value = (frame_id, stamp, detect(frame), time.perf_counter() - start)
            except Exception as error:
                value = error
            self._replace(self.results, value)

    @staticmethod
    def _replace(queue, value):
        try:
            queue.put_nowait(value)
        except Full:
            try:
                queue.get_nowait()
            except Empty:
                pass
            queue.put_nowait(value)

    def submit(self, frame_id, stamp, frame):
        self._replace(self.inputs, (frame_id, stamp, frame.copy()))

    def poll(self):
        try:
            value = self.results.get_nowait()
        except Empty:
            return None
        if isinstance(value, Exception):
            raise RuntimeError("Nail inference failed") from value
        return value

    def close(self):
        self._replace(self.inputs, None)
        self.thread.join(timeout=5)
