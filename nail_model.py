"""Image-based nail instance segmentation, independent of hand landmarks.

Runtime is NumPy/OpenCV/ONNX Runtime; no PyTorch checkpoint is executed.
See MODEL_CARD.md for the source, license, and limitations.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent / "models" / "nails.onnx"


def refine_probability(frame, probability):
    """Guide a narrow mask boundary with local image edges; retain the model prior.

    Operates on the nail ROI only. A guided filter smooths coarse prototype
    stair-steps while allowing real image edges to stop that smoothing.
    It cannot recover a nail the network did not detect.
    """
    ys, xs = np.where(probability > .5)
    if len(xs) < 20:
        return probability
    radius = int(np.clip(round(np.sqrt(len(xs)) * .06), 2, 4))
    margin = 3 * radius + 2
    x0, x1 = max(0, xs.min()-margin), min(frame.shape[1], xs.max()+margin+1)
    y0, y1 = max(0, ys.min()-margin), min(frame.shape[0], ys.max()+margin+1)
    p = probability[y0:y1, x0:x1]
    guide = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    def box(value):
        return cv2.boxFilter(value, -1, (2*radius+1, 2*radius+1), borderType=cv2.BORDER_REFLECT)
    mean_i, mean_p = box(guide), box(p)
    variance = np.maximum(box(guide*guide)-mean_i*mean_i, 0)
    a = (box(guide*p)-mean_i*mean_p)/(variance+.001)
    refined = np.clip(box(a)*guide + box(mean_p-a*mean_i), 0, 1)
    area_ratio = np.count_nonzero(refined > .5)/len(xs)
    if not .75 <= area_ratio <= 1.25:
        return probability
    out = probability.copy()
    out[y0:y1, x0:x1] = refined
    return out


@dataclass
class Detection:
    mask: np.ndarray  # float32 probability in original image coordinates
    confidence: float
    can_start: bool = True


class NailDetector:
    def __init__(self, model=MODEL, confidence=0.45):
        import onnxruntime as ort

        if not Path(model).is_file():
            raise FileNotFoundError(f"Nail model missing: {model}. See README.md.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[-1])
        self.confidence = confidence
        self.view = 0
        self.focus_box = None
        self.focus_shape = None

    def update_focus(self, detections, shape):
        accepted = [d.mask for d in detections if d.confidence >= self.confidence]
        self.focus_shape = shape[:2]
        self.focus_box = None
        if not accepted:
            return
        projected_area = np.mean([np.count_nonzero(mask > .5) for mask in accepted]) * (self.size/max(shape[:2]))**2
        if projected_area >= 700:
            return  # already enough model resolution; avoid unnecessary view changes
        union = np.maximum.reduce(accepted)
        ys, xs = np.where(union > .5)
        if not len(xs):
            return
        h, w = shape[:2]
        cx, cy = (xs.min()+xs.max())/2, (ys.min()+ys.max())/2
        # Keep surrounding fingers/context: tight single-nail crops are outside
        # this model's reliable operating range.
        bw = max(192, (xs.max()-xs.min()+1)*1.6+48)
        bh = max(192, (ys.max()-ys.min()+1)*1.6+48)
        box = (max(0, int(cx-bw/2)), max(0, int(cy-bh/2)),
               min(w, int(cx+bw/2)+1), min(h, int(cy+bh/2)+1))
        if (box[2]-box[0])*(box[3]-box[1]) < .7*w*h:
            self.focus_box = box

    def detect_live(self, frame):
        # Different views on successive inferences improve orientation/scale
        # coverage without doing four model passes on every camera frame.
        step = self.view % 6
        ordinary_view = self.view % 4
        self.view += 1
        # Weak detections are evidence for an EXISTING track, not permission to
        # paint a new object. NailTracker applies the stronger acquisition gate.
        threshold = min(self.confidence, 0.25)
        if self.focus_box is None or self.focus_shape != frame.shape[:2]:
            detections = self.detect(frame, view=ordinary_view, threshold=threshold)
            self.update_focus(detections, frame.shape)
            return detections
        if step in (3, 5) and self.focus_box is not None and self.focus_shape == frame.shape[:2]:
            x0, y0, x1, y1 = self.focus_box
            detections = self.detect(frame[y0:y1, x0:x1], view=0 if step == 3 else 1,
                                     threshold=threshold)
            for detection in detections:
                full = np.zeros(frame.shape[:2], np.float32)
                full[y0:y1, x0:x1] = detection.mask
                detection.mask = full
                detection.can_start = False
            return detections
        view = (0, 1, 2, 0, 3, 1)[step]
        detections = self.detect(frame, view=view, threshold=threshold)
        self.update_focus(detections, frame.shape)
        return detections

    def detect(self, frame, view=0, threshold=None):
        turns, padding = ((0, 0), (1, 0), (0, .25), (3, .25))[view % 4]
        rotated = np.rot90(frame, turns).copy() if turns else frame
        h, w = rotated.shape[:2]
        dy, dx = round(h * padding), round(w * padding)
        padded = cv2.copyMakeBorder(rotated, dy, dy, dx, dx, cv2.BORDER_CONSTANT,
                                    value=(114, 114, 114)) if padding else rotated
        detections = self._detect(padded) if threshold is None else self._detect(padded, threshold)
        for detection in detections:
            cropped = detection.mask[dy:dy+h, dx:dx+w]
            detection.mask = np.ascontiguousarray(np.rot90(cropped, -turns))
        return detections

    def _detect(self, frame, threshold=None):
        threshold = self.confidence if threshold is None else threshold
        h, w = frame.shape[:2]
        ratio = min(self.size / w, self.size / h)
        nw, nh = round(w * ratio), round(h * ratio)
        left, top = (self.size - nw) // 2, (self.size - nh) // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))
        blob = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None],
                                    dtype=np.float32) / 255.0
        prediction, proto = self.session.run(None, {self.input_name: blob})
        prediction, proto = prediction[0].T, proto[0]
        nm, mh, mw = proto.shape
        nc = prediction.shape[1] - 4 - nm
        scores = prediction[:, 4:4 + nc].max(axis=1)
        keep = scores >= threshold
        prediction, scores = prediction[keep], scores[keep]
        if len(prediction) == 0:
            return []
        boxes = prediction[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        selected = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(),
                                              threshold, 0.45)).reshape(-1)[:10]
        # Decode all selected instances in one matrix multiply. Avoid rebuilding
        # a full integer coordinate grid for every nail on every inference.
        logits_batch = prediction[selected, 4 + nc:] @ proto.reshape(nm, -1)
        out = []
        for i, logits in zip(selected, logits_batch):
            probability = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
            probability = cv2.resize(probability.reshape(mh, mw), (self.size, self.size))
            x, y, bw, bh = boxes[i]
            # Suppress other objects encoded in the shared prototype image.
            x0, x1 = np.clip(np.ceil([x, x+bw]).astype(int), 0, self.size)
            y0, y1 = np.clip(np.ceil([y, y+bh]).astype(int), 0, self.size)
            probability[:y0] = 0
            probability[y1:] = 0
            probability[:, :x0] = 0
            probability[:, x1:] = 0
            probability = cv2.resize(probability[top:top + nh, left:left + nw], (w, h))
            binary = np.uint8(probability >= 0.5)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
            if count <= 1:
                continue
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            if stats[largest, cv2.CC_STAT_AREA] < 12:
                continue
            support = cv2.dilate(np.uint8(labels == largest), np.ones((3, 3), np.uint8))
            refined = refine_probability(frame, (probability * support).astype(np.float32))
            out.append(Detection(refined, float(scores[i])))
        return out
