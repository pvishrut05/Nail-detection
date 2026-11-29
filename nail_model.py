"""Image-based nail instance segmentation, independent of hand landmarks.

Runtime is NumPy/OpenCV/ONNX Runtime; no PyTorch checkpoint is executed.
See MODEL_CARD.md for the source, license, and limitations.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent / "models" / "nails.onnx"


@dataclass
class Detection:
    mask: np.ndarray  # float32 probability in original image coordinates
    confidence: float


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

    def detect_live(self, frame):
        # Different views on successive inferences improve orientation/scale
        # coverage without doing four model passes on every camera frame.
        view = self.view
        self.view = (self.view + 1) % 4
        return self.detect(frame, view=view)

    def detect(self, frame, view=0):
        turns, padding = ((0, 0), (1, 0), (0, .25), (3, .25))[view % 4]
        rotated = np.rot90(frame, turns).copy() if turns else frame
        h, w = rotated.shape[:2]
        dy, dx = round(h * padding), round(w * padding)
        padded = cv2.copyMakeBorder(rotated, dy, dy, dx, dx, cv2.BORDER_CONSTANT,
                                    value=(114, 114, 114)) if padding else rotated
        detections = self._detect(padded)
        for detection in detections:
            cropped = detection.mask[dy:dy+h, dx:dx+w]
            detection.mask = np.ascontiguousarray(np.rot90(cropped, -turns))
        return detections

    def _detect(self, frame):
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
        keep = scores >= self.confidence
        prediction, scores = prediction[keep], scores[keep]
        if len(prediction) == 0:
            return []
        boxes = prediction[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        selected = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(),
                                              self.confidence, 0.45)).reshape(-1)[:10]
        out = []
        for i in selected:
            logits = prediction[i, 4 + nc:] @ proto.reshape(nm, -1)
            probability = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
            probability = cv2.resize(probability.reshape(mh, mw), (self.size, self.size))
            x, y, bw, bh = boxes[i]
            # Suppress other objects encoded in the shared prototype image.
            xx, yy = np.meshgrid(np.arange(self.size), np.arange(self.size))
            probability *= (xx >= x) & (xx < x + bw) & (yy >= y) & (yy < y + bh)
            probability = cv2.resize(probability[top:top + nh, left:left + nw], (w, h))
            binary = np.uint8(probability >= 0.5)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
            if count <= 1:
                continue
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            if stats[largest, cv2.CC_STAT_AREA] < 12:
                continue
            support = cv2.dilate(np.uint8(labels == largest), np.ones((3, 3), np.uint8))
            out.append(Detection((probability * support).astype(np.float32), float(scores[i])))
        return out
