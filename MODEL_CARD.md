# Nail segmentation model

- Author/source: **mnemic**, [nails_seg_yolov8](https://huggingface.co/mnemic/nails_seg_yolov8).
- Source file: `nails_seg_s_yolov8_v1.pt`.
- Pinned revision: `187ebf22c110e38d4f9f60ff2b04b29629cff11c`.
- Source license as declared by the model author: **CC BY 4.0**.
- Training data identified by author: [Personal Projects / Nails Segmentation](https://universe.roboflow.com/personal-projects-1p7ko/nails-segmentation).
- Architecture: YOLOv8s instance segmentation; one class, Nail.
- Source SHA-256: `99b7d1c6ceb4bde32d80fe7ae8c8eb809c27d99b55cf9db54b6692afe68f4070`.
- Local modification: exported to float32 ONNX, opset 17, fixed 640x640 input.
  No retraining or claimed accuracy improvement of the model weights.
- Supplied ONNX SHA-256: `80c522e23011507ceabc82dc83f0c5c4002db66ec3320c4fb4e6a7054e7947a4`.
- Export tooling: Ultralytics 8.4.221, PyTorch 2.15.0, ONNX 1.23.2.
  Ultralytics tooling is licensed AGPL-3.0; see its upstream license.
  Live inference uses ONNX Runtime and does not import Ultralytics or PyTorch.

The model's example/training data is not a substitute for validation on your
camera and hands. Extreme close-ups and occlusions remain known failure cases.

## Recreate the ONNX file

From the project root, preferably using a separate export virtual environment:

```bash
python -m pip install -r requirements-model-export.txt
python tools/export_model.py
```

The exporter downloads the pinned source, checks its SHA-256, uses PyTorch's
restricted weights-only loader with known model classes, and writes
`models/nails.onnx`. Download and export require internet access and more disk
space than live inference. Generated ONNX bytes may differ across tool versions;
the supplied file's hash above identifies the exact artifact tested here.
