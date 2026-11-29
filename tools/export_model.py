import importlib
import torch
from ultralytics.engine.exporter import Exporter
from pathlib import Path
import hashlib
import urllib.request
root=Path(__file__).resolve().parents[1]
path=root/'models'/'source.pt'
path.parent.mkdir(parents=True, exist_ok=True)
url='https://huggingface.co/mnemic/nails_seg_yolov8/resolve/187ebf22c110e38d4f9f60ff2b04b29629cff11c/nails_seg_s_yolov8_v1.pt'
if not path.exists():
    urllib.request.urlretrieve(url,path)
expected='99b7d1c6ceb4bde32d80fe7ae8c8eb809c27d99b55cf9db54b6692afe68f4070'
if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
    raise ValueError('Checkpoint hash mismatch; refusing to load')
# Only resolve the known torch/Ultralytics classes reported by the static scan.
names=torch.serialization.get_unsafe_globals_in_checkpoint(path)
allowed=[]
for name in names:
    if name == 'builtins.getattr':
        allowed.append(getattr)
    elif name.startswith(('torch.nn.modules.', 'ultralytics.nn.', 'ultralytics.utils.')):
        module,attr=name.rsplit('.',1)
        allowed.append(getattr(importlib.import_module(module),attr))
    else:
        raise ValueError(f'Unexpected checkpoint global: {name}')
with torch.serialization.safe_globals(allowed):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
model=ckpt['model'].float().eval()
model.args={**ckpt.get('train_args',{}), 'task':'segment'}
model.pt_path=str(path)
model.task='segment'
print(model.names)
Exporter(overrides={'format':'onnx','imgsz':640,'opset':17,'simplify':False,'device':'cpu','batch':1})(model=model)

path.with_suffix(".onnx").replace(path.parent/"nails.onnx")
