"""PyTorch reference predictions with the repository's own model code and evaluation transform.
Usage: python -I tests/reference.py REPO CKPT OUT.json FILE [FILE ...]   (PNG/JPEG/DICOM)"""
import json, sys, numpy as np, torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
repo, ckpt, out, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
sys.path.insert(0, repo)
from models.model_zoo import rsna_baevit
import yaml
cfg = yaml.safe_load(open(f'{repo}/configs/baevit.yaml'))['MI']
LABEL_MEAN, LABEL_STD = 118.9484375, 50.01946962242396

class Regressor(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.model = rsna_baevit(num_classes=0); self.linear = torch.nn.Linear(576, 1)
    def forward(self, x): return self.linear(self.model(x))
model = Regressor(); sd = torch.load(ckpt, map_location='cpu', weights_only=True)['model']; model.load_state_dict(sd, strict=True); model.eval()
t = transforms.Compose([transforms.Resize(585, interpolation=InterpolationMode.BICUBIC), transforms.CenterCrop(512),
                        transforms.ToTensor(), transforms.Normalize(cfg['IMAGE_MEAN'], cfg['IMAGE_STD'])])

def load(path):
    if open(path, 'rb').read(132)[128:] != b'DICM': return Image.open(path).convert('RGB')
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut
    ds = pydicom.dcmread(path); a = ds.pixel_array; x = apply_modality_lut(a, ds)
    if 'VOILUTSequence' in ds: y = apply_voi_lut(x, ds, index=0) / (2 ** ds.VOILUTSequence[0].LUTDescriptor[2] - 1)
    elif 'WindowCenter' in ds: raise SystemExit('window-only reference not implemented')
    else: y = (x - x.min()) / max(float(x.max() - x.min()), 1)
    shape = str(ds.get('PresentationLUTShape', '')).upper()
    if (shape == 'INVERSE') if shape else ds.PhotometricInterpretation == 'MONOCHROME1': y = 1 - y
    return Image.fromarray(np.floor(np.clip(y, 0, 1) * 255 + 0.5).astype(np.uint8)).convert('RGB')

res = {}
with torch.no_grad():
    for f in files:
        x = t(load(f))[None]
        res[f.split('/')[-1]] = {s: float(model((x, torch.tensor([[m, 1 - m]], dtype=torch.float32)))[0, 0] * LABEL_STD + LABEL_MEAN) for s, m in (('male', 1), ('female', 0))}
json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res)[:300])
