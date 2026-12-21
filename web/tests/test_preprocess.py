"""Check site/js/preprocess.js against the repository's eval transforms (torchvision + Pillow): the center crop,
and the ten multi-crops (same crop positions as predict.py, pixels compared with torchvision Resize + Pad + crop).
Usage: python -I tests/test_preprocess.py IMAGE [IMAGE ...]   (run from the project root)"""
import json, subprocess, sys, tempfile, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from predict import multi_crop_offsets, MULTI_CROP_RESIZE, MULTI_CROP_PADDING
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
ref_t = transforms.Compose([transforms.Resize(585, interpolation=InterpolationMode.BICUBIC), transforms.CenterCrop(512)])
multi_t = transforms.Compose([transforms.Resize(MULTI_CROP_RESIZE, interpolation=InterpolationMode.BICUBIC), transforms.Pad(MULTI_CROP_PADDING)])
bad = 0
with tempfile.TemporaryDirectory() as d:
    for f in sys.argv[1:]:
        im = Image.open(f)
        ref = np.asarray(ref_t(im.convert('RGB')))[..., 0]          # default_loader -> RGB; channels identical for gray
        g = np.asarray(im.convert('L')); raw = os.path.join(d, 'in.raw'); g.tofile(raw)
        out = os.path.join(d, 'out.raw')
        subprocess.run(['node', 'tests/preprocess_cli.mjs', raw, str(g.shape[1]), str(g.shape[0]), out], check=True)
        js = np.fromfile(out, np.uint8).reshape(512, 512)
        diff = np.abs(js.astype(int) - ref.astype(int)); bad += int(diff.max() > 0)
        # multi-crop: same offsets from the JS generator and the Python one, identical pixels
        boxes = json.loads(subprocess.run(['node', 'tests/preprocess_cli.mjs', raw, str(g.shape[1]), str(g.shape[0]), out, 'multi'], check=True, capture_output=True, text=True).stdout)
        base = multi_t(im.convert('RGB')); p = MULTI_CROP_PADDING
        offs = multi_crop_offsets(base.size[0] - 2 * p, base.size[1] - 2 * p)
        same_offsets = [(b['top'] + p, b['left'] + p) for b in boxes] == offs
        ref_m = np.stack([np.asarray(base.crop((l, t, l + 512, t + 512)))[..., 0] for t, l in offs])
        js_m = np.fromfile(out, np.uint8).reshape(len(offs), 512, 512)
        dm = np.abs(js_m.astype(int) - ref_m.astype(int)); bad += int(dm.max() > 0 or not same_offsets)
        print(f'{os.path.basename(f):>18} {im.size} center: max|diff|={diff.max()} | multi-crop: offsets {"match" if same_offsets else "DIFFER"}, max|diff|={dm.max()}')
print('PASS: bit-identical to Pillow/torchvision' if not bad else f'FAIL: {bad} image(s) differ'); sys.exit(bad > 0)
