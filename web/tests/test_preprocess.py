"""Check site/js/preprocess.js against the repository's eval transform (torchvision + Pillow).
Usage: python -I tests/test_preprocess.py IMAGE [IMAGE ...]   (run from the project root)"""
import subprocess, sys, tempfile, os, numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
ref_t = transforms.Compose([transforms.Resize(585, interpolation=InterpolationMode.BICUBIC), transforms.CenterCrop(512)])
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
        print(f'{os.path.basename(f):>18} {im.size} max|diff|={diff.max()} differing px={int((diff > 0).sum())}')
print('PASS: bit-identical to Pillow/torchvision' if not bad else f'FAIL: {bad} image(s) differ'); sys.exit(bad > 0)
