"""Export BAE-ViT to ONNX for onnxruntime-web.

Usage: export_onnx.py REPO OUT_DIR CKPT.pth
Writes OUT_DIR/baevit.onnx (graph), OUT_DIR/weights-<hash>.bin (weight shards) and OUT_DIR/manifest.json
(file hashes plus reference outputs the page uses to self-test its inference backend)."""
import sys, time, json, hashlib, os
import numpy as np, torch, torch.nn.functional as F
repo, out_dir, ckpt = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, 'baevit.onnx')
sys.path.insert(0, repo)
from models.model_zoo import rsna_baevit
from models import baevit

LABEL_MEAN, LABEL_STD = 118.9484375, 50.01946962242396   # data/data_zoo.py
IMG_MEAN, IMG_STD = 0.18819728989576712, 0.03907734117789998  # configs/baevit.yaml

ref_forward = baevit.Attention.forward
def export_forward(self, x):
    # Same math as the original, without the in-place slice add (which exports as ScatterND),
    # and gathering the bias in-graph: the cached self.ab would be baked in as ~300 MB of constants.
    B, M, _ = x.shape
    x = self.norm(x)
    q, k, v = self.qkv(x).view(B, M, self.num_heads, -1).split([self.key_dim, self.key_dim, self.d], dim=3)
    q, k, v = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
    idx = self.attention_bias_idxs  # int32 + index_select -> a plain Gather with half-size index tables
    # RUNTIME_ZERO keeps this out of ONNX Runtime's load-time constant folding; folded, the six
    # 12x1025x1025 stage-3 bias tensors cost ~2 GB of RAM at session load.
    bias = (self.attention_biases + RUNTIME_ZERO).index_select(1, idx.flatten().int()).view(self.num_heads, *idx.shape)
    attn = (q @ k.transpose(-2, -1)) * self.scale + F.pad(bias, (0, 1, 0, 1))
    assert self.gender_biases is None and self.conv1 is None
    attn = attn.softmax(dim=-1)
    return self.proj((attn @ v).transpose(1, 2).reshape(B, M, self.dh))

class Wrapper(torch.nn.Module):
    """image: (1,1,512,512) grayscale in [0,1]; male: (1,) int64 (1=male, 0=female) -> bone age in months."""
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, image, male):
        global RUNTIME_ZERO
        RUNTIME_ZERO = (male * 0).sum().float()
        x = ((image - IMG_MEAN) / IMG_STD).expand(-1, 3, -1, -1)
        g = torch.stack([male, 1 - male], dim=1).float()
        return self.m((x, g)).squeeze(-1) * LABEL_STD + LABEL_MEAN

torch.manual_seed(0)
class Regressor(torch.nn.Module):  # same state-dict layout as TimmRegressor, built without timm.create_model
    def __init__(self):
        super().__init__(); self.model = rsna_baevit(num_classes=0); self.linear = torch.nn.Linear(576, 1)
    def forward(self, x): return self.linear(self.model(x))
model = Regressor()
sd = torch.load(ckpt, map_location='cpu', weights_only=True)
sd = sd.get('model', sd)
print(model.load_state_dict({k.removeprefix('module.'): v for k, v in sd.items()}, strict=True))
model.eval()
print('params (M):', sum(p.numel() for p in model.parameters()) / 1e6)
w = Wrapper(model).eval()
# Deterministic self-test image, reproduced bit-for-bit in site/js/worker.js: v(x, y) = ((7x + 13y) mod 256) / 255
yy, xx = np.mgrid[0:512, 0:512]
img = torch.from_numpy((((7 * xx + 13 * yy) % 256) / 255).astype(np.float32))[None, None]; male = torch.tensor([1])
with torch.no_grad():
    t = time.time(); ref = w(img, male); print('torch ref', ref, f'{time.time()-t:.2f}s')
    baevit.Attention.forward = export_forward
    print('patched ', w(img, male), 'female', w(img, 1 - male))
    torch.onnx.export(w, (img, male), out, input_names=['image', 'male'], output_names=['months'],
                      opset_version=18, dynamo=True, external_data=False)
import onnxruntime as ort, onnx
with torch.no_grad():
    baevit.Attention.forward = ref_forward
    ref_f = w(img, 1 - male)

# The relative-position index tables are identical across blocks of a stage: keep one copy of each.
m = onnx.load(out); seen, ren, keep = {}, {}, []
for i in m.graph.initializer:
    h = (hashlib.sha1(i.raw_data).hexdigest(), i.data_type, tuple(i.dims))
    if len(i.raw_data) > 1 << 16 and h in seen: ren[i.name] = seen[h]
    else: seen.setdefault(h, i.name); keep.append(i)
del m.graph.initializer[:]; m.graph.initializer.extend(keep)
for n in m.graph.node:
    for j, name in enumerate(n.input):
        if name in ren: n.input[j] = ren[name]
onnx.checker.check_model(m)
os.remove(out)
# Weights go in a separate file: lower peak memory in the browser, and the graph stays ~1 MB.
onnx.save(m, out, save_as_external_data=True, all_tensors_to_one_file=True, location='baevit.onnx.data', size_threshold=1024)

s = ort.InferenceSession(out, providers=['CPUExecutionProvider'])
run = lambda g: float(s.run(None, {'image': img.numpy(), 'male': g.numpy()})[0][0])
o_m, o_f = run(male), run(1 - male)
print(f'male   torch {ref.item():.5f}  onnx {o_m:.5f}\nfemale torch {ref_f.item():.5f}  onnx {o_f:.5f}')
assert abs(o_m - ref.item()) < 1e-3 and abs(o_f - ref_f.item()) < 1e-3
# Split the weights into content-addressed shards: each stays under common static-host file limits
# (GitHub warns above 50 MB, Cloudflare Pages rejects above 25 MiB), they download in parallel, and
# because the name contains the hash they can be cached forever.
SHARD_BYTES = 24 * 1024 * 1024
sha = lambda b: hashlib.sha256(b).hexdigest()
data_path = os.path.join(out_dir, 'baevit.onnx.data')
blob = open(data_path, 'rb').read(); os.remove(data_path)
for old in os.listdir(out_dir):
    if old.startswith('weights-'): os.remove(os.path.join(out_dir, old))
shards = []
for off in range(0, len(blob), SHARD_BYTES):
    part = blob[off:off + SHARD_BYTES]; h = sha(part); name = f'weights-{h[:16]}.bin'
    open(os.path.join(out_dir, name), 'wb').write(part); shards.append({'file': name, 'bytes': len(part), 'sha256': h})
graph_bytes = open(out, 'rb').read()
files = {'graph': {'file': 'baevit.onnx', 'bytes': len(graph_bytes), 'sha256': sha(graph_bytes)},
         'weights': {'externalDataPath': 'baevit.onnx.data', 'bytes': len(blob), 'sha256': sha(blob), 'shards': shards}}
json.dump({'model': 'BAE-ViT (rsna_baevit, epoch 299)', 'opset': 18, **files,
           'input': {'size': 512, 'resizeShortSide': 585, 'interpolation': 'bicubic (PIL, antialiased)'},
           'selfTest': {'pattern': '((7x + 13y) mod 256) / 255', 'maleMonths': ref.item(), 'femaleMonths': ref_f.item()}},
          open(os.path.join(out_dir, 'manifest.json'), 'w'), indent=2)
print(json.dumps(files, indent=1))
