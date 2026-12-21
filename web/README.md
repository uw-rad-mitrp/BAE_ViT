# BAE-ViT in the browser

A static web page that runs BAE-ViT bone age estimation entirely on the user's device with ONNX Runtime Web.
Input: a PNG, JPEG or DICOM hand radiograph plus sex. Output: bone age in months.

Research demo. Not a medical device; not for clinical use.

- Live page: <https://uw-rad-mitrp.github.io/BAE_ViT/>
- Weights (PyTorch checkpoint and the same ONNX export as a single file pair): <https://huggingface.co/mitrp/bae-vit>
- Licenses: code MIT; model weights (`site/model/`) CC BY-NC 4.0, see [`MODEL_LICENSE.md`](../MODEL_LICENSE.md)

## Layout

| Path | What it is |
|---|---|
| `site/` | The deployable site. Serve this directory as static files; there is no build step. |
| `site/model/` | `baevit.onnx` (graph, 1 MB), `weights-<hash>.bin` (four shards, 93 MB total), `manifest.json` (hashes, start-up check references) |
| `site/js/preprocess.js` | Evaluation transform: Pillow-identical bicubic resize to 585 on the short side, 512 center crop |
| `site/js/dicom.js` | DICOM parsing, pixel decoding, Modality / VOI / Presentation LUT pipeline |
| `site/js/worker.js` | Web Worker: model download and caching, start-up check, decoding and inference |
| `site/js/app.js` | UI |
| `site/sw.js` | Service worker: security headers, cross-origin isolation, offline use |
| `site/vendor/` | Pinned third-party runtime code, produced by `tools/vendor.mjs` (see `THIRD-PARTY-NOTICES.md`) |
| `tools/export_onnx.py` | PyTorch checkpoint to ONNX export; writes `site/model/` |
| `tests/` | Verification against PyTorch, Pillow/torchvision and pydicom, and an end-to-end browser test |

## Run locally

```
python3 tools/serve.py            # http://127.0.0.1:8000/
```

The page must be served over HTTP(S); it does not work from `file://`.

## How it works

- **Model.** `tools/export_onnx.py` exports the checkpoint to ONNX (opset 18). The image normalization, the sex
  encoding and the label de-normalization are inside the graph, so the page feeds it a grayscale image in [0, 1]
  and a sex flag and reads back months. Two rewrites are applied at export, both numerically identical to the
  original code: the attention's in-place bias add becomes a pad-and-add, and the relative-position bias is
  gathered at run time (folding it at load cost about 2 GB of RAM).
- **Backend.** WebAssembly (SIMD, multi-threaded when the page is cross-origin isolated) is the default.
  WebGPU is opt-in with `?backend=webgpu`. Every start-up runs a fixed test image and compares the result with a
  PyTorch reference stored in `manifest.json`; a backend that does not match is not used.
- **Preprocessing.** The repository's two evaluation transforms, selectable on the page (the paper's Table 1
  reports both). Center crop: bicubic resize so the short side is 585 pixels, then a 512 x 512 center crop, one
  inference. Multi-crop: resize to 665, ten `RandomCrop(512, padding=4)` crops, the median of the ten outputs
  (`torch.median`, i.e. the lower middle value), ten inferences. The original code draws crop positions from
  torch's global RNG; the page uses a fixed-seed generator (mulberry32, seed 0), the same as `predict.py` in the
  repository root, so results are repeatable and the two agree. The page shows the whole radiograph with the
  model's region or regions outlined.
- **Model files.** Weights are split into content-addressed shards (24 MiB each), downloaded in parallel with the
  runtime, verified with SHA-256 on every load and kept in Cache Storage.
- **Sex.** Required for every estimate and cleared whenever a new image is opened. For DICOM it is prefilled from
  Patient's Sex (0010,0040) and can be changed.

## Security and privacy

- All processing is local. The content security policy allows connections to the page's own origin only
  (`connect-src 'self'`, `default-src 'none'`), with Trusted Types enforced; the end-to-end test confirms that
  requests to other origins are blocked from both the page and the inference worker.
- Static hosts such as GitHub Pages cannot set response headers. `sw.js` therefore adds them (CSP, COOP, COEP,
  CORP, nosniff, Referrer-Policy, Permissions-Policy). On the very first visit the page reloads once so that the
  service worker's headers apply. Hosts that read `_headers` (Cloudflare Pages, Netlify) get the same headers
  from the server.
- After the first load the page works offline (app shell from the service worker cache, model from Cache Storage).
- No analytics, no cookies, no third-party requests. Decoded images are held in memory only.

## DICOM support

Single-frame grayscale (MONOCHROME1/2), 8 or 16 bits allocated. Transfer syntaxes: Implicit/Explicit VR Little
Endian, Explicit VR Big Endian, RLE Lossless, JPEG Baseline (8-bit), JPEG Lossless (processes 14 and 14 SV1),
JPEG-LS, JPEG 2000. Not supported, with a clear message: Deflated, JPEG Extended 12-bit, HTJ2K, color and
multi-frame images. The VOI LUT sequence is preferred over window center/width when both are present (as pydicom
does); the page lets the user pick another display transform. Polarity (MONOCHROME1, Presentation LUT Shape) is taken from
the file's header. PNG and JPEG images are used as they are; there is no manual invert control, because the model
was trained with RandAugment, which includes inversion, and its estimates change little when an image is inverted.

## Rebuild

```
npm ci && npm run vendor          # refresh site/vendor from the pinned npm packages
python tools/export_onnx.py /path/to/BAE_ViT site/model /path/to/baevit-ckpt_epoch_299.pth
```

The checkpoint is at <https://huggingface.co/mitrp/bae-vit>. The page loads its weights from `site/model/` on its own
origin, not from Hugging Face, so that it never contacts another server. If the model is re-exported, upload the
new ONNX files to the Hugging Face repository as well so the two stay identical (`manifest.json` lists the hashes).

If files under `site/` are renamed, nothing else needs updating: the service worker caches what the page requests.

## Verify

The tests take sample files as arguments. The only image stored in this repository is the page's built-in example
(`site/examples/rsna-1520.png`, an RSNA Pediatric Bone Age Challenge training image, redistributed under the
challenge's terms of use with the required link and citation shown on the page).

```
python -I tests/test_preprocess.py IMAGES...                       # JS center crop and multi-crops vs torchvision/Pillow, bit-exact
python -I tests/test_dicom.py SAMPLE.dcm [OUT_JPEG_BASELINE.dcm]   # JS DICOM pipeline vs pydicom, 15 format variants
python -I tests/reference.py /path/to/BAE_ViT CKPT.pth ref.json FILES...
node tests/e2e.mjs ref.json FILES...                               # Chrome: estimates vs PyTorch, CSP, offline, axe-core
```

`tests/e2e.mjs` needs Chrome (`CHROME=/path/to/chrome`) and `npm ci`. `BASE=/BAE_ViT/` runs it under a sub-path,
as on a GitHub project site.

## Known limits

- WebGPU has not been verified on GPU hardware. It stays opt-in until it has.
- Accuracy on the RSNA test set has not been re-measured through this page. What is verified is that the page
  reproduces the PyTorch model's output in both modes (to within 0.0001 months on the samples tested).
- How well DICOM gray levels match the 8-bit challenge PNGs the model was trained on depends on the file's
  display transform and has not been evaluated.
- Memory use is about 0.7 GB for the page process in desktop Chrome. Phones with little memory may not load it.
