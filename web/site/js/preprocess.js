// Image preprocessing for BAE-ViT, reproducing the repository's evaluation transform exactly:
//   torchvision Resize(585, bicubic) -> CenterCrop(512) -> ToTensor
// The mean/std normalization lives inside the ONNX graph.
//
// The resize is a port of Pillow's 8-bit resampler (src/libImaging/Resample.c): antialiased
// separable bicubic (a = -0.5), fixed-point coefficients, horizontal pass then vertical pass,
// each rounded to uint8. tests/test_preprocess.py checks it is bit-identical to Pillow.
// Pure functions, no DOM: usable from a worker and from Node.
//
// Two test-time strategies, both from the repository (the paper's Table 1 reports each):
//   center crop: Resize(585) -> CenterCrop(512), one inference
//   multi-crop:  Resize(665) -> RandomCrop(512, padding=4), ten crops, median of the ten outputs

export const INPUT_SIZE = 512;
export const RESIZE_SHORT_SIDE = 585; // int(256 / 224 * 512), as in data/build.py build_transform
export const MULTI_CROP_RESIZE = 665; // int(1.3 * 512), as in data/build.py med_multi_crop_transform
export const MULTI_CROP_PADDING = 4; //  RandomCrop(512, padding=4): zero padding on every side
export const MULTI_CROP_COUNT = 10; //   config.MI.MULTI_CROP_NUM
export const MULTI_CROP_SEED = 0;

const PRECISION_BITS = 32 - 8 - 2;
const BICUBIC_SUPPORT = 2.0;

function bicubic(x) {
  const a = -0.5;
  if (x < 0) x = -x;
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

/** Pillow precompute_coeffs + normalize_coeffs_8bpc for a full-extent resize. */
function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterScale = Math.max(scale, 1);
  const support = BICUBIC_SUPPORT * filterScale;
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kk = new Float64Array(outSize * ksize);
  const ss = 1 / filterScale;
  const one = 2 ** PRECISION_BITS;
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const w = bicubic((x + xmin - center + 0.5) * ss);
      kk[xx * ksize + x] = w;
      ww += w;
    }
    for (let x = 0; x < xmax; x++) {
      const k = ww !== 0 ? kk[xx * ksize + x] / ww : kk[xx * ksize + x];
      // Fixed point, rounded half away from zero, as Pillow does.
      kk[xx * ksize + x] = Math.trunc(k < 0 ? -0.5 + k * one : 0.5 + k * one);
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { bounds, kk, ksize };
}

const clip8 = (v) => {
  const r = Math.floor(v / 2 ** PRECISION_BITS); // arithmetic shift
  return r < 0 ? 0 : r > 255 ? 255 : r;
};

/**
 * Resize an 8-bit grayscale image like PIL.Image.resize((outW, outH), Image.BICUBIC).
 * @param {Uint8Array} src row-major pixels, length w * h
 * @returns {Uint8Array} length outW * outH
 */
export function resizeBicubic(src, w, h, outW, outH) {
  const half = 2 ** (PRECISION_BITS - 1);
  let cur = src;
  let curW = w;
  if (outW !== w) {
    const { bounds, kk, ksize } = coefficients(w, outW);
    const tmp = new Uint8Array(outW * h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let xx = 0; xx < outW; xx++) {
        const xmin = bounds[xx * 2];
        const n = bounds[xx * 2 + 1];
        const k0 = xx * ksize;
        let acc = half;
        for (let x = 0; x < n; x++) acc += cur[row + xmin + x] * kk[k0 + x];
        tmp[y * outW + xx] = clip8(acc);
      }
    }
    cur = tmp;
    curW = outW;
  }
  if (outH !== h) {
    const { bounds, kk, ksize } = coefficients(h, outH);
    const out = new Uint8Array(curW * outH);
    for (let yy = 0; yy < outH; yy++) {
      const ymin = bounds[yy * 2];
      const n = bounds[yy * 2 + 1];
      const k0 = yy * ksize;
      for (let x = 0; x < curW; x++) {
        let acc = half;
        for (let y = 0; y < n; y++) acc += cur[(ymin + y) * curW + x] * kk[k0 + y];
        out[yy * curW + x] = clip8(acc);
      }
    }
    cur = out;
  }
  return cur === src ? src.slice() : cur;
}

/** Python 3 round(): half to even. torchvision's CenterCrop uses it for the crop offset. */
function roundHalfEven(v) {
  const f = Math.floor(v);
  const d = v - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

/**
 * RGBA (as from canvas getImageData) to 8-bit grayscale, ITU-R 601 luma as in PIL convert("L").
 * Gray sources (R = G = B) pass through unchanged. Alpha is ignored, as PIL's convert("RGB") does.
 */
export function rgbaToGray(rgba, w, h) {
  const out = new Uint8Array(w * h);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) {
    out[i] = (rgba[j] * 19595 + rgba[j + 1] * 38470 + rgba[j + 2] * 7471 + 0x8000) >> 16;
  }
  return out;
}

/**
 * Full evaluation transform.
 * @param {Uint8Array} gray 8-bit grayscale, bone bright, length w * h
 * @returns {{input: Float32Array, crop: Uint8Array,
 *            resized: {width: number, height: number, pixels: Uint8Array},
 *            cropBox: {left: number, top: number, size: number}}}
 *   input: model tensor data in [0, 1] (1x1x512x512); crop: the same pixels as uint8;
 *   resized: the whole radiograph after the resize step; cropBox: where the crop sits in it.
 */
export function prepareInput(gray, w, h) {
  if (gray.length !== w * h) throw new Error("Pixel buffer does not match image dimensions.");
  if (w < 16 || h < 16) throw new Error("Image is too small.");
  // torchvision Resize(int): short side -> 585, long side -> int(585 * long / short)
  const [short, long] = w <= h ? [w, h] : [h, w];
  const newLong = Math.trunc((RESIZE_SHORT_SIDE * long) / short);
  const [rw, rh] = w <= h ? [RESIZE_SHORT_SIDE, newLong] : [newLong, RESIZE_SHORT_SIDE];
  const resized = resizeBicubic(gray, w, h, rw, rh);
  const top = roundHalfEven((rh - INPUT_SIZE) / 2);
  const left = roundHalfEven((rw - INPUT_SIZE) / 2);
  const crop = new Uint8Array(INPUT_SIZE * INPUT_SIZE);
  for (let y = 0; y < INPUT_SIZE; y++) {
    crop.set(resized.subarray((y + top) * rw + left, (y + top) * rw + left + INPUT_SIZE), y * INPUT_SIZE);
  }
  const input = new Float32Array(crop.length);
  for (let i = 0; i < crop.length; i++) input[i] = crop[i] / 255;
  return { input, crop, resized: { width: rw, height: rh, pixels: resized }, cropBox: { left, top, size: INPUT_SIZE } };
}

/** torchvision Resize(int): short side -> size, long side -> int(size * long / short). */
function resizeShortSide(gray, w, h, size) {
  const [short, long] = w <= h ? [w, h] : [h, w];
  const newLong = Math.trunc((size * long) / short);
  const [rw, rh] = w <= h ? [size, newLong] : [newLong, size];
  return { width: rw, height: rh, pixels: resizeBicubic(gray, w, h, rw, rh) };
}

/**
 * mulberry32: a small, well-known 32-bit PRNG. The repository draws its crops with torch's global RNG, which
 * cannot be reproduced here, so the crop positions come from this generator with a fixed seed instead: the
 * same image always gives the same ten crops, in the page and in predict.py, which uses the same generator.
 */
export function mulberry32(seed) {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Multi-crop transform: Resize(665) then ten RandomCrop(512, padding=4).
 * @param {Uint8Array} gray 8-bit grayscale, bone bright, length w * h
 * @returns {{inputs: Float32Array[], boxes: {left: number, top: number, size: number}[],
 *            resized: {width: number, height: number, pixels: Uint8Array}}}
 *   boxes are in resized-image coordinates and may extend up to 4 pixels outside it (the zero padding).
 */
export function prepareMultiCrop(gray, w, h, count = MULTI_CROP_COUNT, seed = MULTI_CROP_SEED) {
  if (gray.length !== w * h) throw new Error("Pixel buffer does not match image dimensions.");
  if (w < 16 || h < 16) throw new Error("Image is too small.");
  const resized = resizeShortSide(gray, w, h, MULTI_CROP_RESIZE);
  const { width: rw, height: rh, pixels } = resized;
  const pad = MULTI_CROP_PADDING;
  const random = mulberry32(seed);
  const inputs = [];
  const boxes = [];
  for (let n = 0; n < count; n++) {
    // torchvision RandomCrop.get_params: top first, then left, each uniform over the padded image
    const top = Math.floor(random() * (rh + 2 * pad - INPUT_SIZE + 1)) - pad;
    const left = Math.floor(random() * (rw + 2 * pad - INPUT_SIZE + 1)) - pad;
    const input = new Float32Array(INPUT_SIZE * INPUT_SIZE); // zeros where the crop lies in the padding
    for (let y = 0; y < INPUT_SIZE; y++) {
      const sy = y + top;
      if (sy < 0 || sy >= rh) continue;
      const x0 = Math.max(0, -left);
      const x1 = Math.min(INPUT_SIZE, rw - left);
      for (let x = x0; x < x1; x++) input[y * INPUT_SIZE + x] = pixels[sy * rw + left + x] / 255;
    }
    inputs.push(input);
    boxes.push({ left, top, size: INPUT_SIZE });
  }
  return { inputs, boxes, resized };
}

/** torch.Tensor.median(): for an even count, the lower of the two middle values. */
export function lowerMedian(values) {
  const sorted = Float64Array.from(values).sort();
  return sorted[(sorted.length - 1) >> 1];
}
