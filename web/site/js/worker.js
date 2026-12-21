// Inference worker: model download + cache, a numerical self-test of the inference backend,
// image decoding (PNG/JPEG/DICOM), preprocessing and BAE-ViT inference. Nothing leaves the device.

import { prepareInput, prepareMultiCrop, lowerMedian, rgbaToGray, INPUT_SIZE } from "./preprocess.js";
import { parseDicom, renderDicom, isDicom } from "./dicom.js";

const MODEL_DIR = new URL("../model/", import.meta.url);
const ORT_DIR = new URL("../vendor/ort/", import.meta.url);
const MAX_PIXELS = 80e6;
const MAX_FILE_BYTES = 512 * 1024 * 1024;

// Trusted Types: ONNX Runtime starts its thread workers from script URLs. Only this origin's own
// scripts (and blob: URLs it builds from them) are allowed; nothing else can become a script.
if (self.trustedTypes?.createPolicy) {
  try {
    self.trustedTypes.createPolicy("default", {
      createScriptURL: (value) => {
        const url = new URL(value, self.location.href);
        if (url.origin === self.location.origin || url.protocol === "blob:") return url.href;
        throw new TypeError(`Blocked script URL: ${url.href}`);
      },
    });
  } catch { /* policy not permitted by the active CSP: creation of thread workers will then fail closed */ }
}
// Allowed deviation from the PyTorch reference on the self-test image, in months.
const TOLERANCE = { wasm: 0.05, webgpu: 0.5 };

let ort = null;
let session = null;
let backend = null;
let opened = null; // { id, kind: "dicom" | "image", dicom?, gray?, width, height }

const post = (msg, transfer = []) => self.postMessage(msg, transfer);
const status = (text, progress = null) => post({ type: "status", text, progress });

// --- model files ---------------------------------------------------------------------------

async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

/**
 * Fetch one model file into `target` at `offset`, verify its SHA-256, and keep it in Cache Storage.
 * Files are content-verified on every load, cached copies included.
 */
async function loadModelFile(meta, target, offset, cache, onProgress) {
  const url = new URL(meta.file, MODEL_DIR);
  const view = target.subarray(offset, offset + meta.bytes);
  const hit = cache ? await cache.match(url) : null;
  if (hit) {
    const buf = new Uint8Array(await hit.arrayBuffer());
    if (buf.length === meta.bytes && (await sha256Hex(buf)) === meta.sha256) {
      view.set(buf);
      onProgress(meta.bytes);
      return true;
    }
    await cache.delete(url);
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download the model (${meta.file}: HTTP ${res.status}).`);
  const reader = res.body.getReader();
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (n + value.length > meta.bytes) throw new Error(`The downloaded model file ${meta.file} is larger than expected.`);
    view.set(value, n);
    n += value.length;
    onProgress(n);
  }
  if (n !== meta.bytes || (await sha256Hex(view)) !== meta.sha256) {
    throw new Error(`The downloaded model file ${meta.file} is corrupt (checksum mismatch). Reload to try again.`);
  }
  if (cache) {
    try {
      await cache.put(url, new Response(view.slice(), { headers: { "Content-Type": "application/octet-stream", "Content-Length": String(n) } }));
    } catch { /* quota exceeded or private mode: the model still works, it just is not kept */ }
  }
  return false;
}

// --- backend ---------------------------------------------------------------------------------

function selfTestImage() {
  // Must match tools/export_onnx.py: v(x, y) = ((7x + 13y) mod 256) / 255
  const img = new Float32Array(INPUT_SIZE * INPUT_SIZE);
  for (let y = 0; y < INPUT_SIZE; y++) for (let x = 0; x < INPUT_SIZE; x++) img[y * INPUT_SIZE + x] = ((7 * x + 13 * y) % 256) / 255;
  return img;
}

async function infer(input, male) {
  const feeds = {
    image: new ort.Tensor("float32", input, [1, 1, INPUT_SIZE, INPUT_SIZE]),
    male: new ort.Tensor("int64", BigInt64Array.from([male ? 1n : 0n]), [1]),
  };
  const out = await session.run(feeds);
  const months = (await out.months.getData())[0];
  out.months.dispose?.();
  return months;
}

const ORT_FILES = {
  wasm: { module: "ort.wasm.min.mjs", binary: "ort-wasm-simd-threaded.wasm" },
  webgpu: { module: "ort.webgpu.min.mjs", binary: "ort-wasm-simd-threaded.asyncify.wasm" },
};

/** Start fetching the runtime for a backend. Called early so it downloads alongside the model. */
function fetchRuntime(name) {
  const files = ORT_FILES[name];
  const module = import(new URL(files.module, ORT_DIR).href);
  module.catch(() => {}); // reported when awaited in createBackend
  return {
    module,
    binary: fetch(new URL(files.binary, ORT_DIR)).then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null),
  };
}

async function createBackend(name, runtime, graph, weights, manifest) {
  ort = await runtime.module;
  ort.env.wasm.wasmPaths = ORT_DIR.href;
  const binary = await runtime.binary;
  if (binary) ort.env.wasm.wasmBinary = binary; // otherwise ONNX Runtime fetches it itself
  ort.env.logLevel = "error";
  // Threads need SharedArrayBuffer, which browsers only allow on cross-origin-isolated pages.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 1)) : 1;
  session = await ort.InferenceSession.create(graph, {
    executionProviders: [name],
    graphOptimizationLevel: "all",
    externalData: [{ path: manifest.weights.externalDataPath, data: weights }],
  });
  // Numerical self-test against PyTorch reference values; also serves as warm-up.
  const img = selfTestImage();
  const t0 = performance.now();
  const male = await infer(img, true);
  const ms = performance.now() - t0;
  let error = Math.abs(male - manifest.selfTest.maleMonths);
  // On the GPU a second run is cheap and also exercises the sex input; on WebAssembly it would double start-up time.
  if (name === "webgpu") error = Math.max(error, Math.abs((await infer(img, false)) - manifest.selfTest.femaleMonths));
  if (!(error <= TOLERANCE[name])) {
    await session.release();
    session = null;
    throw new Error(`self-test off by ${Number.isFinite(error) ? error.toFixed(3) : error} months`);
  }
  backend = { name, threads: name === "wasm" ? ort.env.wasm.numThreads : null, selfTestError: error, warmupMs: ms };
}

async function init({ prefer }) {
  const t0 = performance.now();
  status("Loading model…", 0);
  const manifestRes = await fetch(new URL("manifest.json", MODEL_DIR), { cache: "no-cache" });
  if (!manifestRes.ok) throw new Error(`Could not load the model manifest (HTTP ${manifestRes.status}).`);
  const manifest = await manifestRes.json();
  const parts = [manifest.graph, ...manifest.weights.shards];

  // WebAssembly is the default: it is the backend verified against PyTorch. WebGPU is opt-in (?backend=webgpu)
  // and is only kept if it passes the same self-test; otherwise the page falls back to WebAssembly.
  const order = [];
  if (prefer === "webgpu" && self.navigator.gpu) {
    try { if (await self.navigator.gpu.requestAdapter()) order.push("webgpu"); } catch { /* no adapter */ }
  }
  order.push("wasm");
  const runtimes = { [order[0]]: fetchRuntime(order[0]) }; // in parallel with the model download

  let cache = null;
  try {
    const cacheName = `baevit-model-${manifest.weights.sha256.slice(0, 16)}`;
    for (const key of await caches.keys()) if (key.startsWith("baevit-model-") && key !== cacheName) await caches.delete(key);
    cache = await caches.open(cacheName);
  } catch { /* Cache Storage unavailable (e.g. private browsing): download every time */ }

  // The graph and the weight shards download in parallel, straight into their final buffers.
  const graph = new Uint8Array(manifest.graph.bytes);
  const weights = new Uint8Array(manifest.weights.bytes);
  const total = graph.length + weights.length;
  const done = new Array(parts.length).fill(0);
  let lastShown = -1;
  const progress = (i, n) => {
    done[i] = n;
    const fraction = done.reduce((a, b) => a + b, 0) / total;
    if (fraction - lastShown >= 0.01 || fraction === 1) { lastShown = fraction; status(`Downloading model (${Math.round(total / 1e6)} MB)…`, fraction); }
  };
  let offset = 0;
  const fromCache = await Promise.all(parts.map((meta, i) => {
    const job = i === 0
      ? loadModelFile(meta, graph, 0, cache, (n) => progress(i, n))
      : loadModelFile(meta, weights, offset, cache, (n) => progress(i, n));
    if (i > 0) offset += meta.bytes;
    return job;
  }));

  status("Starting model…");
  const notes = [];
  for (const name of order) {
    try {
      await createBackend(name, runtimes[name] ?? fetchRuntime(name), graph, weights, manifest);
      break;
    } catch (e) {
      notes.push(`${name}: ${e?.message ?? e}`);
      session = null;
      backend = null;
    }
  }
  if (!backend) throw new Error(`The model could not be started in this browser (${notes.join("; ")}).`);
  post({
    type: "ready", backend, notes, modelBytes: total, fromCache: fromCache.every(Boolean),
    loadMs: performance.now() - t0, model: manifest.model, isolated: self.crossOriginIsolated,
  });
}

// --- images ------------------------------------------------------------------------------------

async function decodeRaster(blob) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none", imageOrientation: "from-image" });
  } catch {
    throw new Error("This file is not a PNG, JPEG or DICOM image the browser can read.");
  }
  const { width, height } = bitmap;
  if (width * height > MAX_PIXELS) { bitmap.close(); throw new Error("This image is too large."); }
  const ctx = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true, colorSpace: "srgb" });
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  const gray = rgbaToGray(ctx.getImageData(0, 0, width, height).data, width, height);
  return { width, height, gray };
}

async function open({ id, file }) {
  opened = null;
  computed.clear();
  if (file.size > MAX_FILE_BYTES) throw new Error("This file is too large.");
  const bytes = new Uint8Array(await file.arrayBuffer());
  if (isDicom(bytes)) {
    const dicom = await parseDicom(bytes);
    if (dicom.width * dicom.height > MAX_PIXELS) throw new Error("This image is too large.");
    opened = { id, kind: "dicom", dicom, width: dicom.width, height: dicom.height };
    post({
      type: "opened", id, kind: "dicom", width: dicom.width, height: dicom.height,
      voi: dicom.voi.map((v) => v.label), info: dicom.info,
    });
  } else {
    const img = await decodeRaster(new Blob([bytes], { type: file.type || "application/octet-stream" }));
    opened = { id, kind: "image", ...img };
    post({ type: "opened", id, kind: "image", width: img.width, height: img.height, voi: [], info: {} });
  }
}

let latestRun = 0; // newest run request; older multi-crop runs stop between crops
// Model outputs already computed for the open image, keyed by every setting that changes the model's input.
// Returning to a combination seen before (switching sex or cropping back) costs no inference.
const computed = new Map();

async function run({ id, seq, male, voiIndex, mode }) {
  if (!opened || opened.id !== id) return;
  // DICOM polarity (MONOCHROME1, Presentation LUT Shape) is applied by renderDicom from the file's header.
  const gray = opened.kind === "dicom" ? renderDicom(opened.dicom, voiIndex) : opened.gray;
  const multi = mode === "multi";
  const prep = multi ? prepareMultiCrop(gray, opened.width, opened.height) : prepareInput(gray, opened.width, opened.height);
  const inputs = multi ? prep.inputs : [prep.input];
  const boxes = multi ? prep.boxes : [prep.cropBox];
  const { width, height, pixels } = prep.resized;
  const canInfer = male !== null && session;
  // Show what the model will see straight away; the estimate follows.
  post({ type: "preview", id, seq, mode: multi ? "multi" : "center", preview: { width, height, pixels }, boxes, pending: Boolean(canInfer) }, [pixels.buffer]);
  if (!canInfer) return;

  const key = `${male ? 1 : 0}|${multi ? "multi" : "center"}|${opened.kind === "dicom" ? voiIndex : 0}`;
  let hit = computed.get(key);
  const cached = Boolean(hit);
  if (!hit) {
    const t0 = performance.now();
    const outputs = [];
    for (let i = 0; i < inputs.length; i++) {
      if (seq !== latestRun) return; // superseded by a newer request
      if (multi) post({ type: "progress", id, seq, done: i, total: inputs.length });
      outputs.push(await infer(inputs[i], male));
    }
    if (!opened || opened.id !== id) return; // the image was replaced while this ran
    hit = { outputs, ms: performance.now() - t0 };
    computed.set(key, hit);
  }
  const { outputs, ms } = hit;
  const months = multi ? lowerMedian(outputs) : outputs[0];
  post({
    type: "result", id, seq, months, ms, cached, male, mode: multi ? "multi" : "center",
    crops: outputs.length, min: Math.min(...outputs), max: Math.max(...outputs),
  });
}

const fail = (data, e) => post({
  type: "error", stage: data.type, id: data.id ?? null, seq: data.seq ?? null,
  message: e instanceof Error ? e.message : String(e),
});

// Image messages are handled strictly one at a time. Model loading runs alongside them, so a radiograph
// can be opened and previewed while the model is still downloading (estimates wait for "ready").
let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  if (data.type === "init") {
    init(data).catch((e) => fail(data, e));
    return;
  }
  if (data.type === "run") latestRun = data.seq;
  queue = queue.then(async () => {
    try {
      if (data.type === "close") { opened = null; computed.clear(); }
      else if (data.type === "open") await open(data);
      else if (data.type === "run") await run(data);
    } catch (e) {
      fail(data, e);
    }
  });
};
