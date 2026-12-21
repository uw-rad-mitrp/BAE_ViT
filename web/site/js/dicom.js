// DICOM radiograph decoding: file bytes -> 8-bit grayscale display pixels (bone bright).
//
// Grayscale pipeline per DICOM PS3.4 N.2: stored values -> Modality LUT (rescale) -> VOI LUT
// (LUT sequence or window) -> Presentation LUT (inversion) -> display values.
// tests/test_dicom.py checks the output against pydicom for every supported transfer syntax.
// No DOM use; codec binaries are fetched on demand through opts.fetchBinary.

import dicomParser from "../vendor/dicom-parser.mjs";

const TS = {
  IMPLICIT_LE: "1.2.840.10008.1.2",
  EXPLICIT_LE: "1.2.840.10008.1.2.1",
  DEFLATED_LE: "1.2.840.10008.1.2.1.99",
  EXPLICIT_BE: "1.2.840.10008.1.2.2",
  RLE: "1.2.840.10008.1.2.5",
  JPEG_BASELINE: "1.2.840.10008.1.2.4.50",
  JPEG_EXTENDED: "1.2.840.10008.1.2.4.51",
  JPEG_LOSSLESS: "1.2.840.10008.1.2.4.57",
  JPEG_LOSSLESS_SV1: "1.2.840.10008.1.2.4.70",
  JPEG_LS_LOSSLESS: "1.2.840.10008.1.2.4.80",
  JPEG_LS_NEAR: "1.2.840.10008.1.2.4.81",
  J2K_LOSSLESS: "1.2.840.10008.1.2.4.90",
  J2K: "1.2.840.10008.1.2.4.91",
};

const TS_NAMES = {
  [TS.DEFLATED_LE]: "Deflated Explicit VR Little Endian",
  [TS.JPEG_EXTENDED]: "JPEG Extended (12-bit)",
  "1.2.840.10008.1.2.4.201": "High-Throughput JPEG 2000 (lossless)",
  "1.2.840.10008.1.2.4.202": "High-Throughput JPEG 2000 (lossless, RPCL)",
  "1.2.840.10008.1.2.4.203": "High-Throughput JPEG 2000",
};

export class DicomError extends Error {}

/** True if the bytes look like a DICOM Part 10 file ("DICM" at offset 128). */
export function isDicom(bytes) {
  return bytes.length > 132 && bytes[128] === 0x44 && bytes[129] === 0x49 && bytes[130] === 0x43 && bytes[131] === 0x4d;
}

const numbers = (ds, tag) => {
  const s = ds.string(tag);
  return s === undefined || s.trim() === "" ? [] : s.split("\\").map(Number);
};
const strings = (ds, tag) => {
  const s = ds.string(tag);
  return s === undefined ? [] : s.split("\\").map((v) => v.trim());
};

/** One LUT Sequence item (PS3.3 C.11.1.1 / C.11.2.1.1): descriptor + data. */
function readLut(item, pixelRepresentation) {
  const d = item.dataSet;
  const desc = d.elements.x00283002;
  const data = d.elements.x00283006;
  if (!desc || !data) return null;
  let entries = d.uint16("x00283002", 0);
  if (entries === 0) entries = 65536;
  // The first mapped value takes the sign convention of the pixel data.
  const first = pixelRepresentation === 1 ? d.int16("x00283002", 1) : d.uint16("x00283002", 1);
  const bits = d.uint16("x00283002", 2);
  const table = new Uint16Array(entries);
  if (data.length >= entries * 2) {
    for (let i = 0; i < entries; i++) table[i] = d.uint16("x00283006", i);
  } else if (data.length >= entries) {
    // 8-bit LUT data stored as OW words; pydicom treats this case the same way.
    const b = d.byteArray;
    for (let i = 0; i < entries; i++) table[i] = b[data.dataOffset + i];
  } else {
    return null;
  }
  return { first, bits, table, explanation: (d.string("x00283003") || "").trim() };
}

// --- pixel data decoders -----------------------------------------------------------------

/** RLE Lossless (PS3.5 Annex G): one PackBits-coded segment per byte plane, most significant first. */
function decodeRle(frame, pixels, bytesPerSample) {
  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  const segments = view.getUint32(0, true);
  if (segments !== bytesPerSample) throw new DicomError(`RLE data has ${segments} segments; expected ${bytesPerSample}.`);
  const out = new Uint8Array(pixels * bytesPerSample); // little-endian sample bytes
  for (let s = 0; s < segments; s++) {
    let p = view.getUint32(4 + 4 * s, true);
    const end = s + 1 < segments ? view.getUint32(8 + 4 * s, true) : frame.length;
    const byteIndex = bytesPerSample - 1 - s;
    let n = 0;
    while (p < end && n < pixels) {
      const c = view.getInt8(p++);
      if (c >= 0) {
        for (let i = 0; i <= c && n < pixels && p < end; i++) out[n++ * bytesPerSample + byteIndex] = frame[p++];
      } else if (c !== -128) {
        const v = frame[p++];
        for (let i = 0; i < 1 - c && n < pixels; i++) out[n++ * bytesPerSample + byteIndex] = v;
      }
    }
    if (n !== pixels) throw new DicomError("RLE data ended early.");
  }
  return out;
}

const codecCache = new Map();
async function wasmCodec(name, fetchBinary) {
  if (!codecCache.has(name)) {
    codecCache.set(name, (async () => {
      const [{ default: factory }, wasmBinary] = await Promise.all([
        import(`../vendor/codecs/${name}.mjs`),
        fetchBinary(new URL(`../vendor/codecs/${name}.wasm`, import.meta.url)),
      ]);
      return factory({ wasmBinary });
    })());
  }
  return codecCache.get(name);
}

async function decodeWithWasm(codecName, className, frame, fetchBinary) {
  const codec = await wasmCodec(codecName, fetchBinary);
  const decoder = new codec[className]();
  try {
    decoder.getEncodedBuffer(frame.length).set(frame);
    decoder.decode();
    const info = decoder.getFrameInfo();
    return { bytes: decoder.getDecodedBuffer().slice(), info };
  } finally {
    decoder.delete();
  }
}

async function decodeJpegLossless(frame) {
  const { Decoder } = await import("../vendor/codecs/jpeg-lossless.mjs");
  const out = new Decoder().decode(frame.buffer, frame.byteOffset, frame.byteLength);
  return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
}

/** 8-bit baseline JPEG via the platform decoder (browser/worker only). */
async function decodeJpegBaseline(frame, width, height) {
  if (typeof createImageBitmap !== "function" || typeof OffscreenCanvas !== "function") {
    throw new DicomError("JPEG Baseline DICOM needs a browser image decoder, which is not available here.");
  }
  const bitmap = await createImageBitmap(new Blob([frame], { type: "image/jpeg" }), {
    colorSpaceConversion: "none", premultiplyAlpha: "none", imageOrientation: "none",
  });
  const ctx = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const out = new Uint8Array(width * height);
  for (let i = 0; i < out.length; i++) out[i] = rgba[i * 4];
  return out;
}

// --- main entry ---------------------------------------------------------------------------

/**
 * Parse a DICOM file and decode its (single, grayscale) image to stored pixel values.
 * @param {Uint8Array} bytes
 * @param {{fetchBinary?: (url: URL) => Promise<ArrayBuffer>}} [opts]
 * @returns {Promise<object>} image descriptor for renderDicom()
 */
export async function parseDicom(bytes, opts = {}) {
  const fetchBinary = opts.fetchBinary ?? (async (url) => {
    const r = await fetch(url);
    if (!r.ok) throw new DicomError(`Could not load a DICOM codec (${r.status}).`);
    return r.arrayBuffer();
  });

  let ds;
  try {
    ds = dicomParser.parseDicom(bytes);
  } catch (e) {
    const msg = String(e?.exception ?? e?.message ?? e);
    if (/inflater|deflat/i.test(msg)) throw new DicomError("Deflated DICOM files are not supported. Re-export the image uncompressed.");
    throw new DicomError(`Not a readable DICOM file (${msg}).`);
  }
  const ts = (ds.string("x00020010") || TS.IMPLICIT_LE).trim();
  const pixelEl = ds.elements.x7fe00010;
  if (!pixelEl) throw new DicomError("This DICOM file has no image (no Pixel Data).");

  const rows = ds.uint16("x00280010");
  const cols = ds.uint16("x00280011");
  const samples = ds.uint16("x00280002") ?? 1;
  const photometric = (ds.string("x00280004") || "MONOCHROME2").trim();
  const bitsAllocated = ds.uint16("x00280100");
  const bitsStored = ds.uint16("x00280101") ?? bitsAllocated;
  const pixelRepresentation = ds.uint16("x00280103") ?? 0;
  const frames = Number(ds.string("x00280008") ?? 1) || 1;

  if (!rows || !cols) throw new DicomError("This DICOM file has no image dimensions.");
  if (samples !== 1 || !/^MONOCHROME[12]$/.test(photometric)) {
    throw new DicomError(`Only grayscale radiographs are supported (this file is ${photometric}).`);
  }
  if (frames !== 1) throw new DicomError(`Only single-frame images are supported (this file has ${frames} frames).`);
  if (bitsAllocated !== 8 && bitsAllocated !== 16) throw new DicomError(`Unsupported pixel depth (${bitsAllocated} bits allocated).`);

  const pixels = rows * cols;
  const bytesPerSample = bitsAllocated / 8;
  const frame = () => (pixelEl.basicOffsetTable?.length
    ? dicomParser.readEncapsulatedImageFrame(ds, pixelEl, 0)
    : dicomParser.readEncapsulatedPixelDataFromFragments(ds, pixelEl, 0, pixelEl.fragments.length));

  let raw; // sample bytes, little-endian
  let decodedBytesPerSample = bytesPerSample;
  switch (ts) {
    case TS.IMPLICIT_LE:
    case TS.EXPLICIT_LE:
    case TS.EXPLICIT_BE: {
      if (pixelEl.length < pixels * bytesPerSample) throw new DicomError("Pixel data is shorter than the image dimensions require.");
      raw = new Uint8Array(ds.byteArray.buffer, ds.byteArray.byteOffset + pixelEl.dataOffset, pixels * bytesPerSample);
      if (ts === TS.EXPLICIT_BE && bytesPerSample === 2) {
        raw = raw.slice();
        for (let i = 0; i < raw.length; i += 2) { const t = raw[i]; raw[i] = raw[i + 1]; raw[i + 1] = t; }
      }
      break;
    }
    case TS.RLE:
      raw = decodeRle(frame(), pixels, bytesPerSample);
      break;
    case TS.JPEG_LOSSLESS:
    case TS.JPEG_LOSSLESS_SV1:
      raw = await decodeJpegLossless(frame());
      decodedBytesPerSample = raw.length / pixels;
      break;
    case TS.JPEG_LS_LOSSLESS:
    case TS.JPEG_LS_NEAR: {
      const r = await decodeWithWasm("charlswasm_decode", "JpegLSDecoder", frame(), fetchBinary);
      raw = r.bytes;
      decodedBytesPerSample = raw.length / pixels;
      break;
    }
    case TS.J2K_LOSSLESS:
    case TS.J2K: {
      const r = await decodeWithWasm("openjpegwasm_decode", "J2KDecoder", frame(), fetchBinary);
      raw = r.bytes;
      decodedBytesPerSample = raw.length / pixels;
      break;
    }
    case TS.JPEG_BASELINE:
      if (bitsAllocated !== 8) throw new DicomError("JPEG Baseline DICOM must be 8-bit.");
      raw = await decodeJpegBaseline(frame(), cols, rows);
      break;
    default:
      throw new DicomError(`Unsupported DICOM compression: ${TS_NAMES[ts] ?? ts}. Re-export the image uncompressed.`);
  }
  if (decodedBytesPerSample !== 1 && decodedBytesPerSample !== 2) throw new DicomError("Decoded pixel data has an unexpected size.");

  // Stored values: keep the low BitsStored bits, sign-extend if signed.
  const stored = new Int32Array(pixels);
  const mask = bitsStored >= 32 ? -1 : (1 << bitsStored) - 1;
  const signBit = 1 << (bitsStored - 1);
  for (let i = 0; i < pixels; i++) {
    let v = decodedBytesPerSample === 2 ? raw[2 * i] | (raw[2 * i + 1] << 8) : raw[i];
    v &= mask;
    if (pixelRepresentation === 1 && v & signBit) v -= signBit << 1;
    stored[i] = v;
  }

  // Modality LUT: a LUT sequence takes precedence over rescale.
  let values = stored;
  let slope = 1;
  let intercept = 0;
  const modalityLutItem = ds.elements.x00283000?.items?.[0];
  const modalityLut = modalityLutItem ? readLut(modalityLutItem, pixelRepresentation) : null;
  if (modalityLut) {
    const { first, table } = modalityLut;
    values = new Int32Array(pixels);
    for (let i = 0; i < pixels; i++) values[i] = table[Math.min(Math.max(stored[i] - first, 0), table.length - 1)];
  } else {
    const s = numbers(ds, "x00281053")[0];
    const b = numbers(ds, "x00281052")[0];
    if (Number.isFinite(s) && s !== 0) slope = s;
    if (Number.isFinite(b)) intercept = b;
  }

  // VOI options, in pydicom's default order of preference: LUT sequence items, then windows.
  const voi = [];
  for (const item of ds.elements.x00283010?.items ?? []) {
    const lut = readLut(item, pixelRepresentation);
    if (lut) voi.push({ type: "lut", label: lut.explanation || `VOI LUT ${voi.length + 1}`, lut });
  }
  const centers = numbers(ds, "x00281050");
  const widths = numbers(ds, "x00281051");
  const explanations = strings(ds, "x00281055");
  const fn = (ds.string("x00281056") || "LINEAR").trim().toUpperCase();
  for (let i = 0; i < Math.min(centers.length, widths.length); i++) {
    if (!(widths[i] >= 1) && fn !== "LINEAR_EXACT" && fn !== "SIGMOID") continue;
    if (!(widths[i] > 0)) continue;
    voi.push({
      type: "window", center: centers[i], width: widths[i], fn,
      label: `${explanations[i] || "Window"} (C ${centers[i]}, W ${widths[i]})`,
    });
  }
  voi.push({ type: "range", label: "Full pixel range" });

  const lutShape = (ds.string("x20500020") || "").trim().toUpperCase();
  const invert = lutShape ? lutShape === "INVERSE" : photometric === "MONOCHROME1";
  const sex = (ds.string("x00100040") || "").trim().toUpperCase();

  return {
    width: cols, height: rows, values, slope, intercept, voi, invert,
    info: {
      transferSyntax: ts, photometric, bitsStored, presentationLutShape: lutShape || null,
      modality: (ds.string("x00080060") || "").trim() || null,
      bodyPart: (ds.string("x00180015") || "").trim() || null,
      laterality: (ds.string("x00200062") || ds.string("x00200060") || "").trim() || null,
      patientSex: sex === "M" || sex === "F" ? sex : null,
    },
  };
}

/**
 * Apply VOI + presentation transforms and quantize to 8 bits.
 * @param {object} image result of parseDicom()
 * @param {number} [voiIndex] index into image.voi (default 0, the file's first-choice VOI transform)
 * @returns {Uint8Array} length width * height, bone bright
 */
export function renderDicom(image, voiIndex = 0) {
  const { values, slope, intercept, invert } = image;
  const voi = image.voi[voiIndex] ?? image.voi[0];
  const n = values.length;
  const out = new Uint8Array(n);
  const put = (i, y) => { // y in [0, 1]
    const v = invert ? 1 - y : y;
    out[i] = Math.round((v < 0 ? 0 : v > 1 ? 1 : v) * 255);
  };

  if (voi.type === "lut") {
    const { first, bits, table } = voi.lut;
    const max = 2 ** bits - 1;
    const last = table.length - 1;
    for (let i = 0; i < n; i++) {
      const x = Math.round(values[i] * slope + intercept) - first;
      put(i, table[x < 0 ? 0 : x > last ? last : x] / max);
    }
  } else if (voi.type === "window") {
    const { center: c, width: w, fn } = voi;
    for (let i = 0; i < n; i++) {
      const x = values[i] * slope + intercept;
      let y;
      if (fn === "SIGMOID") y = 1 / (1 + Math.exp((-4 * (x - c)) / w));
      else if (fn === "LINEAR_EXACT") y = (x - c) / w + 0.5;
      else if (x <= c - 0.5 - (w - 1) / 2) y = 0; // PS3.3 C.11.2.1.2.1
      else if (x > c - 0.5 + (w - 1) / 2) y = 1;
      else y = (x - (c - 0.5)) / (w - 1) + 0.5;
      put(i, y);
    }
  } else {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < n; i++) { const v = values[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
    const span = hi > lo ? hi - lo : 1;
    for (let i = 0; i < n; i++) put(i, (values[i] - lo) / span);
  }
  return out;
}
