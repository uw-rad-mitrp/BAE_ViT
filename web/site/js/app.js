// UI thread: file selection, controls and display. All image work happens in js/worker.js.

const $ = (id) => document.getElementById(id);
const el = {
  file: $("file"), dropzone: $("dropzone"), example: $("example"), fileRow: $("file-row"), fileInfo: $("file-info"), remove: $("remove"),
  sexField: $("sex-field"), sexHint: $("sex-hint"), voiField: $("voi-field"), voi: $("voi"), invert: $("invert"),
  canvas: $("preview"), caption: $("preview-caption"),
  result: $("result"), value: $("result-value"), detail: $("result-detail"),
  statusBox: document.querySelector(".status"), status: $("status"), progress: $("progress"),
  statusDetail: $("status-detail"), statusDetails: $("status-details"), loadModel: $("load-model"), unsupported: $("unsupported"),
  previewBox: document.querySelector(".preview"),
};
const sexInputs = [...document.querySelectorAll('input[name="sex"]')];
const modeInputs = [...document.querySelectorAll('input[name="mode"]')];
const selectedMode = () => modeInputs.find((i) => i.checked)?.value ?? "center";
const SEX_HINT = el.sexHint.textContent;
const CAPTION = el.caption.textContent;
const RELOAD_FLAG = "baevit-isolation-reload";

// Trusted Types: the only script URLs this page ever creates are its own worker and service worker.
const policy = window.trustedTypes?.createPolicy("baevit", {
  createScriptURL: (value) => {
    const url = new URL(value, document.baseURI);
    if (url.origin !== location.origin) throw new TypeError(`Blocked script URL: ${url.href}`);
    return url.href;
  },
});
const scriptURL = (relative) => {
  const url = new URL(relative, import.meta.url).href;
  return policy ? policy.createScriptURL(url) : url;
};

const state = { ready: false, loadProgress: null, fileId: 0, fileName: "", opened: false, seq: 0, shown: 0, example: null };
const EXAMPLE_LABEL = el.example.textContent;
let worker = null;

const selectedSex = () => sexInputs.find((i) => i.checked)?.value ?? null;

function formatAge(months) {
  const m = Math.max(0, months);
  let years = Math.floor(m / 12);
  let rem = Math.round(m - years * 12);
  if (rem === 12) { years += 1; rem = 0; }
  return { main: `${years} y ${rem} mo`, months: `${m.toFixed(1)} months` };
}

const waitingText = () => (state.loadProgress !== null && state.loadProgress < 1
  ? `Waiting for the model to download: ${Math.round(state.loadProgress * 100)}%…`
  : "Waiting for the model to start…");

function setResult(value, detail, cls = "") {
  el.result.className = `result ${cls}`.trim();
  el.previewBox.classList.toggle("busy", cls === "busy" && state.opened === false);
  el.result.setAttribute("aria-busy", String(cls === "busy"));
  if (value !== null) el.value.textContent = value;
  el.detail.textContent = detail;
  if (value !== null) delete el.result.dataset.months;
}

function requestRun() {
  if (!state.opened) return;
  const sex = selectedSex();
  el.sexField.classList.toggle("missing", sex === null);
  const seq = ++state.seq;
  worker.postMessage({
    type: "run", id: state.fileId, seq,
    male: sex === null || !state.ready ? null : sex === "male",
    voiIndex: Math.max(0, el.voi.selectedIndex), invert: el.invert.checked, mode: selectedMode(),
  });
  if (sex === null) setResult("–", "Select sex to get an estimate.");
  else if (!state.ready) setResult("–", waitingText(), "busy waiting");
  else setResult(null, selectedMode() === "multi" ? "Estimating: crop 1 of 10…" : "Estimating…", "busy");
}

function resetInputs() {
  for (const input of sexInputs) input.checked = false; // never carry sex over from the previous image
  el.sexHint.textContent = SEX_HINT;
  el.sexField.classList.remove("missing");
  el.voi.replaceChildren();
  el.voiField.hidden = true;
  el.invert.checked = false;
}

function clearPreview() {
  el.canvas.width = 512;
  el.canvas.height = 512;
  el.canvas.setAttribute("aria-label", "No image loaded yet");
  el.caption.textContent = CAPTION;
}

function openFile(file, example = null) {
  if (!file || !worker) return;
  state.example = example; // { sex, referenceMonths } for the built-in example, otherwise null
  state.fileId += 1;
  state.opened = false;
  state.fileName = file.name || "Pasted image";
  resetInputs();
  el.fileRow.hidden = false;
  el.fileInfo.textContent = `${state.fileName}: reading…`;
  setResult("–", "Reading image…", "busy");
  worker.postMessage({ type: "open", id: state.fileId, file });
}

async function openExample() {
  const { src, name, sex, referenceMonths } = el.example.dataset;
  el.example.disabled = true;
  el.example.textContent = "Loading example…";
  setResult("–", "Loading the example image…", "busy");
  try {
    const response = await fetch(new URL(`../${src}`, import.meta.url));
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    openFile(new File([await response.blob()], name, { type: "image/png" }), { sex, referenceMonths: Number(referenceMonths) });
  } catch {
    setResult("–", "The example image could not be loaded. Check your connection and try again.", "error");
  } finally {
    el.example.disabled = false;
    el.example.textContent = EXAMPLE_LABEL;
  }
}

function removeFile() {
  state.example = null;
  state.fileId += 1;
  state.opened = false;
  worker?.postMessage({ type: "close" });
  el.file.value = "";
  el.fileRow.hidden = true;
  resetInputs();
  clearPreview();
  setResult("–", "Choose a radiograph and select sex.");
  el.file.focus();
}

/** Draw the whole resized radiograph and outline what the model sees (one center crop, or the ten multi-crops). */
function drawPreview({ width, height, pixels }, boxes, mode) {
  el.canvas.width = width;
  el.canvas.height = height;
  const ctx = el.canvas.getContext("2d");
  const img = ctx.createImageData(width, height);
  const out = new Uint32Array(img.data.buffer);
  for (let i = 0; i < pixels.length; i++) out[i] = 0xff000000 | (pixels[i] * 0x010101);
  ctx.putImageData(img, 0, 0);
  ctx.strokeStyle = "#6cb4ff";
  if (mode === "multi") {
    ctx.lineWidth = 2;
    ctx.globalAlpha = 0.7;
    for (const box of boxes) ctx.strokeRect(box.left + 1, box.top + 1, box.size - 2, box.size - 2);
    ctx.globalAlpha = 1;
    el.canvas.setAttribute("aria-label", `Radiograph preview with the ${boxes.length} square crops used by the model outlined`);
    el.caption.textContent = `The model sees the ${boxes.length} outlined crops, one at a time, and reports the median of its ${boxes.length} estimates.`;
    return;
  }
  const [box] = boxes;
  ctx.fillStyle = "rgb(0 0 0 / 0.6)";
  ctx.fillRect(0, 0, width, box.top);
  ctx.fillRect(0, box.top + box.size, width, height - box.top - box.size);
  ctx.fillRect(0, box.top, box.left, box.size);
  ctx.fillRect(box.left + box.size, box.top, width - box.left - box.size, box.size);
  ctx.lineWidth = 3;
  ctx.strokeRect(box.left + 1.5, box.top + 1.5, box.size - 3, box.size - 3);
  const cut = width > height ? "left and right edges" : height > width ? "top and bottom" : null;
  el.canvas.setAttribute("aria-label", `Radiograph preview with the square region used by the model outlined${cut ? `; the ${cut} are outside it` : ""}`);
  el.caption.textContent = cut
    ? `The model sees only the outlined square. The dimmed ${cut} of the radiograph are ignored.`
    : "The model sees the outlined square.";
}

function onWorkerMessage({ data }) {
  switch (data.type) {
    case "status":
      state.loadProgress = data.progress;
      el.status.textContent = data.progress === null ? data.text : `${data.text} ${Math.round(data.progress * 100)}%`;
      if (data.progress !== null) el.progress.value = data.progress; else el.progress.removeAttribute("value");
      // Anyone already waiting for an estimate sees the same progress next to the result.
      if (el.result.classList.contains("waiting")) el.detail.textContent = waitingText();
      break;
    case "ready": {
      state.ready = true;
      el.progress.hidden = true;
      el.statusBox.classList.add("ready");
      el.statusDetails.hidden = false;
      const b = data.backend;
      const how = b.name === "webgpu" ? "WebGPU" : `WebAssembly, ${b.threads} thread${b.threads === 1 ? "" : "s"}`;
      el.status.textContent = `Model ready (${how})`;
      el.statusDetail.textContent =
        `${(data.modelBytes / 1e6).toFixed(0)} MB model ${data.fromCache ? "loaded from this browser's storage" : "downloaded and stored in this browser"} ` +
        `in ${(data.loadMs / 1000).toFixed(1)} s. Start-up check against the PyTorch reference passed (difference ${b.selfTestError.toFixed(4)} months).` +
        (data.notes.length ? ` Fallback used: ${data.notes.join("; ")}.` : "");
      document.documentElement.dataset.ready = b.name;
      if (state.opened) requestRun();
      break;
    }
    case "opened": {
      if (data.id !== state.fileId) return;
      state.opened = true;
      const kind = data.kind === "dicom" ? "DICOM" : "image";
      const extra = data.kind === "dicom" ? [data.info.modality, data.info.bodyPart].filter(Boolean).join(", ") : "";
      el.fileInfo.textContent = `${state.fileName}: ${kind}, ${data.width} × ${data.height}${extra ? `, ${extra}` : ""}`;
      el.voi.replaceChildren(...data.voi.map((label) => new Option(label)));
      el.voiField.hidden = data.voi.length < 2;
      if (state.example) {
        sexInputs.find((i) => i.value === state.example.sex).checked = true;
        el.sexHint.textContent = "Set from the example's record. Change it to see how sex affects the estimate.";
      } else if (data.info.patientSex) {
        sexInputs.find((i) => i.value === (data.info.patientSex === "M" ? "male" : "female")).checked = true;
        el.sexHint.textContent = `Set from the DICOM header (Patient's Sex: ${data.info.patientSex}). Change it if that is wrong.`;
      }
      requestRun();
      break;
    }
    case "preview":
      if (data.id !== state.fileId || data.seq < state.shown) return;
      state.shown = data.seq;
      drawPreview(data.preview, data.boxes, data.mode);
      break;
    case "progress":
      if (data.id === state.fileId && data.seq === state.seq) setResult(null, `Estimating: crop ${data.done + 1} of ${data.total}…`, "busy");
      break;
    case "result": {
      if (data.id !== state.fileId || data.seq !== state.seq) return; // superseded
      const age = formatAge(data.months);
      const how = data.mode === "multi"
        ? ` Median of ${data.crops} crops (range ${Math.max(0, data.min).toFixed(1)} to ${Math.max(0, data.max).toFixed(1)}).`
        : "";
      const reference = state.example ? ` Radiologist reading for this example: ${state.example.referenceMonths} months.` : "";
      const timing = data.cached
        ? "Already computed for these settings."
        : `Computed on this device in ${(data.ms / 1000).toFixed(data.mode === "multi" ? 1 : 2)} s.`;
      setResult(age.main, `${age.months}, ${data.male ? "male" : "female"}.${how} ${timing}${reference}`);
      el.result.dataset.cached = String(Boolean(data.cached));
      el.result.dataset.months = String(data.months);
      el.result.dataset.mode = data.mode;
      break;
    }
    case "error":
      if (data.stage === "init") {
        el.statusBox.classList.add("error");
        el.progress.hidden = true;
        el.status.textContent = data.message;
        document.documentElement.dataset.ready = "error";
      } else if (data.id === state.fileId) {
        if (data.stage === "open") { state.opened = false; el.fileInfo.textContent = `${state.fileName}: could not be read.`; }
        setResult("–", data.message, "error");
      }
      break;
  }
}

/**
 * Register the service worker (offline use + security headers). If the page is not yet cross-origin
 * isolated and the service worker has just taken control, reload once so its headers apply and
 * WebAssembly threads become available. Returns false if a reload is under way.
 */
async function setUpServiceWorker() {
  if (!("serviceWorker" in navigator) || !window.isSecureContext) return true;
  try {
    const registration = await navigator.serviceWorker.register(scriptURL("../sw.js"), { scope: new URL("../", import.meta.url).pathname });
    if (window.crossOriginIsolated) { sessionStorage.removeItem(RELOAD_FLAG); return true; }
    if (!navigator.serviceWorker.controller && !registration.active) {
      // First visit: wait (briefly) for the new worker to take control.
      await Promise.race([
        new Promise((resolve) => navigator.serviceWorker.addEventListener("controllerchange", resolve, { once: true })),
        new Promise((resolve) => setTimeout(resolve, 4000)),
      ]);
    }
    if (navigator.serviceWorker.controller && !sessionStorage.getItem(RELOAD_FLAG)) {
      sessionStorage.setItem(RELOAD_FLAG, "1");
      location.reload();
      return false;
    }
  } catch { /* storage or registration blocked: carry on single-threaded */ }
  return true;
}

function startWorker() {
  worker = new Worker(scriptURL("./worker.js"), { type: "module" });
  worker.onmessage = onWorkerMessage;
  worker.onerror = (e) => {
    el.statusBox.classList.add("error");
    el.progress.hidden = true;
    el.status.textContent = `The model could not be started (${e.message || "the inference worker failed to load"}).`;
    document.documentElement.dataset.ready = "error";
  };
}

function loadModel() {
  el.statusBox.classList.remove("idle");
  el.loadModel.hidden = true;
  el.progress.hidden = false;
  const prefer = new URLSearchParams(location.search).get("backend") === "webgpu" ? "webgpu" : "wasm";
  worker.postMessage({ type: "init", prefer });
}

async function main() {
  if (typeof Worker !== "function" || typeof WebAssembly !== "object" || typeof OffscreenCanvas !== "function") {
    el.unsupported.hidden = false;
    el.statusBox.hidden = true;
    return;
  }
  if (!(await setUpServiceWorker())) return;
  startWorker();

  el.file.addEventListener("change", () => openFile(el.file.files[0]));
  for (const type of ["dragenter", "dragover"]) {
    el.dropzone.addEventListener(type, (e) => { e.preventDefault(); el.dropzone.classList.add("dragover"); });
  }
  for (const type of ["dragleave", "drop"]) {
    el.dropzone.addEventListener(type, (e) => { e.preventDefault(); el.dropzone.classList.remove("dragover"); });
  }
  el.dropzone.addEventListener("drop", (e) => openFile(e.dataTransfer?.files?.[0]));
  // A file dropped outside the drop zone should not navigate away from the page.
  for (const type of ["dragover", "drop"]) window.addEventListener(type, (e) => e.preventDefault());
  document.addEventListener("paste", (e) => {
    const file = e.clipboardData?.files?.[0];
    if (file) { e.preventDefault(); openFile(file); }
  });
  el.remove.addEventListener("click", removeFile);
  el.example.addEventListener("click", openExample);
  for (const input of [...sexInputs, ...modeInputs, el.voi, el.invert]) input.addEventListener("change", requestRun);

  // Respect the Save-Data preference: ask before a large download.
  let modelStored = false;
  try { modelStored = (await caches.keys()).some((key) => key.startsWith("baevit-model-")); } catch { /* no Cache Storage */ }
  if (navigator.connection?.saveData && !modelStored) {
    let size = "";
    try {
      const manifest = await (await fetch(new URL("../model/manifest.json", import.meta.url))).json();
      size = ` (${Math.round((manifest.graph.bytes + manifest.weights.bytes) / 1e6)} MB)`;
    } catch { /* size unknown */ }
    el.progress.hidden = true;
    el.statusBox.classList.add("idle");
    el.status.textContent = "The model has not been downloaded because data saving is on.";
    el.loadModel.textContent = `Download model${size}`;
    el.loadModel.hidden = false;
    el.loadModel.addEventListener("click", loadModel, { once: true });
  } else {
    loadModel();
  }
}

main();
