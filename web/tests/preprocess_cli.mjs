import fs from 'node:fs';
import { prepareInput, prepareMultiCrop } from '../site/js/preprocess.js';
// usage: preprocess_cli.mjs IN.raw W H OUT.raw [multi]   (multi: writes the ten crops back to back, prints their offsets)
const [raw, w, h, out, mode] = process.argv.slice(2);
const gray = new Uint8Array(fs.readFileSync(raw));
if (mode === 'multi') {
  const { inputs, boxes } = prepareMultiCrop(gray, +w, +h);
  fs.writeFileSync(out, Buffer.concat(inputs.map((x) => Buffer.from(Uint8Array.from(x, (v) => Math.round(v * 255))))));
  console.log(JSON.stringify(boxes));
} else {
  fs.writeFileSync(out, prepareInput(gray, +w, +h).crop);
}
