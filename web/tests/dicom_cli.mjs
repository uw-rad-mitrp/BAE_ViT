import fs from 'node:fs';
import { parseDicom, renderDicom, isDicom } from '../site/js/dicom.js';
const [file, outPrefix] = process.argv.slice(2);
const bytes = new Uint8Array(fs.readFileSync(file));
try {
  const img = await parseDicom(bytes, { fetchBinary: async (url) => fs.readFileSync(url) });
  img.voi.forEach((v, i) => fs.writeFileSync(`${outPrefix}.${i}.raw`, renderDicom(img, i)));
  console.log(JSON.stringify({ ok: true, isDicom: isDicom(bytes), width: img.width, height: img.height, invert: img.invert, info: img.info,
    voi: img.voi.map((v) => ({ type: v.type, label: v.label })) }));
} catch (e) { console.log(JSON.stringify({ ok: false, error: e.message, name: e.constructor.name })); }
