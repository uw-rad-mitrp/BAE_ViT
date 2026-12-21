import fs from 'node:fs';
import { prepareInput } from '../site/js/preprocess.js';
const [raw, w, h, out] = process.argv.slice(2);
fs.writeFileSync(out, prepareInput(new Uint8Array(fs.readFileSync(raw)), +w, +h).crop);
