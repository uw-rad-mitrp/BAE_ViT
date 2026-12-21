// End-to-end check in a real browser (Chrome via Playwright).
// Loads the page from a plain static server (no special headers, like GitHub Pages), feeds it sample files and
// compares the displayed estimates with PyTorch references from tests/reference.py. Also checks cross-origin
// isolation via the service worker, the content security policy, offline use, and accessibility (axe-core).
// Usage: node tests/e2e.mjs REFERENCE.json FILE [FILE ...]
//   env: HEADERS=1 (server sends COOP/COEP itself), BASE=/BAE_ViT/ (serve under a sub-path, like a GitHub project site),
//        BACKEND=webgpu, CHROME=/path, SHOTS=/dir
import { chromium } from 'playwright-core';
import { AxeBuilder } from '@axe-core/playwright';
import { spawn, execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const [refPath, ...files] = process.argv.slice(2);
const ref = JSON.parse(fs.readFileSync(refPath, 'utf8'));
const backend = process.env.BACKEND || '';
const shots = process.env.SHOTS || '/tmp';
const port = 8700 + Math.floor(Math.random() * 200);
const base = process.env.BASE || '/';
let serveDir = [];
if (base !== '/') { // mount site/ under the sub-path via a symlink in a temp root
  const root = fs.mkdtempSync('/tmp/baevit-root-'); fs.symlinkSync(path.resolve('site'), path.join(root, base.replaceAll('/', '')));
  serveDir = ['--dir', root];
}
const server = spawn('python3', ['tools/serve.py', '--port', String(port), ...serveDir, ...(process.env.HEADERS === '1' ? ['--isolate'] : [])], { stdio: ['ignore', 'pipe', 'inherit'] });
await new Promise((r) => server.stdout.once('data', r));
const origin = `http://127.0.0.1:${port}`;

const userDir = fs.mkdtempSync('/tmp/baevit-e2e-');
const rss = () => { // resident memory of the largest renderer process (the page and its workers)
  try {
    const rows = execSync(`ps -eo rss,args | grep -- '--user-data-dir=${userDir}' | grep -v grep`).toString().trim().split('\n')
      .filter((l) => /--type=renderer/.test(l)).map((l) => parseInt(l) / 1024);
    return `${Math.max(...rows).toFixed(0)} MB`;
  } catch { return '?'; }
};
const gpuArgs = backend === 'webgpu' ? ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist'] : [];
const ctx = await chromium.launchPersistentContext(userDir, {
  executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true, args: ['--no-sandbox', ...gpuArgs],
  viewport: { width: 1280, height: 900 }, colorScheme: 'dark',
});
const page = await ctx.newPage();
const problems = []; const requests = [];
let phase = 'load';
page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') problems.push(`[${m.type()} during ${phase}] ${m.text()}`); });
page.on('pageerror', (e) => problems.push(`[pageerror] ${e.message}`));
ctx.on('request', (r) => requests.push(r.url()));
ctx.on('requestfailed', (r) => { if (!expectFailures) problems.push(`[requestfailed] ${r.url()} ${r.failure()?.errorText}`); });
let expectFailures = false;

let fail = 0;
const check = (ok, label) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}`); if (!ok) fail = 1; };
const waitReady = async () => {
  for (let i = 0; i < 400; i++) { // survives the one-time isolation reload
    try { const r = await page.evaluate(() => document.documentElement.dataset.ready); if (r) return r; } catch { /* navigating */ }
    await page.waitForTimeout(500);
  }
  throw new Error('model did not become ready');
};
const axe = async (label) => {
  phase = `axe ${label}`; await page.waitForTimeout(400); // let colour transitions finish
  const r = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice']).analyze();
  check(r.violations.length === 0, `axe-core (${label}): ${r.violations.length} violations, ${r.passes.length} rules passed` +
    r.violations.map((v) => `\n       - ${v.id}: ${v.help} [${v.nodes.map((n) => n.target.join(' ')).join(', ')}]`).join(''));
};
const estimate = async (sex) => {
  await page.check(`input[name="sex"][value="${sex}"]`, { force: true });
  await page.evaluate(() => document.querySelector('input[name="sex"]:checked').dispatchEvent(new Event('change', { bubbles: true })));
  await page.waitForFunction(() => document.getElementById('result').dataset.months && !document.getElementById('result').classList.contains('busy'), null, { timeout: 120000 });
  return { v: Number(await page.evaluate(() => document.getElementById('result').dataset.months)), detail: await page.textContent('#result-detail'), main: await page.textContent('#result-value') };
};
const openFile = async (f) => {
  const name = path.basename(f);
  await page.setInputFiles('#file', f);
  await page.waitForFunction((n) => /\d+ × \d+/.test(document.getElementById('file-info').textContent) && document.getElementById('file-info').textContent.startsWith(n), name, { timeout: 60000 });
  return name;
};

try {
  const t0 = Date.now();
  await page.goto(`${origin}${base}${backend ? `?backend=${backend}` : ''}`);
  const ready = await waitReady();
  console.log(`ready: ${ready} in ${((Date.now() - t0) / 1000).toFixed(1)} s (first visit, includes service worker install)`);
  console.log(`status: ${await page.textContent('#status')} ${await page.textContent('#status-detail')}`);
  if (ready === 'error') throw new Error('model did not start');
  check(await page.evaluate(() => crossOriginIsolated), 'page is cross-origin isolated (WebAssembly threads available)');
  check(await page.evaluate(() => !!navigator.serviceWorker.controller), 'service worker controls the page');
  console.log(`memory after load: ${rss()}`);
  await axe('empty state, dark');

  // Content security policy: other origins are unreachable from the page and from the inference worker.
  const blocked = (target) => target.evaluate(async () => {
    const seen = new Promise((r) => self.addEventListener('securitypolicyviolation', (e) => r(e.violatedDirective), { once: true }));
    try { await fetch('https://example.com/collect', { method: 'POST', body: 'x', mode: 'no-cors' }); return 'request was sent'; } catch { /* expected */ }
    return Promise.race([seen, new Promise((r) => setTimeout(() => r('no CSP violation event'), 1500))]);
  });
  phase = 'security probes'; expectFailures = true; const before = problems.length;
  const pageBlock = await blocked(page);
  const w = page.workers().find((x) => x.url().endsWith('/js/worker.js'));
  const workerBlock = w ? await blocked(w) : 'worker not found';
  check(pageBlock === 'connect-src', `CSP blocks off-origin requests from the page (${pageBlock})`);
  check(workerBlock === 'connect-src', `CSP blocks off-origin requests from the inference worker (${workerBlock})`);
  check(await page.evaluate(() => { try { document.body.insertAdjacentHTML('beforeend', '<i></i>'); return false; } catch { return true; } }), 'Trusted Types blocks HTML injection sinks');
  await page.waitForTimeout(300); problems.length = before; expectFailures = false; phase = 'estimates';

  let worst = 0; const times = [];
  for (const f of files) {
    const name = await openFile(f);
    const info = await page.textContent('#file-info');
    const auto = await page.evaluate(() => document.querySelector('input[name="sex"]:checked')?.value ?? null);
    const row = [];
    for (const sex of ['male', 'female']) {
      const r = await estimate(sex);
      const d = Math.abs(r.v - ref[name][sex]); worst = Math.max(worst, d);
      times.push(Number(/in ([\d.]+) s/.exec(r.detail)?.[1]));
      row.push(`${sex} ${r.v.toFixed(2)} (ref ${ref[name][sex].toFixed(2)})`);
    }
    console.log(`     ${info.padEnd(56)} ${row.join(' | ')}${auto ? ` | sex prefilled from header: ${auto}` : ''}`);
  }
  times.sort((a, b) => a - b);
  check(worst <= (ready === 'webgpu' ? 0.5 : 0.05), `worst |browser - PyTorch| = ${worst.toFixed(4)} months over ${files.length} files x 2 sexes; median inference ${times[times.length >> 1]} s`);
  console.log(`memory after ${files.length * 2} inferences: ${rss()}`);
  await axe('result state, dark');
  await page.screenshot({ path: `${shots}/desktop-dark.png`, fullPage: true });
  await page.emulateMedia({ colorScheme: 'light' });
  await axe('result state, light');
  await page.screenshot({ path: `${shots}/desktop-light.png`, fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  check(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), 'no horizontal scrolling at 390 px wide');
  await axe('result state, phone width');
  await page.screenshot({ path: `${shots}/phone-light.png`, fullPage: true });
  await page.setViewportSize({ width: 320, height: 640 });
  check(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), 'reflows at 320 px wide (WCAG 1.4.10)');
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.emulateMedia({ colorScheme: 'dark' });

  // A new image must not inherit the previous image's sex.
  await openFile(files.findLast((f) => !f.endsWith('.dcm') && f !== files.at(-1)) ?? files[0]); // any non-DICOM file other than the one on screen
  check(await page.evaluate(() => document.querySelector('input[name="sex"]:checked') === null), 'sex is cleared when a new non-DICOM image is opened');
  check((await page.textContent('#result-detail')).includes('Select sex'), 'no estimate is shown until sex is selected');

  // Results are reused: switching a setting away and back must not run the model again.
  {
    const f = files.at(-1); const name = await openFile(f);
    const settled = (sex, cached) => page.waitForFunction(([s, c]) => { const r = document.getElementById('result'); return r.dataset.months && !r.classList.contains('busy') && r.dataset.cached === c && document.getElementById('result-detail').textContent.includes(`, ${s}.`); }, [sex, cached], { timeout: 120000 });
    await page.check('input[name="sex"][value="male"]', { force: true }); await settled('male', 'false');
    const first = Number(await page.evaluate(() => document.getElementById('result').dataset.months));
    await page.check('input[name="sex"][value="female"]', { force: true }); await settled('female', 'false');
    const other = Number(await page.evaluate(() => document.getElementById('result').dataset.months));
    await page.check('input[name="sex"][value="male"]', { force: true }); await settled('male', 'true');
    const back = { v: Number(await page.evaluate(() => document.getElementById('result').dataset.months)), detail: await page.textContent('#result-detail') };
    check(back.v === first && other !== first && /Already computed/.test(back.detail) && Math.abs(first - ref[name].male) <= 0.05,
      `switching sex recomputes (${first.toFixed(1)} -> ${other.toFixed(1)}); switching back reuses the earlier result without running the model (${back.v.toFixed(1)})`);
    check(await page.evaluate(() => document.getElementById('invert') === null), 'no invert control on the page');
  }

  // Multi-crop: ten fixed-seed crops, median; must match PyTorch at the same crop positions.
  {
    const f = files.at(-1); const name = await openFile(f);
    await page.check('input[name="mode"][value="multi"]', { force: true });
    const r = await estimate('male');
    const want = ref[name].male_multi;
    check(await page.evaluate(() => document.getElementById('result').dataset.mode) === 'multi' && want !== undefined && Math.abs(r.v - want) <= 0.05,
      `multi-crop estimate matches PyTorch (${r.v.toFixed(2)} vs ${want?.toFixed(2)}): ${r.detail}`);
    await axe('multi-crop result');
    await page.screenshot({ path: `${shots}/multi-crop.png`, fullPage: true });
    await page.check('input[name="mode"][value="center"]', { force: true });
    await page.waitForFunction(() => document.getElementById('result').dataset.mode === 'center' && !document.getElementById('result').classList.contains('busy'), null, { timeout: 120000 });
  }

  // Built-in example: loads, sets sex from its record, and matches PyTorch.
  await page.click('#example');
  await page.waitForFunction(() => document.getElementById('result').dataset.months && !document.getElementById('result').classList.contains('busy'), null, { timeout: 120000 });
  const ex = { v: Number(await page.evaluate(() => document.getElementById('result').dataset.months)), sex: await page.evaluate(() => document.querySelector('input[name="sex"]:checked')?.value), detail: await page.textContent('#result-detail') };
  const exRef = ref['1520.png']?.male;
  check(ex.sex === 'male' && /Radiologist reading for this example: 135 months/.test(ex.detail) && (exRef === undefined || Math.abs(ex.v - exRef) <= 0.05),
    `example image loads with sex preset and reference shown (${ex.v.toFixed(2)} months${exRef === undefined ? '' : `, PyTorch ${exRef.toFixed(2)}`})`);
  await page.screenshot({ path: `${shots}/example.png`, fullPage: true });

  // Remove image
  await page.click('#remove');
  check(await page.evaluate(() => document.getElementById('file-row').hidden && document.getElementById('result-value').textContent === '–'), 'Remove image clears the file, preview and result');

  // Error path
  const bad = path.join(userDir, 'not-an-image.png'); fs.writeFileSync(bad, 'hello');
  await page.setInputFiles('#file', bad);
  await page.waitForFunction(() => document.getElementById('result').classList.contains('error'), null, { timeout: 30000 });
  console.log(`     unreadable file -> "${await page.textContent('#result-detail')}"`);

  // Offline: shell from the service worker cache, model from Cache Storage, inference still works.
  expectFailures = true;
  await ctx.setOffline(true);
  const t1 = Date.now();
  await page.reload();
  const offlineReady = await waitReady();
  check(offlineReady === ready, `works offline after first load (ready in ${((Date.now() - t1) / 1000).toFixed(1)} s): ${await page.textContent('#status-detail')}`);
  const name = await openFile(files[0]);
  const r = await estimate('male');
  check(Math.abs(r.v - ref[name].male) <= 0.05, `offline estimate matches PyTorch (${r.v.toFixed(2)} vs ${ref[name].male.toFixed(2)})`);
  await ctx.setOffline(false);
} catch (e) { fail = 1; console.log('E2E ERROR', e.message); }

const offsite = requests.filter((u) => !u.startsWith(origin) && !u.startsWith('blob:') && !u.startsWith('data:') && !u.startsWith('https://example.com/collect'));
check(offsite.length === 0, `no requests to other origins (${requests.length} requests total)${offsite.length ? ': ' + offsite.join(' ') : ''}`);
console.log(`     runtime files: ${[...new Set(requests.filter((u) => /\/vendor\//.test(u)).map((u) => path.basename(u)))].join(', ')}`);
// ERR_ABORTED: requests cut short by the one-time isolation reload on first visit
const real = problems.filter((p) => !/net::ERR_INTERNET_DISCONNECTED|net::ERR_ABORTED/.test(p));
check(real.length === 0, `browser console clean${real.length ? ':\n       ' + real.join('\n       ') : ''}`);
await ctx.close(); server.kill(); fs.rmSync(userDir, { recursive: true, force: true });
console.log(fail ? 'FAIL' : 'PASS'); process.exit(fail);
