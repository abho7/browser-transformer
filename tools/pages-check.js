// The GitHub Pages deployment checks P1-P4 (results/pages-criteria.json), run
// locally in headless Chrome against a Pages-like static server.
//
//   node tools/pages-check.js --profile <empty directory>
//
// The server serves, read-only, only files git tracks (git ls-files, content
// taken from git itself, not from the working tree), under /browser-transformer/.
// It does not use tools/serve.js. Writes results/pages.json atomically. Refuses
// to run if results/pages.json exists or the criteria file has changed since it
// was locked.

import { spawn, execFileSync } from 'node:child_process';
import { createServer } from 'node:http';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, renameSync, existsSync } from 'node:fs';
import { extname } from 'node:path';

export const LOCKED_SHA256 = 'ba6b21b5b15f1c9ce2f05b502a198b99011da2c0dd5edb2e32050a66f2002967';
export const APP_COMMIT = 'b4a860b';
const ROOT = new URL('..', import.meta.url).pathname;
const PREFIX = '/browser-transformer/';
const sha256 = (b) => createHash('sha256').update(b).digest('hex');
const git = (...a) => execFileSync('git', a, { cwd: ROOT, maxBuffer: 1 << 28 });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function main() {
  if (sha256(readFileSync(`${ROOT}results/pages-criteria.json`)) !== LOCKED_SHA256) throw new Error('results/pages-criteria.json differs from the locked version');
  if (existsSync(`${ROOT}results/pages.json`)) throw new Error('results/pages.json exists; not re-running without a decision');
  const args = process.argv.slice(2);
  const profile = args[args.indexOf('--profile') + 1];
  if (args.indexOf('--profile') < 0 || !profile) throw new Error('usage: node tools/pages-check.js --profile <empty dir>');

  // ---- what would be published: every tracked file, as git stores it ----------
  const served = new Map();
  for (const line of git('ls-files', '-s', '-z').toString('utf8').split('\0').filter(Boolean)) {
    const [meta, path] = line.split('\t');
    served.set(path, meta.split(' ')[1]);
  }
  const blob = (id) => git('cat-file', 'blob', id);

  const servers = [];
  const start = async (mode) => {
    const s = createServer((req, res) => {
      const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
      if (req.method !== 'GET') { res.writeHead(405).end(); return; }
      let rel = null;
      if (mode === 'other-origin') rel = path.slice(1);
      else if (mode === 'wrong-prefix') {
        // Broken layout: web/ under the prefix, every other file only at the root.
        if (path.startsWith(`${PREFIX}web/`)) rel = path.slice(PREFIX.length);
        else if (!path.startsWith(PREFIX)) rel = path.slice(1);
      } else if (path === PREFIX.slice(0, -1)) { res.writeHead(301, { location: PREFIX }).end(); return; }
      else if (path.startsWith(PREFIX)) rel = path.slice(PREFIX.length) || 'index.html';
      if (rel === null || !served.has(rel)) { res.writeHead(404).end('not found'); return; }
      let body = blob(served.get(rel));
      if (mode === 'gate-removed' && rel === 'index.html') body = Buffer.from(body.toString('utf8').replace(/<script>[\s\S]*?<\/script>/, ''));
      res.writeHead(200, { 'content-type': TYPES[extname(rel)] ?? 'application/octet-stream', 'cache-control': 'no-store' }).end(body);
    });
    await new Promise((r) => s.listen(0, '127.0.0.1', r));
    servers.push(s);
    return `http://127.0.0.1:${s.address().port}`;
  };
  const site = await start('pages');
  const wrongPrefix = await start('wrong-prefix');
  const gateRemoved = await start('gate-removed');
  const other = await start('other-origin');

  // ---- the browser -----------------------------------------------------------------
  const chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', [
    '--headless=new', `--user-data-dir=${profile}`, '--no-first-run', '--no-default-browser-check', '--disable-extensions',
    '--disable-background-networking', '--disable-sync', '--disable-component-update', '--remote-debugging-port=0', '--window-size=1100,1300', 'about:blank',
  ], { stdio: 'ignore' });
  let cdp;
  try {
    let portFile = null;
    for (let i = 0; i < 100 && !portFile; i++) { await sleep(100); if (existsSync(`${profile}/DevToolsActivePort`)) portFile = readFileSync(`${profile}/DevToolsActivePort`, 'utf8').split('\n'); }
    if (!portFile || !portFile[1]) throw new Error('Chrome did not start');
    cdp = await connect(`ws://127.0.0.1:${portFile[0]}${portFile[1]}`);
    const out = { criteriaSha256: LOCKED_SHA256, started: new Date().toISOString(), servedFiles: Object.fromEntries(served), outcomes: {}, reported: {} };

    // P1 and P2 on the real layout.
    const p1 = await runP1(cdp, `${site}${PREFIX}web/app.html`);
    const readme = readFileSync(`${ROOT}README.md`, 'utf8');
    const sample = JSON.parse(readFileSync(`${ROOT}results/m4.json`, 'utf8')).samples['greedy-short'].text;
    const p1Pass = (r) => r.loadStatus === 'Committed checkpoint loaded; its SHA-256 matched.' && r.generated === sample;
    const readmeHasSample = readme.includes('```\n' + sample + '\n```');
    // P2's broken version: a stylesheet from another origin, added to the P1 page.
    await p1.page.send('Runtime.evaluate', { expression: `(() => { const l = document.createElement('link'); l.rel = 'stylesheet'; l.href = '${other}/web/app.css?sabotage'; document.head.append(l); })()` });
    await sleep(1500);
    const appOrigin = new URL(site).origin;
    const appRequests = p1.page.requests.filter((u) => !u.includes('?sabotage'));
    const sabotageRequests = p1.page.requests.filter((u) => u.includes('?sabotage'));
    await p1.page.close();

    // P1's broken version: the wrong prefix.
    const p1s = await runP1(cdp, `${wrongPrefix}${PREFIX}web/app.html`, 30000);
    await p1s.page.close();
    out.outcomes.P1 = {
      outcome: p1Pass(p1) && readmeHasSample ? 'pass' : 'fail',
      loadStatus: p1.loadStatus, generatedEqualsReadmeSample: p1.generated === sample, readmeContainsSample: readmeHasSample,
      generated: p1.generated, error: p1.error ?? null,
      sabotage: { wrongPrefix: { loadStatus: p1s.loadStatus, generatedEqualsReadmeSample: p1s.generated === sample, error: p1s.error ?? null, failed: !p1Pass(p1s) } },
      sabotageCaught: !p1Pass(p1s),
    };
    out.reported.p1GenerationSeconds = p1.seconds;

    // P3: the gate, four cases, then its broken version.
    const cases = {
      a: { inject: INJECT.noGpu, message: 'navigator.gpu is missing' },
      b: { inject: INJECT.noAdapter, message: 'no GPU adapter is available' },
      c: { inject: INJECT.deviceFails, message: 'the device request failed' },
      d: { inject: null },
    };
    const p3 = {};
    let gateRequests = [];
    for (const [k, c] of Object.entries(cases)) {
      const r = await runGate(cdp, `${site}${PREFIX}`, c.inject);
      if (k === 'd') gateRequests = r.requests;
      p3[k] = { ...r, requests: r.requests.length };
    }
    const failCaseOk = (r, msg, others) => r.bannerVisible && r.reason.includes(msg) && !others.some((m) => r.reason.includes(m))
      && r.bannerText.includes('desktop Chrome or Edge') && !r.hrefs.some((h) => new URL(h).pathname.endsWith('/web/app.html'));
    const msgs = ['a', 'b', 'c'].map((k) => cases[k].message);
    const p3ok = ['a', 'b', 'c'].every((k) => failCaseOk(p3[k], cases[k].message, msgs.filter((m) => m !== cases[k].message)))
      && !p3.d.bannerVisible && p3.d.hrefs.includes(`${site}${PREFIX}web/app.html`);
    const p3s = await runGate(cdp, `${gateRemoved}${PREFIX}`, INJECT.noGpu);
    const p3sOk = failCaseOk(p3s, cases.a.message, msgs.slice(1));
    out.outcomes.P3 = { outcome: p3ok ? 'pass' : 'fail', cases: p3, sabotage: { gateRemoved: { ...p3s, requests: p3s.requests.length } }, sabotageCaught: !p3sOk };

    // P2 over the P1 page and P3's control case.
    const all = [...appRequests, ...gateRequests];
    const http = all.filter((u) => /^https?:/.test(u));
    const otherOrigin = http.filter((u) => new URL(u).origin !== appOrigin);
    out.outcomes.P2 = {
      outcome: otherOrigin.length === 0 && http.length >= 1 ? 'pass' : 'fail',
      requests: { app: appRequests.length, index: gateRequests.length }, nonHttpRequests: all.filter((u) => !/^https?:/.test(u)),
      otherOriginRequests: otherOrigin,
      sabotage: { otherOriginRequests: sabotageRequests.filter((u) => new URL(u).origin !== appOrigin) },
      sabotageCaught: sabotageRequests.some((u) => new URL(u).origin !== appOrigin),
    };
    out.reported.requestsPerPage = out.outcomes.P2.requests;

    // P4: the app files as served, against the commit E1-E7 checked.
    const p4 = {};
    for (const f of ['web/app.js', 'web/app.html']) {
      const servedBytes = Buffer.from(await (await fetch(`${site}${PREFIX}${f}`)).arrayBuffer());
      p4[f] = { served: sha256(servedBytes), atCommit: sha256(git('show', `${APP_COMMIT}:${f}`)) };
    }
    const altered = Buffer.from(git('show', `${APP_COMMIT}:web/app.js`)); altered[100] ^= 1;
    const sabotageDiffers = sha256(altered) !== p4['web/app.js'].atCommit;
    out.outcomes.P4 = { outcome: Object.values(p4).every((x) => x.served === x.atCommit) ? 'pass' : 'fail', commit: APP_COMMIT, files: p4, sabotage: { oneByteChangedDiffers: sabotageDiffers }, sabotageCaught: sabotageDiffers };

    out.finished = new Date().toISOString();
    writeFileSync(`${ROOT}results/pages.json.tmp`, JSON.stringify(out, null, 2) + '\n');
    renameSync(`${ROOT}results/pages.json.tmp`, `${ROOT}results/pages.json`);
    for (const [k, v] of Object.entries(out.outcomes)) console.log(k, v.outcome, 'sabotage caught:', v.sabotageCaught);
  } finally {
    cdp?.close();
    chrome.kill();
    for (const s of servers) { s.closeAllConnections(); s.close(); }
  }
}

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'application/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8', '.txt': 'text/plain; charset=utf-8', '.md': 'text/markdown; charset=utf-8' };

const INJECT = {
  noGpu: `try { delete Navigator.prototype.gpu; } catch (e) {} if (navigator.gpu) Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined, configurable: true });`,
  noAdapter: `GPU.prototype.requestAdapter = async function () { return null; };`,
  deviceFails: `{ const orig = GPU.prototype.requestAdapter; GPU.prototype.requestAdapter = async function (...a) { const ad = await orig.apply(this, a); if (ad) ad.requestDevice = async () => { throw new Error('injected device failure'); }; return ad; }; }`,
};

// ---- a minimal DevTools Protocol client (one browser connection, flat sessions) -----------
async function connect(url) {
  const ws = new WebSocket(url);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0;
  const pending = new Map(), listeners = new Set();
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.j(new Error(m.error.message)) : p.r(m.result); }
    else for (const l of listeners) l(m);
  };
  const send = (method, params = {}, sessionId) => new Promise((r, j) => { const my = ++id; pending.set(my, { r, j }); ws.send(JSON.stringify({ id: my, method, params, sessionId })); });
  return {
    async newPage() {
      const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
      const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
      const page = { requests: [], send: (m, p) => send(m, p, sessionId), close: () => send('Target.closeTarget', { targetId }) };
      listeners.add((m) => { if (m.sessionId === sessionId && m.method === 'Network.requestWillBeSent') page.requests.push(m.params.request.url); });
      await page.send('Network.enable'); await page.send('Page.enable'); await page.send('Runtime.enable');
      return page;
    },
    close: () => ws.close(),
  };
}
const evaluate = async (page, expression) => (await page.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })).result.value;
async function until(page, expression, timeout) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) { const v = await evaluate(page, expression); if (v) return v; await sleep(200); }
  return null;
}

async function runP1(cdp, url, initTimeout = 120000) {
  const page = await cdp.newPage();
  await page.send('Page.navigate', { url });
  const r = { page, loadStatus: null, generated: null, seconds: null };
  const ready = await until(page, `typeof document.getElementById('load')?.onclick === 'function'`, initTimeout);
  if (!ready) { r.error = `app did not initialise; status: ${await evaluate(page, `document.getElementById('status')?.textContent ?? null`)}`; return r; }
  await evaluate(page, `document.getElementById('load').click()`);
  r.loadStatus = await until(page, `document.getElementById('genStatus').textContent || null`, 60000);
  const t0 = Date.now();
  await evaluate(page, `document.getElementById('generate').click()`);
  const done = await until(page, `/characters in|Error|first/.test(document.getElementById('genStatus').textContent) && !document.getElementById('generate').disabled ? document.getElementById('genStatus').textContent : null`, 120000);
  r.seconds = (Date.now() - t0) / 1000;
  r.genStatus = done;
  r.generated = await evaluate(page, `(() => { const o = document.getElementById('output'); return o.childNodes.length === 2 ? o.childNodes[1].data : null; })()`);
  return r;
}

async function runGate(cdp, url, inject) {
  const page = await cdp.newPage();
  if (inject) await page.send('Page.addScriptToEvaluateOnNewDocument', { source: inject });
  await page.send('Page.navigate', { url });
  await until(page, `document.readyState === 'complete' && document.getElementById('checking')?.hidden === true`, 20000);
  await sleep(300);
  const state = await evaluate(page, `(() => ({
    bannerVisible: !!document.getElementById('banner') && !document.getElementById('banner').hidden,
    reason: document.getElementById('reason')?.textContent ?? '',
    bannerText: document.getElementById('banner')?.textContent ?? '',
    hrefs: [...document.querySelectorAll('a')].map((a) => a.href),
    checkingHidden: document.getElementById('checking')?.hidden ?? null,
  }))()`);
  const requests = page.requests.slice();
  await page.close();
  return { ...state, requests };
}

// Last, so every constant above is initialised before main() runs.
if (process.argv[1] === new URL(import.meta.url).pathname) await main();
