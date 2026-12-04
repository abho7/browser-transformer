// M4: runs the app's check mode (web/app.html?check=1) in headless Chrome,
// takes the two screenshots, then computes the float64 references and
// applies results/m4-criteria.json's thresholds.
//
//   caffeinate -i -m node tools/m4.js --profile <empty directory>
//
// Writes results/m4-app.json (raw, from the page), results/m4.json (verdicts,
// atomically) and screenshots/*.png. Refuses to run if results/m4-app.json
// exists or the criteria file has changed since it was locked.

import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, renameSync, existsSync, mkdirSync } from 'node:fs';
import { encodeText } from '../src/data.js';
import { buildForward, paramSpec } from '../src/model.js';
import { evaluateKeeping } from '../src/eval64.js';
import { serve } from './serve.js';

export const LOCKED_SHA256 = '4894016f4a308c8c083d0784a5b19bacc415b555290c20f82fe31db3bc88ad9a';
const ROOT = new URL('..', import.meta.url).pathname;
const read = (p) => readFileSync(`${ROOT}${p}`);
const json = (p) => JSON.parse(read(p));
const sha256 = (b) => createHash('sha256').update(b).digest('hex');
if (sha256(read('results/m4-criteria.json')) !== LOCKED_SHA256) throw new Error('results/m4-criteria.json differs from the locked version');
if (existsSync(`${ROOT}results/m4-app.json`)) throw new Error('results/m4-app.json exists; not re-running without a decision');
const criteria = json('results/m4-criteria.json');
const crit = Object.fromEntries(criteria.criteria.map((c) => [c.id.split('-')[0], c]));
const args = process.argv.slice(2);
const profile = args[args.indexOf('--profile') + 1];
if (args.indexOf('--profile') < 0 || !profile) throw new Error('usage: node tools/m4.js --profile <empty dir>');

// ---- the page, with screenshots -------------------------------------------------------
const server = await serve({ allowedUploads: ['m4-app.json'] });
const other = await serve({ allowedUploads: [] }); // a second origin, only for E7's sabotage
const url = `http://127.0.0.1:${server.port}/web/app.html?check=1&otherPort=${other.port}`;
console.log(`opening ${url}`);
const chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', [
  '--headless=new', `--user-data-dir=${profile}`, '--no-first-run', '--no-default-browser-check', '--disable-extensions',
  '--disable-background-networking', '--disable-sync', '--disable-component-update', '--remote-debugging-port=0', '--window-size=1100,1300', url,
], { stdio: 'ignore' });

async function screenshot(name) {
  const port = readFileSync(`${profile}/DevToolsActivePort`, 'utf8').split('\n')[0];
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const page = targets.find((t) => t.type === 'page' && t.url.includes('/web/app.html'));
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((r, e) => { ws.onopen = r; ws.onerror = e; });
  let id = 0;
  const call = (method, params = {}) => new Promise((resolve) => {
    const my = ++id;
    ws.addEventListener('message', function on(ev) { const m = JSON.parse(ev.data); if (m.id === my) { ws.removeEventListener('message', on); resolve(m.result); } });
    ws.send(JSON.stringify({ id: my, method, params }));
  });
  const { cssContentSize: s } = await call('Page.getLayoutMetrics');
  const shot = await call('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true, clip: { x: 0, y: 0, width: Math.ceil(s.width), height: Math.ceil(s.height), scale: 1 } });
  ws.close();
  mkdirSync(`${ROOT}screenshots`, { recursive: true });
  writeFileSync(`${ROOT}screenshots/${name}.png`, Buffer.from(shot.data, 'base64'));
  console.log(`[screenshot] screenshots/${name}.png`);
}

const outcome = await new Promise((resolve) => {
  const timer = setTimeout(() => resolve({ ok: false, why: 'timed out' }), 3 * 3600e3);
  server.events.on('log', (t) => {
    console.log(`[page] ${t}`);
    const m = /^SCREENSHOT (\S+)/.exec(t);
    if (m) screenshot(m[1]).catch((e) => console.log(`[screenshot] FAILED ${m[1]}: ${e.message}`));
  });
  server.events.on('upload', (name, body) => { const j = JSON.parse(body); if (j.done) { clearTimeout(timer); resolve({ ok: !j.error, why: j.error }); } });
  chrome.on('exit', (code, signal) => { clearTimeout(timer); resolve({ ok: false, why: `Chrome exited (code ${code}, signal ${signal})` }); });
});
chrome.kill('SIGTERM');
await server.close();
await other.close();
if (!outcome.ok) { console.error(`page FAILED: ${outcome.why}`); process.exit(1); }
const app = json('results/m4-app.json');

// ---- float64 references, with this file's own context window -----------------------
const text = read('vendor/tensor-compiler-webgpu/data/alice/alice.txt').toString('utf8');
const { vocab, ids } = encodeText(text);
const V = vocab.length;
const cfg = json('results/m1-criteria.json').configs.full;
const idOf = new Map(vocab.map((c, i) => [c, i]));
const FILL = idOf.get(' ');
const chars = [...text];
const prompts = { short: 'Alice ', exact128: chars.slice(20000, 20128).join(''), long300: chars.slice(131000, 131300).join('') };
for (const k of Object.keys(prompts)) if (app.prompts[k] !== prompts[k]) throw new Error(`the page's prompt ${k} is not the declared one`);
const ckpt = read(json('results/m3-selection.json').selected.checkpoint.file);
const flat = new Float32Array(ckpt.buffer.slice(ckpt.byteOffset, ckpt.byteOffset + ckpt.length));
const params = {};
let off = 0;
for (const [n, shape] of paramSpec(V, cfg)) { const k = shape.reduce((a, b) => a * b, 1); params[n] = Float64Array.from(flat.subarray(off, off + k)); off += k; }
const fwd = buildForward(V, 1, cfg);
/** This file's own window: up to 128 tokens padded with the space character, row n - 1; else the last 128, row 127. */
function refRow(tokens) {
  const n = tokens.length;
  const win = n >= 128 ? tokens.slice(n - 128) : tokens.concat(new Array(128 - n).fill(FILL));
  const row = n >= 128 ? 127 : n - 1;
  const x = new Float64Array(128 * V), y = new Float64Array(128 * V);
  win.forEach((t, i) => { x[i * V + t] = 1; });
  return evaluateKeeping(fwd.graph, { ...params, x, y }, [fwd.logits])[fwd.logits].slice(row * V, (row + 1) * V);
}
const relDiff = (a, b) => { let d = 0, n = 0; for (let i = 0; i < b.length; i++) { d += (a[i] - b[i]) ** 2; n += b[i] ** 2; } return Math.sqrt(d / n); };
const top2 = (r) => { const s = [...r].sort((a, b) => b - a); return s[0] - s[1]; };
const amax = (r) => { let b = 0; for (let i = 1; i < r.length; i++) if (r[i] > r[b]) b = i; return b; };

function judgeRun(run) {
  const prompt = [...prompts[run.prompt]].map((c) => idOf.get(c));
  const res = { steps: run.steps.length, maxRelative: 0, minMargin: Infinity, disagreements: [], mismatches: [], minBoundaryDistance: Infinity };
  run.steps.forEach((s, k) => {
    const f = refRow(prompt.concat(run.tokens.slice(0, k)));
    res.maxRelative = Math.max(res.maxRelative, relDiff(s.row, f));
    const margin = top2(f);
    res.minMargin = Math.min(res.minMargin, margin);
    if (run.decoding === 'greedy') {
      if (s.chosen !== amax(f)) res.disagreements.push({ step: k, gpu: s.chosen, f64: amax(f), margin });
    } else {
      const z = Array.from(f, (x) => x / run.temperature), m = Math.max(...z), w = z.map((x) => Math.exp(x - m)), tot = w.reduce((a, b) => a + b, 0);
      let c = 0, pick = -1, dist = Infinity;
      for (let i = 0; i < w.length; i++) { c += w[i] / tot; dist = Math.min(dist, Math.abs(s.u - c)); if (pick < 0 && s.u < c) pick = i; }
      if (pick < 0) pick = w.length - 1;
      res.minBoundaryDistance = Math.min(res.minBoundaryDistance, dist);
      if (s.chosen !== pick) res.mismatches.push({ step: k, gpu: s.chosen, f64: pick, distance: dist });
    }
  });
  return res;
}
console.log('float64 references for the generation runs');
const judged = {};
for (const [k, r] of [...Object.entries(app.runs), ...Object.entries(app.sabotageRuns)]) { judged[k] = judgeRun(r); console.log(k, JSON.stringify({ maxRelative: judged[k].maxRelative, disagreements: judged[k].disagreements.length, mismatches: judged[k].mismatches.length })); }

// ---- verdicts ------------------------------------------------------------------------
const out = {};
{
  const t = crit.E1.threshold, m3 = json('results/m3-train.json').runs.find((r) => r.peak === 5e-4).loss;
  const firstDiff = (a) => { const i = a.findIndex((x, k) => x !== m3[k]); return i; };
  const differing = app.E1.losses.filter((x, k) => x !== m3[k]).length;
  const lr10 = firstDiff(app.E1.sabotage.lr10x), b = app.E1.sabotage['batch-2500'], bFirst = firstDiff(b);
  const caught = { lr10x: lr10 >= 0, 'batch-2500': bFirst === 2500 };
  out.E1 = { outcome: app.E1.losses.length === t.steps && differing === t.differing_steps && caught.lr10x && caught['batch-2500'] ? 'pass' : 'fail',
    steps: app.E1.losses.length, differingSteps: differing, sabotage: { lr10xFirstDifferingStep: lr10, batch2500FirstDifferingStep: bFirst }, sabotageCaught: caught };
}
{
  const t = crit.E2.threshold, g = ['greedy-short', 'greedy-exact128', 'greedy-long300'].map((k) => judged[k]);
  const maxRel = Math.max(...g.map((r) => r.maxRelative)), steps = g.reduce((a, r) => a + r.steps, 0);
  const bad = g.flatMap((r) => r.disagreements).filter((d) => d.margin >= 1e-3).length;
  const detects = (r) => r.maxRelative > t.logit_row_relative || r.disagreements.some((d) => d.margin >= 1e-3);
  const caught = { 'row-n': detects(judged['greedy-short-row-n']), 'late-window': detects(judged['greedy-long300-late-window']) };
  out.E2 = { outcome: steps === t.steps && maxRel <= t.logit_row_relative && bad === 0 && caught['row-n'] && caught['late-window'] ? 'pass' : 'fail',
    steps, maxLogitRowRelative: maxRel, smallestTopTwoMargin: Math.min(...g.map((r) => r.minMargin)), disagreements: g.flatMap((r) => r.disagreements), sabotageCaught: caught,
    sabotageMeasured: { 'row-n': { maxRelative: judged['greedy-short-row-n'].maxRelative }, 'late-window': { maxRelative: judged['greedy-long300-late-window'].maxRelative } } };
}
{
  const t = crit.E3.threshold, r = judged['sample-short-t0.8-seed1'];
  const outside = r.mismatches.filter((m) => m.distance >= 1e-5).length;
  const det = (k) => judged[k].mismatches.filter((m) => m.distance >= 1e-5).length;
  const caught = { 'no-softmax': det('sample-short-no-softmax') >= 1, 'temp-mul': det('sample-short-temp-mul') >= 1 };
  out.E3 = { outcome: r.steps === t.steps && outside === t.mismatches_outside_boundary_band && caught['no-softmax'] && caught['temp-mul'] ? 'pass' : 'fail',
    steps: r.steps, mismatches: r.mismatches, smallestBoundaryDistance: r.minBoundaryDistance, maxLogitRowRelative: r.maxRelative, sabotageCaught: caught,
    sabotageMismatchesOutsideBand: { 'no-softmax': det('sample-short-no-softmax'), 'temp-mul': det('sample-short-temp-mul') } };
}
{
  const differ = (entries) => entries.reduce((a, e) => a + e.rows.slice(1).reduce((b, row) => b + row.filter((x, i) => x !== e.rows[0][i]).length, 0), 0);
  const real = differ(app.E4.real), sab = Object.fromEntries(Object.entries(app.E4.sabotage).map(([k, v]) => [k, differ(v)]));
  out.E4 = { outcome: real === crit.E4.threshold.differing_bit_patterns && sab['all-visible'] > 0 && sab['last-block-plus-one'] > 0 ? 'pass' : 'fail',
    contextLengths: app.E4.lengths, fillers: app.E4.fillers.map((i) => vocab[i]), differingValues: real, sabotageDifferingValues: sab };
}
{
  const expTrain = app.E1.losses.map((l, i) => [i + 1, l]), expVal = app.E1.validation;
  const count = (drawn) => {
    let bad = Math.abs(drawn.train.length - expTrain.length) + Math.abs(drawn.validation.length - expVal.length);
    const n = Math.min(drawn.train.length, expTrain.length);
    for (let i = 0; i < n; i++) if (drawn.train[i][0] !== expTrain[i][0] || drawn.train[i][1] !== expTrain[i][1]) bad++;
    for (let i = 0; i < Math.min(drawn.validation.length, expVal.length); i++) if (drawn.validation[i][0] !== expVal[i][0] || drawn.validation[i][1] !== expVal[i][1]) bad++;
    return bad;
  };
  const real = count(app.E5.drawn), sab = Object.fromEntries(Object.entries(app.E5.sabotage).map(([k, v]) => [k, count(v)]));
  out.E5 = { outcome: real === 0 && sab['moving-average'] > 0 && sab['drop-10th'] > 0 ? 'pass' : 'fail', missingOrDifferingPoints: real, sabotageMissingOrDiffering: sab };
}
out.E6 = { outcome: app.E6.committedLoads && !app.E6.alteredLoads && app.E6.sabotageSkipShaAlteredLoads ? 'pass' : 'fail', ...app.E6,
  note: 'sabotageSkipShaAlteredLoads true means the check sees the altered copy load when the SHA-256 check is skipped, i.e. the sabotage is caught' };
{
  const ext = (list) => list.filter((e) => e.origin !== app.E7.pageOrigin);
  out.E7 = { outcome: ext(app.E7.real).length === 0 && ext(app.E7.sabotage).length > 0 ? 'pass' : 'fail',
    requests: app.E7.real.length, externalRequests: ext(app.E7.real), sabotageExternalRequests: ext(app.E7.sabotage) };
}
const median = (a) => { const s = [...a].sort((x, y) => x - y); const n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
const greedy = ['greedy-short', 'greedy-exact128', 'greedy-long300'].map((k) => app.runs[k]);
const result = {
  criteriaSha256: LOCKED_SHA256, adapter: app.adapter, outcomes: out,
  reported: {
    msPerTrainingStepMedian100to3999: median(app.E1.ms.slice(100, 4000)),
    m3HarnessMsPerStep: json('results/m3-selection.json').msPerStepMedian100to3999.find((r) => r.peak === 5e-4).ms,
    greedyCharactersPerSecond: greedy.reduce((a, r) => a + r.tokens.length, 0) / greedy.reduce((a, r) => a + r.seconds, 0),
    e2Margins: { maxLogitRowRelative: out.E2.maxLogitRowRelative, smallestTopTwoMargin: out.E2.smallestTopTwoMargin, disagreements: out.E2.disagreements },
    e3Margins: { smallestBoundaryDistance: out.E3.smallestBoundaryDistance, mismatches: out.E3.mismatches },
  },
  samples: Object.fromEntries(criteria.samples.runs.map((r) => [r.id, { prompt: r.prompt, decoding: r.decoding, text: app.runs[r.id].text }])),
};
writeFileSync(`${ROOT}results/m4.json.tmp`, JSON.stringify(result, (k, v) => (typeof v === 'number' && !Number.isFinite(v) ? String(v) : v), 2) + '\n');
renameSync(`${ROOT}results/m4.json.tmp`, `${ROOT}results/m4.json`);
for (const [k, v] of Object.entries(out)) console.log(k, v.outcome);
