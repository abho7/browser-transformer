// The app: live training with a loss plot, loading the committed checkpoint,
// and text generation. The buttons and the check mode (?check=1, run by
// tools/m4.js) call the same functions below. Nothing here reads the test slice.

import { encodeText, windows, encodeBatch } from '../src/data.js';
import { initParams, buildForward, causalMask } from '../src/model.js';
import { buildTrainStep, buildEvalGraph, lrAt, trainOffsets, maxTrainOffset, evalOffsets, initialState } from '../src/train-step.js';
import { GpuTrainer, gpuWindowNll } from '../src/gpu-train.js';
import { runOnGpu } from '../src/gpu-run.js';
import { plan } from '../src/plan.js';
import { drawLosses } from '../src/plot.js';
import { contextWindow, argmax, sampleIndex, loadCheckpoint, sha256Hex, FILLER, T_CONTEXT } from '../src/generate.js';
import { Rng } from '../vendor/tensor-compiler-webgpu/src/testing/rng.js';
import { lower } from '../vendor/tensor-compiler-webgpu/src/gpu/lower.js';

const N_TRAIN = 130143, VAL_START = 130143, VAL_END = 137373;
const SETTINGS = { peak: 5e-4, steps: 4000, batch: 16, warmup: 200, seed: 1 };
const $ = (id) => document.getElementById(id);
const app = { device: null, configs: null, V: 0, vocab: null, ids: null, text: null, idOf: null, models: {}, paused: false, resume: null };

async function init() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('This page needs WebGPU, which this browser does not provide.');
  app.device = await adapter.requestDevice();
  app.adapterInfo = { vendor: adapter.info?.vendor, architecture: adapter.info?.architecture, isFallbackAdapter: adapter.info?.isFallbackAdapter ?? null };
  app.configs = (await (await fetch('../results/m1-criteria.json')).json()).configs;
  app.text = await (await fetch('../vendor/tensor-compiler-webgpu/data/alice/alice.txt')).text();
  const enc = encodeText(app.text);
  Object.assign(app, { vocab: enc.vocab, ids: enc.ids, V: enc.vocab.length, idOf: new Map(enc.vocab.map((c, i) => [c, i])) });
  if (enc.nTrain !== N_TRAIN) throw new Error('unexpected split');
}

// ---- training --------------------------------------------------------------
/**
 * Train with M3's selected settings. canvas: where to draw (null for none).
 * sabotage: 'lr10x' or 'batch-2500' (checks only). Returns the per-step
 * losses, learning rates and times, the validation losses, the final
 * parameters and the series last drawn.
 */
export async function trainLive({ canvas = null, steps = SETTINGS.steps, sabotage, onStatus = () => {} } = {}) {
  const cfg = app.configs.full, T = cfg.T, V = app.V;
  const step = buildTrainStep(V, SETTINGS.batch, cfg);
  const tr = new GpuTrainer(app.device, step);
  tr.setState(initialState(V, cfg, initParams(V, SETTINGS.seed, cfg)));
  const ev = buildEvalGraph(V, 8, cfg);
  ev.plan = plan(ev.graph, ev.lowered, ev.pinned);
  ev.B = 8;
  const offs = trainOffsets(SETTINGS.steps, SETTINGS.batch, maxTrainOffset(N_TRAIN, T), SETTINGS.seed);
  const valSeqs = windows(app.ids, evalOffsets(VAL_START, VAL_END, T), T);
  const out = { losses: [], lr32: [], ms: [], validation: [], drawn: null };
  for (let t = 0; t < steps; t++) {
    while (app.paused) await new Promise((r) => { app.resume = r; });
    const batchStep = sabotage === 'batch-2500' && t === 2500 ? 2499 : t;
    const lr = lrAt(t, SETTINGS.peak, SETTINGS.steps, SETTINGS.warmup) * (sabotage === 'lr10x' ? 10 : 1);
    const r = await tr.stepOnce(encodeBatch(windows(app.ids, offs[batchStep], T), V, T), lr);
    out.losses.push(r.loss); out.lr32.push(r.lr32); out.ms.push(r.ms);
    if ((t + 1) % 250 === 0) {
      const p = await tr.read(step.names.map((n) => `in:${n}`));
      const params = Object.fromEntries(step.names.map((n) => [n, p[`in:${n}`]]));
      const nll = await gpuWindowNll(app.device, ev, params, valSeqs, (c) => encodeBatch(c, V, T));
      let s = 0, k = 0; for (const w of nll) for (const x of w) { s += x; k++; }
      out.validation.push([t + 1, s / k]);
    }
    if (canvas && ((t + 1) % 10 === 0 || t === steps - 1)) out.drawn = drawLosses(canvas, out.losses, out.validation);
    if ((t + 1) % 50 === 0) onStatus(`step ${t + 1} of ${steps}: training loss ${r.loss.toFixed(3)}${out.validation.length ? `, validation ${out.validation.at(-1)[1].toFixed(3)}` : ''}`);
  }
  const p = await tr.read(step.names.map((n) => `in:${n}`));
  out.params = Object.fromEntries(step.names.map((n) => [n, p[`in:${n}`]]));
  tr.destroy();
  return out;
}

// ---- checkpoint ----------------------------------------------------------------
export async function committedCheckpointBytes() {
  const sel = await (await fetch('../results/m3-selection.json')).json();
  const bytes = await (await fetch(`../${sel.selected.checkpoint.file}`)).arrayBuffer();
  return { bytes, sha256: sel.selected.checkpoint.sha256 };
}
export async function loadCommitted({ bytes, sha256, sabotage } = {}) {
  if (!bytes) ({ bytes, sha256 } = await committedCheckpointBytes());
  return loadCheckpoint(bytes, sha256, app.V, app.configs.full, { sabotage });
}

// ---- generation ------------------------------------------------------------------
const forwards = new Map();
function forwardFor(maskMode) {
  if (!forwards.has(maskMode)) {
    const cfg = app.configs.full;
    const opts = maskMode === 'all-visible' ? { mask: new Array(cfg.T * cfg.T).fill(0) }
      : maskMode === 'last-block-plus-one' ? { masks: Object.assign([], { [cfg.L - 1]: causalMask(cfg, 1) }) } : {};
    const f = buildForward(app.V, 1, cfg, opts);
    const lowered = lower(f.graph, { matmul: 'tiled' });
    const pinned = new Set([...f.graph.nodes.filter((n) => n.op === 'input' || n.op === 'const').map((n) => n.id), f.logits]);
    forwards.set(maskMode, { g: { graph: f.graph, outputs: { logits: f.logits } }, lowered, plan: plan(f.graph, lowered, pinned) });
  }
  return forwards.get(maskMode);
}

/** The logits row the next character is read from, for a token list. */
export async function nextRow(params, tokens, { fillerId = app.idOf.get(FILLER), sabotage, maskMode = 'causal' } = {}) {
  const V = app.V;
  const fw = forwardFor(maskMode);
  const lowered = fw.lowered;
  const { window, row } = contextWindow(tokens, fillerId, { sabotage });
  const x = new Float32Array(T_CONTEXT * V), y = new Float32Array(T_CONTEXT * V);
  window.forEach((tok, t) => { x[t * V + tok] = 1; });
  const r = await runOnGpu(app.device, { graph: fw.g.graph, lowered, outputs: fw.g.outputs, inputs: { ...params, x, y } }, { plan: fw.plan });
  if (r.status !== 'ok') throw new Error(`generation: ${r.status} ${r.error ?? ''}`);
  return r.values.logits.slice(row * V, (row + 1) * V);
}

/** Generate `count` characters after `prompt`. Returns { text, tokens, steps: [{ chosen, u?, row }], seconds }. */
export async function generate({ params, prompt, decoding = 'greedy', temperature = 0.8, seed = 1, count = 200, sabotage, onChar = () => {} }) {
  const tokens = [...prompt].map((c) => { const i = app.idOf.get(c); if (i === undefined) throw new Error(`character ${JSON.stringify(c)} is not in the vocabulary`); return i; });
  const rng = new Rng(seed);
  const steps = [];
  const t0 = performance.now();
  for (let k = 0; k < count; k++) {
    const row = await nextRow(params, tokens, { sabotage: sabotage === 'row-n' || sabotage === 'late-window' ? sabotage : undefined });
    let chosen, u;
    if (decoding === 'greedy') chosen = argmax(row);
    else { u = rng.next(); chosen = sampleIndex(row, temperature, u, { sabotage }); }
    tokens.push(chosen);
    steps.push({ chosen, ...(u === undefined ? {} : { u }), row: Array.from(row) });
    onChar(app.vocab[chosen]);
  }
  const generated = tokens.slice(-count);
  return { text: generated.map((i) => app.vocab[i]).join(''), tokens: generated, steps, seconds: (performance.now() - t0) / 1000 };
}

// ---- the page --------------------------------------------------------------------
function wireUi() {
  const status = (s) => { $('status').textContent = s; };
  drawLosses($('plot'), [], []);
  $('train').onclick = async () => {
    $('train').disabled = true; $('stop').disabled = false;
    try {
      const r = await trainLive({ canvas: $('plot'), onStatus: status });
      app.models.live = r.params;
      status(`Done: ${r.losses.length} steps, final training loss ${r.losses.at(-1).toFixed(3)}, last validation ${r.validation.at(-1)[1].toFixed(3)}.`);
    } catch (e) { status(`Error: ${e.message}`); }
    $('stop').disabled = true; $('resume').disabled = true; $('train').disabled = false;
  };
  $('stop').onclick = () => { app.paused = true; $('stop').disabled = true; $('resume').disabled = false; status('Paused between steps.'); };
  $('resume').onclick = () => { app.paused = false; $('resume').disabled = true; $('stop').disabled = false; app.resume?.(); };
  $('load').onclick = async () => {
    try { app.models.checkpoint = await loadCommitted(); $('genStatus').textContent = 'Committed checkpoint loaded; its SHA-256 matched.'; }
    catch (e) { $('genStatus').textContent = `Refused: ${e.message}`; }
  };
  $('generate').onclick = async () => {
    const which = $('modelSource').value;
    const params = app.models[which];
    if (!params) { $('genStatus').textContent = which === 'live' ? 'Train first.' : 'Load the checkpoint first.'; return; }
    const prompt = $('prompt').value;
    const out = $('output');
    out.innerHTML = '';
    const p = document.createElement('span'); p.className = 'prompt'; p.textContent = prompt; out.append(p);
    const gen = document.createTextNode(''); out.append(gen);
    $('generate').disabled = true;
    try {
      const r = await generate({ params, prompt, decoding: $('decoding').value, temperature: Number($('temperature').value), seed: Number($('seed').value),
        count: Math.min(300, Number($('count').value)), onChar: (c) => { gen.data += c; } });
      $('genStatus').textContent = `${r.tokens.length} characters in ${r.seconds.toFixed(1)} s.`;
    } catch (e) { $('genStatus').textContent = `Error: ${e.message}`; }
    $('generate').disabled = false;
  };
}

// ---- check mode (tools/m4.js) ------------------------------------------------------------
const post = (name, obj) => fetch(`/results/${name}`, { method: 'POST', body: JSON.stringify(obj, (k, v) => (typeof v === 'number' && !Number.isFinite(v) ? String(v) : v)) + '\n' });
const log = (m) => fetch('/log', { method: 'POST', body: String(m) });
const pause = (ms) => new Promise((r) => setTimeout(r, ms));
function resourceOrigins() {
  return [...performance.getEntriesByType('navigation'), ...performance.getEntriesByType('resource')].map((e) => ({ url: e.name, origin: new URL(e.name).origin }));
}

async function check() {
  const criteria = await (await fetch('../results/m4-criteria.json')).json();
  const out = { adapter: app.adapterInfo, started: new Date().toISOString() };

  // E6: checkpoint integrity.
  const { bytes, sha256 } = await committedCheckpointBytes();
  const altered = bytes.slice(0); new Uint8Array(altered)[0] ^= 1;
  const tryLoad = async (b, sab) => { try { await loadCommitted({ bytes: b, sha256, sabotage: sab }); return true; } catch { return false; } };
  out.E6 = { committedLoads: await tryLoad(bytes), alteredLoads: await tryLoad(altered), sabotageSkipShaAlteredLoads: await tryLoad(altered, 'skip-sha') };
  const params = await loadCommitted({ bytes, sha256 });
  app.models.checkpoint = params;
  await log(`E6 ${JSON.stringify(out.E6)}`);

  // The declared prompts, checked against their declared SHA-256.
  const chars = [...app.text];
  const prompts = { short: 'Alice ', exact128: chars.slice(20000, 20128).join(''), long300: chars.slice(131000, 131300).join('') };
  const enc = new TextEncoder();
  for (const [k, p] of Object.entries(prompts)) if (await sha256Hex(enc.encode(p)) !== criteria.samples.prompts[k].sha256) throw new Error(`prompt ${k} does not match its declared SHA-256`);

  // E2 and E3: the four declared runs, then the sabotaged ones.
  out.runs = {};
  for (const run of criteria.samples.runs) {
    const sample = run.decoding.startsWith('temperature');
    const r = await generate({ params, prompt: prompts[run.prompt], decoding: sample ? 'sample' : 'greedy', temperature: 0.8, seed: 1, count: run.characters });
    out.runs[run.id] = { prompt: run.prompt, decoding: sample ? 'sample' : 'greedy', temperature: sample ? 0.8 : null, seed: sample ? 1 : null, ...r };
    await log(`${run.id}: ${JSON.stringify(r.text.slice(0, 60))}... (${r.seconds.toFixed(1)} s)`);
  }
  out.sabotageRuns = {
    'greedy-short-row-n': { prompt: 'short', decoding: 'greedy', ...(await generate({ params, prompt: prompts.short, count: 200, sabotage: 'row-n' })) },
    'greedy-long300-late-window': { prompt: 'long300', decoding: 'greedy', ...(await generate({ params, prompt: prompts.long300, count: 200, sabotage: 'late-window' })) },
    'sample-short-no-softmax': { prompt: 'short', decoding: 'sample', temperature: 0.8, seed: 1, ...(await generate({ params, prompt: prompts.short, decoding: 'sample', count: 200, sabotage: 'no-softmax' })) },
    'sample-short-temp-mul': { prompt: 'short', decoding: 'sample', temperature: 0.8, seed: 1, ...(await generate({ params, prompt: prompts.short, decoding: 'sample', count: 200, sabotage: 'temp-mul' })) },
  };
  out.prompts = prompts;

  // E4: the filler has no effect on the row read, for contexts shorter than 128.
  const base = out.runs['greedy-short'];
  const ctxTokens = [...prompts.short].map((c) => app.idOf.get(c)).concat(base.tokens);
  const lengths = [6, 40, 100, 127];
  const fillers = [app.idOf.get(FILLER), 0, app.V - 1, app.idOf.get('e')];
  out.E4 = { lengths, fillers, real: [], sabotage: { 'all-visible': [], 'last-block-plus-one': [] } };
  for (const n of lengths) {
    for (const [key, maskMode] of [['real', 'causal'], ['all-visible', 'all-visible'], ['last-block-plus-one', 'last-block-plus-one']]) {
      const rows = [];
      for (const f of fillers) rows.push(Array.from(await nextRow(params, ctxTokens.slice(0, n), { fillerId: f, maskMode })));
      (key === 'real' ? out.E4.real : out.E4.sabotage[key]).push({ n, rows });
    }
  }
  await log('E4 done');

  // A screenshot after one generation, as a person would see it.
  $('prompt').value = prompts.short;
  $('output').innerHTML = '';
  const span = document.createElement('span'); span.className = 'prompt'; span.textContent = prompts.short;
  $('output').append(span, document.createTextNode(base.text));
  $('genStatus').textContent = `Committed checkpoint; greedy; ${base.tokens.length} characters in ${base.seconds.toFixed(1)} s.`;
  await log('SCREENSHOT after-generation');
  await pause(4000);

  // E1 and E5: live training with the plot, then the sabotaged runs.
  const status = (s) => { $('status').textContent = s; };
  const live = await trainLive({ canvas: $('plot'), onStatus: status });
  status(`Done: ${live.losses.length} steps, final training loss ${live.losses.at(-1).toFixed(3)}, last validation ${live.validation.at(-1)[1].toFixed(3)}.`);
  out.E1 = { losses: live.losses, lr32: live.lr32, ms: live.ms, validation: live.validation };
  out.E5 = { drawn: live.drawn, sabotage: { 'moving-average': drawLosses(null, live.losses, live.validation, { sabotage: 'moving-average' }), 'drop-10th': drawLosses(null, live.losses, live.validation, { sabotage: 'drop-10th' }) } };
  await log('SCREENSHOT after-training');
  await pause(4000);
  out.E1.sabotage = {
    lr10x: (await trainLive({ steps: 5, sabotage: 'lr10x' })).losses,
    'batch-2500': (await trainLive({ steps: 2501, sabotage: 'batch-2500' })).losses,
  };
  await log('E1 sabotage runs done');

  // E7: every request so far came from this origin; then the sabotage, a stylesheet from another
  // origin (a second local server on another port, started by tools/m4.js for this purpose).
  out.E7 = { pageOrigin: location.origin, real: resourceOrigins() };
  const link = document.createElement('link');
  link.rel = 'stylesheet'; link.href = `http://127.0.0.1:${new URLSearchParams(location.search).get('otherPort')}/web/app.css?sabotage`;
  await new Promise((r) => { link.onload = r; link.onerror = r; document.head.append(link); setTimeout(r, 3000); });
  out.E7.sabotage = resourceOrigins();
  link.remove();

  out.finished = new Date().toISOString();
  out.done = true;
  await post('m4-app.json', out);
  await log('check done');
}

(async () => {
  try { await init(); } catch (e) { $('status').textContent = e.message; if (new URLSearchParams(location.search).has('check')) { await log(`ERROR ${e.stack}`); await post('m4-app.json', { error: String(e.stack), done: true }); } return; }
  wireUi();
  if (new URLSearchParams(location.search).has('check')) {
    check().catch(async (e) => { await log(`ERROR ${e.stack || e}`); await post('m4-app.json', { error: String(e.stack || e), done: true }); });
  }
})();
