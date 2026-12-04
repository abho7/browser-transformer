// M3's GPU work in the browser, one mode per page load:
//   ?mode=d4     matched single steps at full size     -> results/m3-d4.json
//   ?mode=d5     free-running, full size, 100 steps     -> results/m3-d5.json
//   ?mode=d6     free-running, m3b size, 1000 steps     -> results/m3-d6.json
//   ?mode=train  the three training runs                -> results/m3-train.json, checkpoints/*.f32
// Raw measurements only; tools/m3.js applies results/m3-criteria.json's thresholds.
// Nothing here reads the test slice.

import { encodeText, windows, encodeBatch } from '../src/data.js';
import { initParams, paramSpec } from '../src/model.js';
import { buildTrainStep, buildEvalGraph, lrAt, trainOffsets, maxTrainOffset, evalOffsets, initialState, stateMap } from '../src/train-step.js';
import { GpuTrainer, gpuWindowNll } from '../src/gpu-train.js';
import { plan } from '../src/plan.js';
import { evaluateKeeping } from '../src/eval64.js';
import { referenceStep, referenceUpdateFromState, float32Spacing } from '../src/reference-adam.js';
import { sabotageExp } from '../src/node-local.js';

const N_TRAIN = 130143, VAL_START = 130143, VAL_END = 137373;
const mode = new URLSearchParams(location.search).get('mode');
const FILES = { d4: 'm3-d4.json', d4a1: 'm3-d4-amendment-1.json', d5: 'm3-d5.json', d6: 'm3-d6.json', train: 'm3-train.json', test: 'm3-test-gpu.json' };
const TEST_START = 137373, TEST_END = 144604;
// Amendment 1, A4: non-finite numbers are written as strings, never as null.
const finiteSafe = (k, v) => (typeof v === 'number' && !Number.isFinite(v) ? String(v) : v);
const post = (name, obj) => fetch(`/results/${name}`, { method: 'POST', body: JSON.stringify(obj, finiteSafe, 2) + '\n' });
const log = (msg) => fetch('/log', { method: 'POST', body: String(msg) });

let device, configs, V, ids;

async function setup() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('no WebGPU adapter');
  const info = adapter.info ?? {};
  if (info.isFallbackAdapter) throw new Error('software fallback adapter; not running');
  device = await adapter.requestDevice();
  device.lost.then((i) => log(`DEVICE LOST ${i.message}`));
  configs = (await (await fetch('/results/m1-criteria.json')).json()).configs;
  const text = await (await fetch('/vendor/tensor-compiler-webgpu/data/alice/alice.txt')).text();
  const enc = encodeText(text);
  V = enc.vocab.length;
  ids = enc.ids;
  if (enc.nTrain !== N_TRAIN) throw new Error('unexpected split');
  return { vendor: info.vendor, architecture: info.architecture, isFallbackAdapter: info.isFallbackAdapter ?? null, userAgent: navigator.userAgent };
}

const batchAt = (offs, T) => encodeBatch(windows(ids, offs, T), V, T);
const f64 = (a) => Float64Array.from(a);
function rel(a, b) {
  let d = 0, n = 0;
  for (let i = 0; i < b.length; i++) { const e = a[i] - b[i]; d += e * e; n += b[i] * b[i]; }
  return n === 0 ? (d === 0 ? 0 : Infinity) : Math.sqrt(d / n);
}
const upd = (after, before) => { const u = new Float64Array(after.length); for (let i = 0; i < u.length; i++) u[i] = after[i] - before[i]; return u; };

/**
 * Compare one step's results. `x` and `ref` are { params, m, v, loss?, scale? }
 * (name -> array); `before` is the state before the step. Returns the worst
 * per-tensor relative differences and where they occur.
 */
function compare(names, before, x, ref) {
  const worst = { update: [0, ''], m: [0, ''], v: [0, ''] };
  const put = (k, val, n) => { if (!(val <= worst[k][0])) worst[k] = [val, n]; };
  for (const n of names) {
    put('update', rel(upd(x.params[n], before[n]), upd(ref.params[n], before[n])), n);
    put('m', rel(x.m[n], ref.m[n]), n);
    put('v', rel(x.v[n], ref.v[n]), n);
  }
  const out = { update: worst.update[0], updateAt: worst.update[1], adamState: Math.max(worst.m[0], worst.v[0]), adamStateAt: worst.m[0] >= worst.v[0] ? `m.${worst.m[1]}` : `v.${worst.v[1]}` };
  if (x.loss !== undefined && ref.loss !== undefined) out.loss = Math.abs(x.loss - ref.loss) / Math.abs(ref.loss);
  if (x.scale !== undefined && ref.scale !== undefined) out.scale = Math.abs(x.scale - ref.scale) / Math.abs(ref.scale);
  return out;
}

/**
 * Amendment 1, A1 and A2: every element of every parameter tensor against the
 * plain-JS update recomputed from the GPU's own moments and beta powers, and
 * the beta powers against 0.9^(k+1), 0.99^(k+1).
 */
function amendedCheck(names, before, x, k, lr32) {
  const ref = referenceUpdateFromState(names, Object.fromEntries(names.map((n) => [n, before[n]])), x.m, x.v, x.b1pow, x.b2pow, lr32);
  let elements = 0, over = 0, nonFinite = 0, worst = 0, worstAt = null;
  const perTensor = {};
  for (const n of names) {
    let tw = 0;
    const P = x.params[n];
    for (let i = 0; i < P.length; i++) {
      elements++;
      const pg = P[i], pr = ref.params[n][i], d = ref.delta[n][i];
      if (!Number.isFinite(pg) || !Number.isFinite(pr) || !Number.isFinite(d)) { nonFinite++; tw = Infinity; continue; }
      const allow = 0.5 * float32Spacing(Math.max(Math.abs(pg), Math.abs(pr))) + Math.abs(d) * 12 * 2 ** -23;
      const ratio = Math.abs(pg - pr) / allow;
      if (ratio > 1) over++;
      if (ratio > tw) tw = ratio;
      if (ratio > worst) { worst = ratio; worstAt = { tensor: n, index: i, gpu: pg, ref: pr, delta: d, allowed: allow }; }
    }
    perTensor[n] = tw;
  }
  const pow = (got, beta) => { const exact = beta ** (k + 1); return { got, exact, ratio: Math.abs(got - exact) / exact / ((k + 1) * 2 ** -22) }; };
  return { elements, over, nonFinite, worstRatio: nonFinite ? Infinity : worst, worstAt, perTensor, b1pow: pow(x.b1pow, 0.9), b2pow: pow(x.b2pow, 0.99) };
}

const outNames = (names) => ['loss', 'scale', 'gnorm', 'newb1pow', 'newb2pow', ...names.flatMap((n) => [`grad:${n}`, `new:${n}`, `newm:${n}`, `newv:${n}`])];
function fromOutputs(names, get) {
  return {
    loss: get('loss')[0], scale: get('scale')[0], gnorm: get('gnorm')[0], b1pow: get('newb1pow')[0], b2pow: get('newb2pow')[0],
    params: Object.fromEntries(names.map((n) => [n, get(`new:${n}`)])),
    m: Object.fromEntries(names.map((n) => [n, get(`newm:${n}`)])),
    v: Object.fromEntries(names.map((n) => [n, get(`newv:${n}`)])),
    grads: Object.fromEntries(names.map((n) => [n, get(`grad:${n}`)])),
  };
}
const fromJs = (js) => ({ params: js.params, m: js.m, v: js.v, scale: js.scale });
const refState = (names, s) => ({
  params: Object.fromEntries(names.map((n) => [n, s[n]])), m: Object.fromEntries(names.map((n) => [n, s[`m.${n}`]])),
  v: Object.fromEntries(names.map((n) => [n, s[`v.${n}`]])), b1pow: s.b1pow[0], b2pow: s.b2pow[0],
});

async function gpuStepFrom(tr, state, batch, lr, names) {
  tr.setState(state);
  const r = await tr.stepOnce(batch, lr);
  const o = await tr.read(outNames(names));
  return { r, out: fromOutputs(names, (k) => o[k]) };
}
function f64StepFrom(step, state, batch, lr32) {
  const v = evaluateKeeping(step.graph, { ...state, ...batch, lr: [lr32], [step.cotangent]: [1] }, Object.values(step.outputs));
  return fromOutputs(step.names, (k) => v[step.outputs[k]]);
}

async function d4({ amended = false } = {}) {
  const cfg = configs.full, B = 16, T = cfg.T;
  const step = buildTrainStep(V, B, cfg);
  const names = step.names;
  const tr = new GpuTrainer(device, step);
  tr.setState(initialState(V, cfg, initParams(V, 1, cfg)));
  const gpuOnly = {
    'lr-double': new GpuTrainer(device, buildTrainStep(V, B, cfg, { sabotage: 'lr-double' })),
    'ln-bias-lr': new GpuTrainer(device, buildTrainStep(V, B, cfg, { sabotage: 'ln-bias-lr' })),
    'exp-kernel': new GpuTrainer(device, step, { codeFor: (l) => (l.kind === 'exp' ? sabotageExp(l.code) : l.code) }),
  };
  const sharedSteps = {
    'bias-off-by-one': buildTrainStep(V, B, cfg, { sabotage: 'bias-off-by-one' }),
    'clip-skip-headb': buildTrainStep(V, B, cfg, { sabotage: 'clip-skip-headb' }),
  };
  const shared = Object.fromEntries(Object.entries(sharedSteps).map(([k, s]) => [k, new GpuTrainer(device, s)]));
  const offs = trainOffsets(20, B, maxTrainOffset(N_TRAIN, T), 1);
  const res = { steps: [], sabotage: { gpuOnly: {}, shared: {} } };
  for (const k of [...Object.keys(gpuOnly)]) res.sabotage.gpuOnly[k] = [];
  for (const k of [...Object.keys(shared)]) res.sabotage.shared[k] = [];

  for (let k = 0; k < 20; k++) {
    const before = await tr.readState();
    const lr = lrAt(k, 1e-3, 4000, 200);
    const batch = batchAt(offs[k], T);
    const { r, out: gpu } = await gpuStepFrom(tr, before, batch, lr, names);
    const f = f64StepFrom(step, before, batch, r.lr32);
    const js = referenceStep(names, refState(names, before), gpu.grads, r.lr32);
    const entry = {
      k, lr32: r.lr32, gpuLoss: gpu.loss, f64Loss: f.loss, gnorm: gpu.gnorm, scale: gpu.scale, jsScale: js.scale,
      vsInterpreter: compare(names, before, gpu, f),
      vsIndependent: compare(names, before, gpu, fromJs(js)),
    };
    if (amended) entry.amended = amendedCheck(names, before, gpu, k, r.lr32);
    res.steps.push(entry);
    for (const [name, s] of Object.entries(gpuOnly)) {
      const { r: rs, out } = await gpuStepFrom(s, before, batch, lr, names);
      const e = { k, vsInterpreter: compare(names, before, out, f) };
      if (amended) {
        const jss = referenceStep(names, refState(names, before), out.grads, rs.lr32);
        e.vsIndependent = compare(names, before, out, fromJs(jss));
        e.amended = amendedCheck(names, before, out, k, rs.lr32);
      }
      res.sabotage.gpuOnly[name].push(e);
    }
    for (const [name, s] of Object.entries(shared)) {
      const { r: rs, out } = await gpuStepFrom(s, before, batch, lr, names);
      const fs = f64StepFrom(sharedSteps[name], before, batch, rs.lr32);
      const jss = referenceStep(names, refState(names, before), out.grads, rs.lr32);
      const e = { k, vsInterpreter: compare(names, before, out, fs), vsIndependent: compare(names, before, out, fromJs(jss)) };
      if (amended) e.amended = amendedCheck(names, before, out, k, rs.lr32);
      res.sabotage.shared[name].push(e);
    }
    // The main trainer's step already copied its outputs into its inputs, so its next `before` is its own step-k result.
    await log(`D4 step ${k}: loss ${gpu.loss} vsInterp ${JSON.stringify(entry.vsInterpreter)} vsJs ${JSON.stringify(entry.vsIndependent)}`);
  }
  return res;
}

async function freeRun({ cfg, B, steps, total, warmup, gpuOnlySabotages, evalVal }) {
  const T = cfg.T;
  const step = buildTrainStep(V, B, cfg);
  const names = step.names;
  const init = initParams(V, 1, cfg);
  const tr = new GpuTrainer(device, step);
  tr.setState(initialState(V, cfg, init));
  const sabs = Object.fromEntries(gpuOnlySabotages.map((s) => {
    const t = new GpuTrainer(device, buildTrainStep(V, B, cfg, { sabotage: s }));
    t.setState(initialState(V, cfg, init));
    return [s, t];
  }));
  let state64 = initialState(V, cfg, init);
  const keep = stateMap(names).map(([, o]) => step.outputs[o]).concat([step.outputs.loss]);
  const offs = trainOffsets(steps, B, maxTrainOffset(N_TRAIN, T), 1);
  const res = { gpuLoss: [], f64Loss: [], sabotage: Object.fromEntries(gpuOnlySabotages.map((s) => [s, []])) };
  for (let t = 0; t < steps; t++) {
    const lr = lrAt(t, 1e-3, total, warmup);
    const batch = batchAt(offs[t], T);
    res.gpuLoss.push((await tr.stepOnce(batch, lr)).loss);
    for (const [s, st] of Object.entries(sabs)) res.sabotage[s].push((await st.stepOnce(batch, lr)).loss);
    const v = evaluateKeeping(step.graph, { ...state64, ...batch, lr: [lr], [step.cotangent]: [1] }, keep);
    res.f64Loss.push(v[step.outputs.loss][0]);
    state64 = Object.fromEntries(stateMap(names).map(([i, o]) => [i, v[step.outputs[o]]]));
    if (t % 10 === 0 || t === steps - 1) await log(`step ${t}: gpu ${res.gpuLoss[t]} f64 ${res.f64Loss[t]}`);
  }
  if (evalVal) {
    const ev = buildEvalGraph(V, B, cfg);
    ev.plan = plan(ev.graph, ev.lowered, ev.pinned);
    ev.B = B;
    const seqs = windows(ids, evalOffsets(VAL_START, VAL_END, T), T);
    const enc = (chunk) => encodeBatch(chunk, V, T);
    const mean = (ws) => { let s = 0, n = 0; for (const w of ws) for (const x of w) { s += x; n++; } return { loss: s / n, targets: n }; };
    const valOf = async (trainer) => {
      const p = await trainer.read(names.map((n) => `in:${n}`));
      return mean(await gpuWindowNll(device, ev, Object.fromEntries(names.map((n) => [n, p[`in:${n}`]])), seqs, enc));
    };
    res.gpuVal = await valOf(tr);
    const w64 = [];
    for (let i = 0; i < seqs.length; i += B) {
      const v = evaluateKeeping(ev.graph, { ...Object.fromEntries(names.map((n) => [n, state64[n]])), ...enc(seqs.slice(i, i + B)) }, [ev.outputs.nll]);
      const nll = v[ev.outputs.nll];
      for (let b = 0; b < B; b++) w64.push(nll.subarray(b * T, (b + 1) * T));
    }
    res.f64Val = mean(w64);
    res.sabotageVal = {};
    for (const [s, st] of Object.entries(sabs)) res.sabotageVal[s] = await valOf(st);
  }
  return res;
}

async function train() {
  const cfg = configs.full, B = 16, T = cfg.T, STEPS = 4000;
  const step = buildTrainStep(V, B, cfg);
  const names = step.names;
  const tr = new GpuTrainer(device, step);
  const ev = buildEvalGraph(V, 8, cfg);
  ev.plan = plan(ev.graph, ev.lowered, ev.pinned);
  ev.B = 8;
  const maxOff = maxTrainOffset(N_TRAIN, T);
  const offs = trainOffsets(STEPS, B, maxOff, 1);
  const valSeqs = windows(ids, evalOffsets(VAL_START, VAL_END, T), T);
  const trainSeqs = windows(ids, Array.from({ length: 56 }, (_, i) => Math.floor((i * maxOff) / 55)), T);
  const enc = (chunk) => encodeBatch(chunk, V, T);
  const mean = (ws) => { let s = 0, n = 0; for (const w of ws) for (const x of w) { s += x; n++; } return { loss: s / n, targets: n, windows: ws.length }; };
  let maxDrawn = -1, minDrawn = Infinity;
  for (const o of offs.flat()) { maxDrawn = Math.max(maxDrawn, o); minDrawn = Math.min(minDrawn, o); }
  const result = { steps: STEPS, batch: B, maxOffsetBound: maxOff, drawnOffsets: { min: minDrawn, max: maxDrawn, count: offs.flat().length }, runs: [] };

  for (const peak of [5e-4, 1e-3, 2e-3]) {
    tr.setState(initialState(V, cfg, initParams(V, 1, cfg)));
    const run = { peak, loss: [], lr32: [], ms: [], validation: [] };
    let best = null;
    for (let t = 0; t < STEPS; t++) {
      const r = await tr.stepOnce(batchAt(offs[t], T), lrAt(t, peak, STEPS, 200));
      run.loss.push(r.loss); run.lr32.push(r.lr32); run.ms.push(r.ms);
      if ((t + 1) % 250 === 0) {
        const p = await tr.read(names.map((n) => `in:${n}`));
        const params = Object.fromEntries(names.map((n) => [n, p[`in:${n}`]]));
        const val = mean(await gpuWindowNll(device, ev, params, valSeqs, enc));
        run.validation.push({ step: t + 1, ...val });
        if (!best || val.loss < best.loss) best = { step: t + 1, loss: val.loss, params };
        await log(`peak ${peak} step ${t + 1}: train ${r.loss.toFixed(4)} val ${val.loss.toFixed(4)} ms ${r.ms.toFixed(1)}`);
        await post('m3-train.json', { ...result, runs: [...result.runs, run], done: false });
      }
    }
    // The run's best checkpoint by validation loss: its training-window loss (for the gap) and its parameters.
    run.best = { step: best.step, validationLoss: best.loss, train: mean(await gpuWindowNll(device, ev, best.params, trainSeqs, enc)) };
    const total = names.reduce((s, n) => s + best.params[n].length, 0);
    const flat = new Float32Array(total);
    let o = 0;
    for (const n of names) { flat.set(best.params[n], o); o += best.params[n].length; }
    const file = `m3-peak-${peak}.f32`;
    await fetch(`/checkpoints/${file}`, { method: 'POST', body: flat.buffer });
    const digest = await crypto.subtle.digest('SHA-256', flat.buffer);
    run.best.checkpoint = { file: `checkpoints/${file}`, float32Count: total, order: 'paramSpec order, each tensor row-major', sha256: [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('') };
    result.runs.push(run);
    await post('m3-train.json', { ...result, done: false });
  }
  return result;
}

/**
 * The one test evaluation (run by tools/m3-test.js): the committed selected
 * checkpoint's per-target loss on validation and test, on the GPU, plus D7's
 * sabotaged evaluation (targets shifted by one position) on validation.
 */
async function testEval() {
  const cfg = configs.full, T = cfg.T;
  const sel = await (await fetch('/results/m3-selection.json')).json();
  const buf = await (await fetch(`/${sel.selected.checkpoint.file}`)).arrayBuffer();
  const hex = [...new Uint8Array(await crypto.subtle.digest('SHA-256', buf))].map((b) => b.toString(16).padStart(2, '0')).join('');
  if (hex !== sel.selected.checkpoint.sha256) throw new Error('checkpoint SHA-256 does not match the selection');
  const flat = new Float32Array(buf);
  const params = {};
  let o = 0;
  for (const [n, shape] of paramSpec(V, cfg)) { const k = shape.reduce((a, b) => a * b, 1); params[n] = flat.subarray(o, o + k); o += k; }
  if (o !== flat.length) throw new Error('checkpoint size does not match the model');
  const ev = buildEvalGraph(V, 8, cfg);
  ev.plan = plan(ev.graph, ev.lowered, ev.pinned);
  ev.B = 8;
  const enc = (chunk) => encodeBatch(chunk, V, T);
  // Sabotage: each target is the input character itself, i.e. the targets moved back one position.
  const encShifted = (chunk) => {
    const x = new Float64Array(chunk.length * T * V), y = new Float64Array(chunk.length * T * V);
    chunk.forEach((s, b) => { for (let t = 0; t < T; t++) { x[(b * T + t) * V + s[t]] = 1; y[(b * T + t) * V + s[t]] = 1; } });
    return { x, y };
  };
  const summary = (ws) => {
    let s = 0, n = 0, s2 = 0, n2 = 0;
    for (const w of ws) for (let i = 0; i < w.length; i++) { s += w[i]; n++; if (i > 0) { s2 += w[i]; n2++; } }
    return { loss: s / n, targets: n, windows: ws.length, windowMeans: ws.map((w) => w.reduce((a, x) => a + x, 0) / w.length), skipFirst: { loss: s2 / n2, targets: n2 } };
  };
  const valOffsets = evalOffsets(VAL_START, VAL_END, T), testOffsets = evalOffsets(TEST_START, TEST_END, T);
  const val = summary(await gpuWindowNll(device, ev, params, windows(ids, valOffsets, T), enc));
  await log(`validation ${val.loss} (${val.targets} targets)`);
  const test = summary(await gpuWindowNll(device, ev, params, windows(ids, testOffsets, T), enc));
  await log(`test ${test.loss} (${test.targets} targets)`);
  const shifted = summary(await gpuWindowNll(device, ev, params, windows(ids, valOffsets, T), encShifted));
  return {
    checkpoint: { file: sel.selected.checkpoint.file, sha256: hex }, selected: sel.selected,
    validation: { offsets: valOffsets, ...val }, test: { offsets: testOffsets, ...test },
    sabotage: { shiftedTargetsValidation: { loss: shifted.loss, targets: shifted.targets }, skipFirstTargetValidation: val.skipFirst },
  };
}

(async () => {
  const adapter = await setup();
  const t0 = performance.now();
  let out;
  if (mode === 'd4') out = await d4();
  else if (mode === 'd4a1') out = { amendment: 'results/m3-amendment-2026-12-02-1.json', ...(await d4({ amended: true })) };
  else if (mode === 'd5') out = await freeRun({ cfg: configs.full, B: 16, steps: 100, total: 4000, warmup: 200, gpuOnlySabotages: ['lr-double', 'mask-last-block', 'ln-bias-lr'] });
  else if (mode === 'd6') out = await freeRun({ cfg: configs.m3b, B: 16, steps: 1000, total: 1000, warmup: 50, gpuOnlySabotages: ['no-bias-correction', 'mask-last-block', 'eps-1e-6'], evalVal: true });
  else if (mode === 'train') out = await train();
  else if (mode === 'test') out = await testEval();
  else throw new Error(`unknown mode ${mode}`);
  await post(FILES[mode], { ...out, adapter, seconds: (performance.now() - t0) / 1000, done: true });
  await log(`${mode} done`);
})().catch(async (e) => {
  await log(`ERROR ${e.stack || e}`);
  await post(FILES[mode] ?? 'm3-error.json', { error: String(e.stack || e), done: true });
});
