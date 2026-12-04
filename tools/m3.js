// M3: CPU checks, verdicts and the selection. Nothing here reads the test slice.
//
//   node tools/m3.js cpu       D1 (bounds, sampler, window ranges), D2 on train/validation,
//                              D3(b) and D4's independent clipping-scale check -> results/m3-cpu.json
//   node tools/m3.js checks    applies the locked thresholds to m3-cpu, m3-d4, m3-d5, m3-d6 -> results/m3-checks.json
//   node tools/m3.js select    D3(a) and D1's drawn offsets on m3-train.json, then the selection -> results/m3-selection.json
//
// Refuses to run unless results/m3-criteria.json has the SHA-256 it was locked with.

import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { grad } from '../vendor/tensor-compiler-webgpu/src/autodiff.js';
import { Graph } from '../vendor/tensor-compiler-webgpu/src/ir/graph.js';
import { encodeText, windows, encodeBatch } from '../src/data.js';
import { buildForward, initParams, paramSpec } from '../src/model.js';
import { clipGradients, lrAt, trainOffsets, maxTrainOffset, evalOffsets } from '../src/train-step.js';
import { evaluateKeeping } from '../src/eval64.js';
import { referenceStep } from '../src/reference-adam.js';

export const LOCKED_SHA256 = 'c4299c5b561dcbe580c72c794a95120721e9cdad7aa5e2781eafd8422bbe574a';
const ROOT = new URL('..', import.meta.url).pathname;
const read = (p) => readFileSync(`${ROOT}${p}`);
const json = (p) => JSON.parse(read(p));
const sha256 = (b) => createHash('sha256').update(b).digest('hex');
if (sha256(read('results/m3-criteria.json')) !== LOCKED_SHA256) throw new Error('results/m3-criteria.json differs from the locked version');
export const AMENDMENT_1 = { file: 'results/m3-amendment-2026-12-02-1.json', sha256: 'aaa3d4a08b6aab2ba6b5645709c3b3b06b2b7ea9511e61278dbb55cf0148dc3c' };
if (sha256(read(AMENDMENT_1.file)) !== AMENDMENT_1.sha256) throw new Error(`${AMENDMENT_1.file} differs from the locked version`);
/** A recorded number: non-finite values are stored as strings (amendment 1, A4). */
const num = (x) => (typeof x === 'string' ? Number(x) : x === null ? NaN : x);
const within = (x, lim) => Number.isFinite(num(x)) && num(x) <= lim;
const criteria = json('results/m3-criteria.json');
const crit = Object.fromEntries(criteria.criteria.map((c) => [c.id.split('-')[0], c]));
const write = (name, obj) => writeFileSync(`${ROOT}results/${name}`, JSON.stringify(obj, null, 2) + '\n');

// The split, restated from the criteria file's text (not imported from src/).
const TRAIN_END = 130143, VAL_START = 130143, VAL_END = 137373, TEST_START = 137373, TEST_END = 144604;

function setup() {
  const text = read('vendor/tensor-compiler-webgpu/data/alice/alice.txt').toString('utf8');
  if (sha256(Buffer.from(text, 'utf8')) !== criteria.data.text_sha256) throw new Error('text checksum');
  const chars = [...text];
  if (sha256(Buffer.from(chars.slice(VAL_START, VAL_END).join(''), 'utf8')) !== criteria.data.validation_sha256) throw new Error('validation checksum');
  const { vocab, ids, nTrain } = encodeText(text);
  if (nTrain !== TRAIN_END) throw new Error('train split');
  return { configs: json('results/m1-criteria.json').configs, V: vocab.length, ids };
}

// ---- D1 ------------------------------------------------------------------
function d1(sampler = (T) => maxTrainOffset(TRAIN_END, T)) {
  const v = [];
  for (const [T, steps] of [[128, 4000], [64, 1000]]) {
    const bound = sampler(T);
    if (bound + T + 1 > TRAIN_END) v.push(`T=${T}: sampler bound ${bound} + ${T + 1} > ${TRAIN_END}`);
    for (const o of trainOffsets(steps, 16, bound, 1).flat()) if (o < 0 || o + T + 1 > TRAIN_END) { v.push(`T=${T}: drawn offset ${o}`); break; }
    for (const o of evalOffsets(VAL_START, VAL_END, T)) if (o < VAL_START || o + T + 1 > VAL_END) v.push(`validation window ${o}`);
  }
  for (const o of evalOffsets(TEST_START, TEST_END, 128)) if (o < TEST_START || o + 129 > TEST_END) v.push(`test window ${o}`);
  return v;
}

// ---- D2 (train and validation only here; the test slice is scored by tools/m3-test.js) ----
function baselines(ids, V, { sabotage } = {}) {
  const train = ids.slice(0, TRAIN_END);
  const uni = new Float64Array(V);
  for (const c of train) uni[c]++;
  const big = Array.from({ length: V }, () => new Float64Array(V));
  const prev = new Float64Array(V);
  for (let i = 0; i + 1 < train.length; i++) { big[train[i]][train[i + 1]]++; prev[train[i]]++; }
  const uniP = Float64Array.from(uni, (c) => (c + 1) / (train.length + V));
  const bigP = (k) => big.map((row, a) => Float64Array.from(row, (c) => (c + k) / (prev[a] + (sabotage === 'denominator' ? V - 1 : V) * k)));
  return { uniP, bigP, raw: { uni, big, prev, n: train.length } };
}
/** Mean NLL over the slice's evaluation windows, from a probability table: per target, P(next | previous). */
function scoreTable(ids, start, end, prob) {
  let s = 0, n = 0;
  for (const o of evalOffsets(start, end, 128)) for (let t = o + 1; t <= o + 128; t++) { s -= Math.log(prob(ids[t - 1], ids[t])); n++; }
  return { loss: s / n, targets: n };
}
/** The independent recount: per target, the formula straight from the raw counts. */
function scoreDirect(ids, start, end, raw, V, kind, k) {
  let s = 0, n = 0;
  for (const o of evalOffsets(start, end, 128)) {
    for (let t = o + 1; t <= o + 128; t++) {
      const p = kind === 'unigram' ? (raw.uni[ids[t]] + 1) / (raw.n + V) : (raw.big[ids[t - 1]][ids[t]] + k) / (raw.prev[ids[t - 1]] + V * k);
      s -= Math.log(p); n++;
    }
  }
  return s / n;
}
function d2(ids, V) {
  const K = [0.01, 0.1, 0.5, 1];
  const run = (sabotage) => {
    const b = baselines(ids, V, { sabotage });
    let rowErr = Math.abs(b.uniP.reduce((a, x) => a + x, 0) - 1);
    const perK = K.map((k) => {
      const P = b.bigP(k);
      for (const row of P) rowErr = Math.max(rowErr, Math.abs(row.reduce((a, x) => a + x, 0) - 1));
      const align = sabotage === 'align' ? (a, c) => P[c][c] : (a, c) => P[a][c];
      const val = scoreTable(ids, VAL_START, VAL_END, align);
      const direct = scoreDirect(ids, VAL_START, VAL_END, b.raw, V, 'bigram', k);
      return { k, validation: val.loss, targets: val.targets, independent: direct, disagreement: Math.abs(val.loss - direct) / direct };
    });
    const uniVal = scoreTable(ids, VAL_START, VAL_END, (a, c) => b.uniP[c]);
    const uniDirect = scoreDirect(ids, VAL_START, VAL_END, b.raw, V, 'unigram');
    const chosen = perK.reduce((best, r) => (r.validation < best.validation ? r : best));
    const disagreement = Math.max(Math.abs(uniVal.loss - uniDirect) / uniDirect, ...perK.map((r) => r.disagreement));
    return { rowSumError: rowErr, disagreement, unigram: { validation: uniVal.loss, targets: uniVal.targets }, bigram: { chosenK: chosen.k, validation: chosen.validation, perK } };
  };
  return { real: run(), sabotage: { align: run('align'), denominator: run('denominator') } };
}

// ---- D3(b) and D4's independent clipping-scale check -----------------------
function d3b(configs, V, ids) {
  const cfg = configs.full;
  const names = paramSpec(V, cfg).map(([n]) => n);
  const shapes = Object.fromEntries(paramSpec(V, cfg));
  const f = buildForward(V, 16, cfg);
  const G = grad(f.graph, [f.loss], names.map((n) => f.ids[n]));
  const batch = encodeBatch(windows(ids, trainOffsets(1, 16, maxTrainOffset(TRAIN_END, 128), 1)[0], 128), V, 128);
  const gv = evaluateKeeping(G.graph, { ...initParams(V, 1, cfg), ...batch, [G.cotangents[0]]: [1] }, G.grads);
  const g0 = Object.fromEntries(names.map((n, i) => [n, gv[G.grads[i]]]));
  const normOf = (gs) => Math.sqrt(names.reduce((s, n) => s + gs[n].reduce((a, x) => a + x * x, 0), 0));
  const n0 = normOf(g0);
  const scaled = (c) => Object.fromEntries(names.map((n) => [n, Float64Array.from(g0[n], (x) => x * c)]));
  const points = { computed: g0, up10: scaled(10), below: scaled(0.5 / n0) };

  const clipGraph = (sabotage) => {
    const g = new Graph();
    const ins = Object.fromEntries(names.map((n) => [n, g.input(`g:${n}`, shapes[n])]));
    const r = clipGradients(g, names, ins, { sabotage });
    return { g, r };
  };
  const evalPoint = (sabotage, gs) => {
    const { g, r } = clipGraph(sabotage);
    const keep = [...names.map((n) => r.clipped[n]), r.scale];
    const v = evaluateKeeping(g, Object.fromEntries(names.map((n) => [`g:${n}`, gs[n]])), keep);
    const clipped = Object.fromEntries(names.map((n) => [n, v[r.clipped[n]]]));
    const active = normOf(gs) > 1;
    let unchanged = 0;
    if (!active) for (const n of names) for (let i = 0; i < gs[n].length; i++) if (clipped[n][i] !== gs[n][i]) unchanged++;
    const zeros = (gsx) => Object.fromEntries(names.map((n) => [n, new Float64Array(gsx[n].length)]));
    const js = referenceStep(names, { params: zeros(gs), m: zeros(gs), v: zeros(gs), b1pow: 1, b2pow: 1 }, gs, 0);
    const graphScale = v[r.scale][0];
    return {
      norm: normOf(gs), active,
      clippedNormError: active ? Math.abs(normOf(clipped) - 1) : null,
      unclippedDifferingElements: active ? null : unchanged,
      graphScale, jsScale: js.scale, scaleRelative: Math.abs(graphScale - js.scale) / js.scale,
    };
  };
  const at = (sabotage) => Object.fromEntries(Object.entries(points).map(([k, gs]) => [k, evalPoint(sabotage, gs)]));
  return { real: at(undefined), sabotage: { 'no-clip': at('no-clip'), 'clip-per-tensor': at('clip-per-tensor'), 'clip-skip-headb': at('clip-skip-headb') } };
}

function cpu() {
  const { configs, V, ids } = setup();
  const r = {
    criteriaSha256: LOCKED_SHA256, node: process.version,
    d1: { violations: d1(), sabotage: { 'whole-text': d1((T) => 144604 - (T + 1)), 'off-by-one': d1((T) => TRAIN_END - T) } },
    d2: d2(ids, V),
    d3b: d3b(configs, V, ids),
    d3aSchedule: (() => {
      // The schedule as src/ computes it, against this file's own formula from the criteria text.
      const own = (t, peak) => (t < 200 ? (peak * (t + 1)) / 200 : peak * (0.1 + 0.45 * (1 + Math.cos((Math.PI * (t - 200)) / 3800))));
      const diff = (sabotage) => { let n = 0; for (const peak of [5e-4, 1e-3, 2e-3]) for (let t = 0; t < 4000; t++) if (Math.fround(lrAt(t, peak, 4000, 200, { sabotage })) !== Math.fround(own(t, peak))) n++; return n; };
      return { differingSteps: diff(undefined), sabotageWarmupOffByOne: diff('warmup-off-by-one') };
    })(),
  };
  write('m3-cpu.json', r);
  console.log(JSON.stringify({ d1: r.d1.violations.length, d1sab: Object.fromEntries(Object.entries(r.d1.sabotage).map(([k, v]) => [k, v.length])),
    d2: { rowSumError: r.d2.real.rowSumError, disagreement: r.d2.real.disagreement }, d3b: r.d3b.real }, null, 1));
}

// ---- verdicts ----------------------------------------------------------------
function checks() {
  const c = json('results/m3-cpu.json');
  if (c.criteriaSha256 !== LOCKED_SHA256) throw new Error('m3-cpu.json was written against another criteria file');
  const out = {};
  const T = (id) => crit[id].threshold;
  {
    const caught = c.d1.sabotage['whole-text'].length >= 1 && c.d1.sabotage['off-by-one'].length >= 1;
    out.D1 = { outcome: c.d1.violations.length === 0 && caught ? 'pass (train and validation parts; the test-selection link is checked by tools/m3-test.js)' : 'fail',
      violations: c.d1.violations, sabotageViolations: { 'whole-text': c.d1.sabotage['whole-text'].length, 'off-by-one': c.d1.sabotage['off-by-one'].length } };
  }
  {
    const t = T('D2'), r = c.d2.real, s = c.d2.sabotage;
    const pass = r.rowSumError <= t.row_sum_error && r.disagreement <= t.loss_relative_disagreement;
    const caught = { align: s.align.disagreement > t.loss_relative_disagreement, denominator: s.denominator.rowSumError > t.row_sum_error };
    out.D2 = { outcome: pass && caught.align && caught.denominator ? 'pass (train and validation; test scored later)' : 'fail', rowSumError: r.rowSumError, disagreement: r.disagreement, sabotageCaught: caught,
      validation: { unigram: r.unigram.validation, bigram: r.bigram.validation, chosenK: r.bigram.chosenK } };
  }
  {
    const t = T('D3'), b = c.d3b;
    const pts = Object.values(b.real);
    const passB = pts.every((p) => (p.active ? p.clippedNormError / 1 <= t.clip_norm_relative_error : p.unclippedDifferingElements <= t.unclipped_differing_elements));
    const failsB = (sab) => Object.values(b.sabotage[sab]).some((p) => (p.active ? !(p.clippedNormError <= t.clip_norm_relative_error) : p.unclippedDifferingElements > 0));
    const caught = { 'no-clip': failsB('no-clip'), 'clip-per-tensor': failsB('clip-per-tensor'), 'warmup-off-by-one': c.d3aSchedule.sabotageWarmupOffByOne > 0 };
    out.D3 = { outcome: passB && c.d3aSchedule.differingSteps === 0 && Object.values(caught).every(Boolean) ? 'pass for (b) and the schedule; (a) on the recorded runs is checked by select' : 'fail',
      points: b.real, scheduleDifferingSteps: c.d3aSchedule.differingSteps, sabotageCaught: caught };
  }
  if (existsSync(`${ROOT}results/m3-d4.json`)) {
    const d = json('results/m3-d4.json'), t = T('D4');
    if (d.error) out.D4 = { outcome: 'fail', error: d.error };
    else {
      const max = (arr, f) => arr.reduce((m, x) => Math.max(m, Number.isNaN(f(x)) ? Infinity : f(x)), 0);
      const S = d.steps;
      const m = {
        update: max(S, (s) => s.vsInterpreter.update), adamState: max(S, (s) => s.vsInterpreter.adamState), loss: max(S, (s) => s.vsInterpreter.loss),
        indUpdate: max(S, (s) => s.vsIndependent.update), indAdamState: max(S, (s) => s.vsIndependent.adamState), indScale: max(S, (s) => s.vsIndependent.scale),
        d3bScale: Math.max(...Object.values(c.d3b.real).map((p) => p.scaleRelative)),
      };
      const pass = S.length === t.steps && m.update <= t.update_relative && m.adamState <= t.adam_state_relative && m.loss <= t.loss_relative
        && m.indUpdate <= t.independent_update_relative && m.indAdamState <= t.independent_adam_state_relative && m.indScale <= t.independent_clip_scale_relative
        && m.d3bScale <= t.independent_clip_scale_relative;
      const over = (v, lim) => Number.isNaN(v) || v > lim;
      const g = d.sabotage.gpuOnly, sh = d.sabotage.shared;
      const caught = {
        'lr-double (every step)': g['lr-double'].every((s) => over(s.vsInterpreter.update, t.update_relative)),
        'ln-bias-lr (subtle)': g['ln-bias-lr'].some((s) => over(s.vsInterpreter.update, t.update_relative)),
        'bias-off-by-one, independent (every step)': sh['bias-off-by-one'].every((s) => over(s.vsIndependent.update, t.independent_update_relative)),
        'clip-skip-headb, independent at the clipping-active point': Object.values(c.d3b.sabotage['clip-skip-headb']).some((p) => p.active && p.scaleRelative > t.independent_clip_scale_relative),
      };
      const predictedMissed = {
        'exp-kernel (predicted missed)': g['exp-kernel'].some((s) => over(s.vsInterpreter.update, t.update_relative) || over(s.vsInterpreter.adamState, t.adam_state_relative) || over(s.vsInterpreter.loss, t.loss_relative)),
        'bias-off-by-one, interpreter comparison (predicted missed)': sh['bias-off-by-one'].some((s) => over(s.vsInterpreter.update, t.update_relative)),
        'clip-skip-headb at matched steps, independent': sh['clip-skip-headb'].some((s) => over(s.vsIndependent.scale, t.independent_clip_scale_relative)),
      };
      out.D4 = { outcome: pass && Object.values(caught).every(Boolean) ? 'pass' : 'fail', underCriteria: 'original (results/m3-criteria.json)', measured: m, sabotageCaught: caught, detectedWherePredictedMissedOrUnrequired: predictedMissed };
    }
  }
  if (existsSync(`${ROOT}results/m3-d4-amendment-1.json`)) {
    const d = json('results/m3-d4-amendment-1.json'), t = T('D4');
    if (d.error) out['D4-amendment-1'] = { outcome: 'fail', error: d.error };
    else {
      const S = d.steps;
      const worstOf = (arr, f) => arr.reduce((mx, x) => { const v = num(f(x)); return Number.isFinite(v) ? Math.max(mx, v) : Infinity; }, 0);
      const m = {
        update: worstOf(S, (s) => s.vsInterpreter.update), adamState: worstOf(S, (s) => s.vsInterpreter.adamState), loss: worstOf(S, (s) => s.vsInterpreter.loss),
        indAdamState: worstOf(S, (s) => s.vsIndependent.adamState), indScale: worstOf(S, (s) => s.vsIndependent.scale),
        d3bScale: Math.max(...Object.values(c.d3b.real).map((p) => p.scaleRelative)),
        a1WorstRatio: worstOf(S, (s) => s.amended.worstRatio), a1ElementsOver: S.reduce((a, s) => a + s.amended.over + s.amended.nonFinite, 0), a1Elements: S.reduce((a, s) => a + s.amended.elements, 0),
        a2WorstRatio: worstOf(S, (s) => Math.max(num(s.amended.b1pow.ratio), num(s.amended.b2pow.ratio))),
      };
      const tensorsOver = [...new Set(S.flatMap((s) => Object.entries(s.amended.perTensor).filter(([, v]) => !within(v, 1)).map(([n]) => n)))];
      const pass = S.length === t.steps && within(m.update, t.update_relative) && within(m.adamState, t.adam_state_relative) && within(m.loss, t.loss_relative)
        && within(m.indAdamState, t.independent_adam_state_relative) && within(m.indScale, t.independent_clip_scale_relative) && within(m.d3bScale, t.independent_clip_scale_relative)
        && m.a1ElementsOver === 0 && within(m.a2WorstRatio, 1);
      const detected = (v, lim) => !within(v, lim);
      const g = d.sabotage.gpuOnly, sh = d.sabotage.shared;
      const a1Detected = (e) => e.amended.over + e.amended.nonFinite > 0;
      const caught = {
        'lr-double, interpreter (every step)': g['lr-double'].every((s) => detected(s.vsInterpreter.update, t.update_relative)),
        'ln-bias-lr, interpreter (predicted caught)': g['ln-bias-lr'].some((s) => detected(s.vsInterpreter.update, t.update_relative)),
        'bias-off-by-one, A1 per element (predicted caught, every step)': sh['bias-off-by-one'].every(a1Detected),
        'clip-skip-headb, scale at the clipping-active D3(b) point': Object.values(c.d3b.sabotage['clip-skip-headb']).some((p) => p.active && p.scaleRelative > t.independent_clip_scale_relative),
      };
      const recorded = {
        'exp-kernel, A1 and plain-JS Adam state (predicted missed)': g['exp-kernel'].some((s) => a1Detected(s) || detected(s.vsIndependent.adamState, t.independent_adam_state_relative)) ? 'detected' : 'missed',
        'exp-kernel, interpreter comparison (expected to detect, as in the failed run)': g['exp-kernel'].some((s) => detected(s.vsInterpreter.update, t.update_relative) || detected(s.vsInterpreter.adamState, t.adam_state_relative) || detected(s.vsInterpreter.loss, t.loss_relative)) ? 'detected' : 'missed',
        'bias-off-by-one, interpreter comparison': sh['bias-off-by-one'].some((s) => detected(s.vsInterpreter.update, t.update_relative)) ? 'detected' : 'missed',
        'clip-skip-headb, scale at matched steps': sh['clip-skip-headb'].some((s) => detected(s.vsIndependent.scale, t.independent_clip_scale_relative)) ? 'detected' : 'missed',
      };
      out['D4-amendment-1'] = { outcome: pass && Object.values(caught).every(Boolean) ? 'pass' : 'fail', underCriteria: `${AMENDMENT_1.file} (sha256 ${AMENDMENT_1.sha256})`,
        measured: m, tensorsOverA1Bound: tensorsOver, sabotageCaught: caught, predictionsRecorded: recorded };
    }
  }
  if (existsSync(`${ROOT}results/m3-d5.json`)) {
    const d = json('results/m3-d5.json'), t = T('D5');
    if (d.error) out.D5 = { outcome: 'fail', error: d.error };
    else {
      const maxDiff = (a) => a.reduce((m, x, i) => Math.max(m, Math.abs(x - d.f64Loss[i])), 0);
      const real = maxDiff(d.gpuLoss);
      const sab = Object.fromEntries(Object.entries(d.sabotage).map(([k, v]) => [k, maxDiff(v)]));
      const caught = { 'lr-double': sab['lr-double'] > t.max_abs_loss_difference_nats, 'mask-last-block': sab['mask-last-block'] > t.max_abs_loss_difference_nats };
      out.D5 = { outcome: d.gpuLoss.length === t.steps && real <= t.max_abs_loss_difference_nats && Object.values(caught).every(Boolean) ? 'pass' : 'fail',
        maxAbsLossDifference: real, sabotageMaxDifference: sab, sabotageCaught: caught, lnBiasLrDetected: sab['ln-bias-lr'] > t.max_abs_loss_difference_nats };
    }
  }
  if (existsSync(`${ROOT}results/m3-d6.json`)) {
    const d = json('results/m3-d6.json'), t = T('D6');
    if (d.error) out.D6 = { outcome: 'fail', error: d.error };
    else {
      const last50 = (a) => a.slice(-50).reduce((s, x) => s + x, 0) / 50;
      const f = last50(d.f64Loss);
      const real = { train: Math.abs(last50(d.gpuLoss) - f), validation: Math.abs(d.gpuVal.loss - d.f64Val.loss) };
      const sab = Object.fromEntries(Object.keys(d.sabotage).map((k) => [k, { train: Math.abs(last50(d.sabotage[k]) - f), validation: Math.abs(d.sabotageVal[k].loss - d.f64Val.loss) }]));
      const det = (k) => sab[k].train > t.mean_last50_train_loss_difference_nats || sab[k].validation > t.validation_loss_difference_nats;
      const caught = { 'no-bias-correction': det('no-bias-correction'), 'mask-last-block': det('mask-last-block') };
      out.D6 = { outcome: real.train <= t.mean_last50_train_loss_difference_nats && real.validation <= t.validation_loss_difference_nats && Object.values(caught).every(Boolean) ? 'pass' : 'fail',
        difference: real, gpuValidation: d.gpuVal, f64Validation: d.f64Val, sabotage: sab, sabotageCaught: caught, eps1e6Detected: det('eps-1e-6') };
    }
  }
  write('m3-checks.json', { criteriaSha256: LOCKED_SHA256, amendments: [AMENDMENT_1], outcomes: out });
  for (const [k, v] of Object.entries(out)) console.log(k, v.outcome);
}

// ---- selection ------------------------------------------------------------
function select() {
  const ch = json('results/m3-checks.json').outcomes;
  // D4 is judged under amendment 1; its failure under the original criteria stays in m3-checks.json.
  for (const k of ['D1', 'D2', 'D3', 'D4-amendment-1', 'D5', 'D6']) if (!ch[k] || ch[k].outcome.startsWith('fail')) throw new Error(`${k} has not passed; no selection`);
  const tr = json('results/m3-train.json');
  if (!tr.done || tr.error) throw new Error('m3-train.json incomplete');
  const own = (t, peak) => (t < 200 ? (peak * (t + 1)) / 200 : peak * (0.1 + 0.45 * (1 + Math.cos((Math.PI * (t - 200)) / 3800))));
  const d3a = tr.runs.map((r) => ({ peak: r.peak, steps: r.lr32.length, differingSteps: r.lr32.filter((x, t) => x !== Math.fround(own(t, r.peak))).length }));
  const d1drawn = { bound: tr.maxOffsetBound, maxDrawn: tr.drawnOffsets.max, ok: tr.maxOffsetBound + 129 <= TRAIN_END && tr.drawnOffsets.max <= tr.maxOffsetBound && tr.drawnOffsets.min >= 0 };
  if (!d1drawn.ok || d3a.some((r) => r.differingSteps !== 0 || r.steps !== 4000)) {
    write('m3-selection.json', { criteriaSha256: LOCKED_SHA256, outcome: 'fail', d1drawn, d3a });
    throw new Error('D1 or D3(a) failed on the recorded runs; no selection');
  }
  let best = null;
  for (const r of tr.runs) for (const v of r.validation) if (!best || v.loss < best.loss || (v.loss === best.loss && v.step < best.step)) best = { peak: r.peak, step: v.step, loss: v.loss };
  const run = tr.runs.find((r) => r.peak === best.peak);
  if (run.best.step !== best.step) throw new Error('the run\'s saved checkpoint is not its best validation step');
  const file = read(run.best.checkpoint.file);
  if (sha256(file) !== run.best.checkpoint.sha256) throw new Error('checkpoint file does not match its recorded SHA-256');
  const median = (a) => { const s = [...a].sort((x, y) => x - y); const n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  const cpuR = json('results/m3-cpu.json');
  write('m3-selection.json', {
    criteriaSha256: LOCKED_SHA256,
    rule: criteria.training.tuning,
    selected: { peak: best.peak, step: best.step, validationLoss: best.loss, checkpoint: run.best.checkpoint },
    selectedTrainLoss: run.best.train,
    validationCurves: tr.runs.map((r) => ({ peak: r.peak, validation: r.validation.map((v) => [v.step, v.loss]) })),
    baselinesOnValidation: { unigram: cpuR.d2.real.unigram.validation, bigram: cpuR.d2.real.bigram.validation, bigramK: cpuR.d2.real.bigram.chosenK },
    msPerStepMedian100to3999: tr.runs.map((r) => ({ peak: r.peak, ms: median(r.ms.slice(100, 4000)) })),
    d3a, d1drawn,
    testSliceEvaluated: false,
  });
  console.log('selected', JSON.stringify(best));
}

export { baselines, scoreTable, scoreDirect };

if (process.argv[1] === new URL(import.meta.url).pathname) {
  const mode = process.argv[2];
  if (mode === 'cpu') cpu(); else if (mode === 'checks') checks(); else if (mode === 'select') select(); else throw new Error('usage: node tools/m3.js cpu|checks|select');
}
