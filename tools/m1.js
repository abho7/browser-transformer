// Runs M1's checks on the float64 interpreter and writes results/m1.json and
// results/data.json. Thresholds come from results/m1-criteria.json, which was
// written before this ran; its SHA-256 goes into the results.
//
// usage: node tools/m1.js

import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { evaluate } from '../vendor/tensor-compiler-webgpu/src/interp.js';
import { grad, RULES } from '../vendor/tensor-compiler-webgpu/src/autodiff.js';
import * as ref from '../vendor/tensor-compiler-webgpu/src/m3b/model.js';
import { buildForward, initParams, paramSpec, paramCount, causalMask } from '../src/model.js';
import { encodeText, windows, encodeBatch } from '../src/data.js';

const ROOT = new URL('..', import.meta.url).pathname;
const criteriaText = readFileSync(`${ROOT}results/m1-criteria.json`);
const criteria = JSON.parse(criteriaText);
const crit = Object.fromEntries(criteria.criteria.map((c) => [c.id, c]));
const { m3b, full, tiny } = criteria.configs;

const textBytes = readFileSync(`${ROOT}${criteria.data.text}`);
const sha256 = (b) => createHash('sha256').update(b).digest('hex');
if (sha256(textBytes) !== criteria.data.sha256) throw new Error('the text does not have the recorded SHA-256');
const { vocab, ids, nTrain } = encodeText(textBytes.toString('utf8'));
const V = vocab.length;

const f64 = (a) => Float64Array.from(a);
const bits = (a) => new BigUint64Array(Float64Array.from(a).buffer);
/** Elements whose float64 bit patterns differ (lengths must match). */
function differingBits(a, b) {
  if (a.length !== b.length) return Infinity;
  const x = bits(a), y = bits(b);
  let n = 0;
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) n++;
  return n;
}
const log = (...a) => console.log(...a);

/** Loss, logits and every parameter's gradient on the interpreter. */
function gradients(f, names, params, x, y, rules = RULES) {
  const G = grad(f.graph, [f.loss], names.map((n) => f.ids[n]), { rules });
  const v = evaluate(G.graph, { ...params, x, y, [G.cotangents[0]]: [1] });
  return { loss: v[f.loss], logits: v[f.logits], grads: Object.fromEntries(names.map((n, i) => [n, v[G.grads[i]]])) };
}

// ---- C1: milestone 3b's model, bitwise ------------------------------------
function c1() {
  const c = crit['C1-m3b-bitwise'];
  const names = paramSpec(V, m3b).map(([n]) => n);
  const { x, y } = encodeBatch(windows(ids, [0, 1000], m3b.T), V, m3b.T);
  const theirs = ref.buildForward(V, 2);
  const compare = (cfg) => {
    const ours = buildForward(V, 2, cfg);
    const oj = ours.graph.toJSON().nodes, tj = theirs.graph.toJSON().nodes;
    let differingNodes = Math.abs(oj.length - tj.length);
    for (let i = 0; i < Math.min(oj.length, tj.length); i++) if (JSON.stringify(oj[i]) !== JSON.stringify(tj[i])) differingNodes++;
    const perSeed = [1, 2].map((seed) => {
      const pOurs = Object.fromEntries(Object.entries(initParams(V, seed, cfg)).map(([k, v]) => [k, f64(v)]));
      const pTheirs = Object.fromEntries(Object.entries(ref.initParams(V, seed)).map(([k, v]) => [k, f64(v)]));
      let paramBits = 0;
      for (const n of names) paramBits += differingBits(pOurs[n], pTheirs[n]);
      const o = gradients(ours, names, pOurs, x, y);
      const t = gradients(theirs, names, pTheirs, x, y);
      let gradBits = 0, gradElements = 0;
      for (const n of names) { gradBits += differingBits(o.grads[n], t.grads[n]); gradElements += t.grads[n].length; }
      return {
        seed, loss: o.loss[0],
        differing: { params: paramBits, logits: differingBits(o.logits, t.logits), loss: differingBits(o.loss, t.loss), gradients: gradBits },
        compared: { logits: t.logits.length, gradients: gradElements },
      };
    });
    const totalBits = perSeed.reduce((s, r) => s + r.differing.params + r.differing.logits + r.differing.loss + r.differing.gradients, 0);
    return { graphNodes: { ours: oj.length, theirs: tj.length, differing: differingNodes }, perSeed, totalBits };
  };
  const real = compare(m3b);
  const sabotage = compare({ ...m3b, eps: 1e-3 });
  const th = c.threshold;
  const pass = real.graphNodes.differing <= th.differing_graph_nodes && real.totalBits <= th.differing_float64_bit_patterns;
  const sabotageCaught = sabotage.graphNodes.differing > 0 || sabotage.totalBits > 0;
  log('C1', pass ? 'pass' : 'FAIL', JSON.stringify({ nodes: real.graphNodes, bits: real.totalBits }), 'sabotage caught:', sabotageCaught);
  return { id: c.id, pass: pass && sabotageCaught, measured: real, sabotage: { graphNodes: sabotage.graphNodes, totalBits: sabotage.totalBits, caught: sabotageCaught } };
}

// ---- C2: tiny config against finite differences ---------------------------
function c2() {
  const c = crit['C2-tiny-finite-differences'];
  const f = buildForward(V, 2, tiny);
  const names = paramSpec(V, tiny).map(([n]) => n);
  const params = Object.fromEntries(Object.entries(initParams(V, 1, tiny)).map(([k, v]) => [k, f64(v)]));
  const { x, y } = encodeBatch(windows(ids, [0, 1000], tiny.T), V, tiny.T);
  const lossAt = () => evaluate(f.graph, { ...params, x, y })[f.loss][0];

  const fd = {};
  let skipped = 0;
  for (const n of names) {
    const p = params[n];
    fd[n] = new Float64Array(p.length);
    for (let j = 0; j < p.length; j++) {
      const x0 = p[j];
      const h = 1e-5 * Math.max(1, Math.abs(x0));
      const central = (s) => { p[j] = x0 + s; const a = lossAt(); p[j] = x0 - s; const b = lossAt(); p[j] = x0; return (a - b) / (2 * s); };
      const d1 = central(h), d2 = central(h / 2);
      fd[n][j] = (4 * d2 - d1) / 3;
      if (!Number.isFinite(fd[n][j])) skipped++;
    }
  }
  const score = (rules) => {
    const { grads } = gradients(f, names, params, x, y, rules);
    let worst = 0, where = '', elements = 0, over = 0;
    for (const n of names) for (let j = 0; j < grads[n].length; j++) {
      elements++;
      const g = grads[n][j], e = fd[n][j];
      const err = Number.isFinite(g) && Number.isFinite(e) ? Math.abs(g - e) / Math.max(1, Math.abs(g), Math.abs(e)) : Infinity;
      if (err > c.threshold.max_error) over++;
      if (!(err <= worst)) { worst = err; where = `${n}[${j}]: autodiff ${g}, finite difference ${e}`; }
    }
    return { elements, maxError: worst, worstAt: where, elementsOverThreshold: over };
  };
  const real = score(RULES);
  const sabotage = score({ ...RULES, tanh: (G, n, gy) => [G.mul(gy, G.sub(G.const(1), n.id))] });
  const pass = real.maxError <= c.threshold.max_error && skipped <= c.threshold.elements_skipped;
  const sabotageCaught = sabotage.maxError > c.threshold.max_error;
  log('C2', pass ? 'pass' : 'FAIL', JSON.stringify(real), 'skipped', skipped, 'sabotage caught:', sabotageCaught, sabotage.maxError);
  return { id: c.id, pass: pass && sabotageCaught, measured: { ...real, elementsSkipped: skipped }, sabotage: { ...sabotage, caught: sabotageCaught } };
}

// ---- C3: causality at the full config -------------------------------------
function c3() {
  const c = crit['C3-full-causality'];
  const positions = [1, 40, 77, 127];
  const params = Object.fromEntries(Object.entries(initParams(V, 1, full)).map(([k, v]) => [k, f64(v)]));
  const [seq] = windows(ids, [0], full.T);
  const rowsDiffer = (a, b, r) => differingBits(a.subarray(r * V, (r + 1) * V), b.subarray(r * V, (r + 1) * V));
  const probe = (reach) => {
    const f = buildForward(V, 1, full, { mask: causalMask(full, reach) });
    const logitsFor = (s) => { const { x, y } = encodeBatch([s], V, full.T); return evaluate(f.graph, { ...params, x, y })[f.logits]; };
    const base = logitsFor(seq);
    return positions.map((p) => {
      const changed = [...seq];
      changed[p] = (changed[p] + 1) % V;
      const l = logitsFor(changed);
      let before = 0;
      for (let r = 0; r < p; r++) before += rowsDiffer(base, l, r);
      return { p, differingBeforeP: before, rowPChanged: rowsDiffer(base, l, p) > 0, rowPMinus1Changed: rowsDiffer(base, l, p - 1) > 0 };
    });
  };
  const real = probe(0);
  const sabotage = probe(1);
  const th = c.threshold;
  const pass = real.every((r) => r.differingBeforeP <= th.differing_bit_patterns_in_rows_before_p && r.rowPChanged === th.row_p_must_change);
  const sabotageCaught = sabotage.every((r) => r.rowPMinus1Changed);
  log('C3', pass ? 'pass' : 'FAIL', JSON.stringify(real), 'sabotage caught:', sabotageCaught);
  return { id: c.id, pass: pass && sabotageCaught, measured: real, sabotage: { positions: sabotage, caught: sabotageCaught } };
}

// ---- C4: parameter count ---------------------------------------------------
function c4() {
  const c = crit['C4-parameter-count'];
  const n = paramCount(V, full);
  const pass = n >= c.threshold.min && n <= c.threshold.max;
  log('C4', pass ? 'pass' : 'FAIL', n);
  return { id: c.id, pass, measured: { parameters: n, m3bConfigParameters: paramCount(V, m3b) } };
}

const trainChars = new Set(ids.slice(0, nTrain));
const data = {
  text: criteria.data.text, sha256: criteria.data.sha256,
  characters: ids.length, vocabulary: V, trainCharacters: nTrain, validationCharacters: ids.length - nTrain,
  vocabularyMissingFromTrain: V - trainChars.size,
};
writeFileSync(`${ROOT}results/data.json`, JSON.stringify(data, null, 2) + '\n');

const results = [c4(), c1(), c2(), c3()];
const out = {
  milestone: 'M1',
  criteriaSha256: sha256(criteriaText),
  node: process.version,
  pass: results.every((r) => r.pass),
  criteria: results,
};
writeFileSync(`${ROOT}results/m1.json`, JSON.stringify(out, null, 2) + '\n');
log(out.pass ? 'M1 PASS' : 'M1 FAIL');
