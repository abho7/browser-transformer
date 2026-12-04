// M3's training step as one IR graph: forward, backward, global-norm clipping
// and Adam, with the learning rate as a scalar input. Also the evaluation
// graph, the learning-rate schedule and the batch sampler.
// results/m3-criteria.json fixes every constant here.

import { grad } from '../vendor/tensor-compiler-webgpu/src/autodiff.js';
import { lower } from '../vendor/tensor-compiler-webgpu/src/gpu/lower.js';
import { Graph } from '../vendor/tensor-compiler-webgpu/src/ir/graph.js';
import { Rng } from '../vendor/tensor-compiler-webgpu/src/testing/rng.js';
import { buildForward, paramSpec, causalMask } from './model.js';

export const ADAM = { beta1: 0.9, beta2: 0.99, eps: 1e-8 };
export const CLIP = 1.0;
export const CLIP_EPS = 1e-12;

/** Sabotages (each used only by a check that must detect it, or is predicted to miss it). */
export const STEP_SABOTAGE = [
  'bias-off-by-one', 'no-bias-correction', 'eps-1e-6', 'lr-double', 'ln-bias-lr',
  'no-clip', 'clip-per-tensor', 'clip-skip-headb', 'mask-last-block',
];

const sumAll = (g, x) => { let r = x; while (g.shape(r).length > 0) r = g.sum(r, 0, false); return r; };

/**
 * Clip `grads` (name -> id) on graph g by the global norm. Returns
 * { clipped, norm, scale }. scale = 1 - relu(1 - CLIP / (norm + CLIP_EPS)).
 */
export function clipGradients(g, names, grads, { sabotage } = {}) {
  const scaleOf = (norm) => g.sub(g.const(1), g.relu(g.sub(g.const(1), g.div(g.const(CLIP), g.add(norm, g.const(CLIP_EPS))))));
  const sq = (id) => sumAll(g, g.mul(id, id));
  let total = null;
  for (const n of names) {
    if (sabotage === 'clip-skip-headb' && n === 'headb') continue;
    total = total === null ? sq(grads[n]) : g.add(total, sq(grads[n]));
  }
  const norm = g.sqrt(total);
  if (sabotage === 'no-clip') return { clipped: { ...grads }, norm, scale: g.const(1) };
  if (sabotage === 'clip-per-tensor') {
    const clipped = Object.fromEntries(names.map((n) => [n, g.mul(grads[n], scaleOf(g.sqrt(sq(grads[n]))))]));
    return { clipped, norm, scale: scaleOf(norm) };
  }
  const scale = scaleOf(norm);
  return { clipped: Object.fromEntries(names.map((n) => [n, g.mul(grads[n], scale)])), norm, scale };
}

/** Learning rate at step t (0-based) of a run of `total` steps with `warmup` warmup steps. */
export function lrAt(t, peak, total, warmup, { sabotage } = {}) {
  if (t < warmup) return (peak * (sabotage === 'warmup-off-by-one' ? t : t + 1)) / warmup;
  return peak * (0.1 + 0.45 * (1 + Math.cos((Math.PI * (t - warmup)) / (total - warmup))));
}

/** The largest training-window offset: the window of T + 1 characters must end inside train. */
export const maxTrainOffset = (nTrain, T) => nTrain - (T + 1);

/** Per step, B window offsets uniform in [0, maxOffset], seeded. */
export function trainOffsets(steps, B, maxOffset, seed) {
  const rng = new Rng((seed * 104729 + 5) >>> 0);
  return Array.from({ length: steps }, () => Array.from({ length: B }, () => rng.int(0, maxOffset)));
}

/** Evaluation windows over [start, end): T + 1 characters at stride T, every target once. */
export function evalOffsets(start, end, T) {
  const out = [];
  for (let o = start; o + T + 1 <= end; o += T) out.push(o);
  return out;
}

/** Names of the state carried between steps: [input name, output name]. */
export function stateMap(names) {
  return [
    ...names.flatMap((p) => [[p, `new:${p}`], [`m.${p}`, `newm:${p}`], [`v.${p}`, `newv:${p}`]]),
    ['b1pow', 'newb1pow'], ['b2pow', 'newb2pow'],
  ];
}

/** Initial optimizer state: moments 0, beta powers 1. */
export function initialState(V, cfg, params) {
  const s = { ...params, b1pow: [1], b2pow: [1] };
  for (const [p, shape] of paramSpec(V, cfg)) {
    const n = shape.reduce((a, b) => a * b, 1);
    s[`m.${p}`] = new Float64Array(n);
    s[`v.${p}`] = new Float64Array(n);
  }
  return s;
}

/**
 * One training step as a graph. Inputs: the parameters, m.<p>, v.<p>, b1pow,
 * b2pow, x, y, lr and the loss cotangent. Outputs: loss, gnorm, scale,
 * grad:<p> (before clipping), new:<p>, newm:<p>, newv:<p>, newb1pow, newb2pow.
 */
export function buildTrainStep(V, B, cfg, { sabotage } = {}) {
  if (sabotage && !STEP_SABOTAGE.includes(sabotage)) throw new Error(`unknown sabotage ${sabotage}`);
  const masks = sabotage === 'mask-last-block' ? Object.assign([], { [cfg.L - 1]: causalMask(cfg, 1) }) : undefined;
  const f = buildForward(V, B, cfg, { masks });
  const names = paramSpec(V, cfg).map(([n]) => n);
  const G = grad(f.graph, [f.loss], names.map((n) => f.ids[n]));
  const g = G.graph;
  const raw = Object.fromEntries(names.map((n, i) => [n, G.grads[i]]));
  const lrIn = g.input('lr', []);
  const b1pow = g.input('b1pow', []), b2pow = g.input('b2pow', []);
  const m = Object.fromEntries(names.map((n) => [n, g.input(`m.${n}`, g.shape(f.ids[n]))]));
  const v = Object.fromEntries(names.map((n) => [n, g.input(`v.${n}`, g.shape(f.ids[n]))]));

  const { clipped, norm, scale } = clipGradients(g, names, raw, { sabotage });

  const c = (x) => g.const(x);
  const { beta1, beta2 } = ADAM;
  const eps = sabotage === 'eps-1e-6' ? 1e-6 : ADAM.eps;
  const nb1 = g.mul(b1pow, c(beta1)), nb2 = g.mul(b2pow, c(beta2));
  let bc1 = g.sub(c(1), nb1), bc2 = g.sub(c(1), nb2);
  if (sabotage === 'bias-off-by-one') { bc1 = g.sub(c(1), b1pow); bc2 = g.sub(c(1), b2pow); }
  if (sabotage === 'no-bias-correction') { bc1 = c(1); bc2 = c(1); }
  const lr = sabotage === 'lr-double' ? g.mul(lrIn, c(2)) : lrIn;

  const outputs = { loss: f.loss, gnorm: norm, scale, newb1pow: nb1, newb2pow: nb2 };
  for (const n of names) {
    const gp = clipped[n];
    const m2 = g.add(g.mul(c(beta1), m[n]), g.mul(c(1 - beta1), gp));
    const v2 = g.add(g.mul(c(beta2), v[n]), g.mul(c(1 - beta2), g.mul(gp, gp)));
    const update = g.div(g.div(m2, bc1), g.add(g.sqrt(g.div(v2, bc2)), c(eps)));
    const lrp = sabotage === 'ln-bias-lr' && n === 'b4.ln2.b' ? g.mul(lr, c(1.05)) : lr;
    outputs[`grad:${n}`] = raw[n];
    outputs[`new:${n}`] = g.sub(f.ids[n], g.mul(lrp, update));
    outputs[`newm:${n}`] = m2;
    outputs[`newv:${n}`] = v2;
  }
  const pinned = new Set([...g.nodes.filter((n) => n.op === 'input' || n.op === 'const').map((n) => n.id), ...Object.values(outputs)]);
  return { graph: g, names, outputs, pinned, cotangent: G.cotangents[0], lowered: lower(g, { matmul: 'tiled' }) };
}

/** Forward only, with the negative log-likelihood of every target: output 'nll', [B·T]. */
export function buildEvalGraph(V, B, cfg) {
  const f = buildForward(V, B, cfg);
  const g = f.graph;
  const nll = g.neg(g.sum(g.mul(f.ids.y, g.logSoftmax(f.logits, 1)), 1));
  const outputs = { nll };
  const pinned = new Set([...g.nodes.filter((n) => n.op === 'input' || n.op === 'const').map((n) => n.id), nll]);
  return { graph: g, outputs, pinned, lowered: lower(g, { matmul: 'tiled' }) };
}

export { Graph };
