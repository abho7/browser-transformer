// The model: a decoder-only, pre-LayerNorm character transformer with GELU,
// learned positions and an untied head, built only from the compiler's IR ops.
//
// It is milestone 3b's model (vendor/.../src/m3b/model.js) with its fixed
// CONFIG replaced by a `cfg` argument and its bug-injection options removed.
// Every graph node is emitted in the same order as there, so at milestone 3b's
// config the two build identical graphs; tools/m1.js checks that, and the
// float64 values, bitwise.
//
// cfg: { T, d, H, dh, L, ff, eps, mask }. Tokens arrive one-hot as [B·T, V],
// so the embedding lookup is a matmul.

import { Graph } from '../vendor/tensor-compiler-webgpu/src/ir/graph.js';
import { Rng } from '../vendor/tensor-compiler-webgpu/src/testing/rng.js';

const BLOCK_PARAMS = ['ln1.g', 'ln1.b', 'wq', 'wk', 'wv', 'wo', 'bo', 'ln2.g', 'ln2.b', 'w1', 'b1', 'w2', 'b2'];

/** Parameters in their fixed order: [name, shape, init], init ['uniform', bound], ['ones'] or ['zeros']. */
export function paramSpec(V, { T, d, L, ff }) {
  const linear = (fanIn) => ['uniform', 1 / Math.sqrt(fanIn)];
  const spec = [['tok', [V, d], ['uniform', 1]], ['pos', [T, d], ['uniform', 1]]];
  for (let l = 0; l < L; l++) {
    const p = `b${l}.`;
    spec.push(
      [`${p}ln1.g`, [d], ['ones']], [`${p}ln1.b`, [d], ['zeros']],
      [`${p}wq`, [d, d], linear(d)], [`${p}wk`, [d, d], linear(d)], [`${p}wv`, [d, d], linear(d)],
      [`${p}wo`, [d, d], linear(d)], [`${p}bo`, [d], linear(d)],
      [`${p}ln2.g`, [d], ['ones']], [`${p}ln2.b`, [d], ['zeros']],
      [`${p}w1`, [d, ff], linear(d)], [`${p}b1`, [ff], linear(d)],
      [`${p}w2`, [ff, d], linear(ff)], [`${p}b2`, [d], linear(ff)],
    );
  }
  spec.push(['lnf.g', [d], ['ones']], ['lnf.b', [d], ['zeros']], ['head', [d, V], linear(d)], ['headb', [V], linear(d)]);
  return spec;
}

export const count = (shape) => shape.reduce((a, b) => a * b, 1);
export const paramCount = (V, cfg) => paramSpec(V, cfg).reduce((n, [, s]) => n + count(s), 0);

/** Initial parameters for `seed`, drawn in paramSpec order, each tensor row-major (milestone 3b's scheme). */
export function initParams(V, seed, cfg) {
  const rng = new Rng((seed * 7001 + 13) >>> 0);
  const out = {};
  for (const [name, shape, [kind, bound]] of paramSpec(V, cfg)) {
    const n = count(shape);
    out[name] = kind === 'uniform' ? rng.array(n, -bound, bound) : new Array(n).fill(kind === 'ones' ? 1 : 0);
  }
  return out;
}

/** The causal mask: 0 where row i may see column j (j <= i + reach), cfg.mask elsewhere. reach != 0 only in sabotage checks. */
export function causalMask(cfg, reach = 0) {
  const m = [];
  for (let i = 0; i < cfg.T; i++) for (let j = 0; j < cfg.T; j++) m.push(j <= i + reach ? 0 : cfg.mask);
  return m;
}

function layerNorm(g, x, gain, bias, { d, eps }) {
  const mean = g.div(g.sum(x, 1, true), g.const(d));
  const xc = g.sub(x, mean);
  const variance = g.div(g.sum(g.mul(xc, xc), 1, true), g.const(d));
  const y = g.div(xc, g.sqrt(g.add(variance, g.const(eps))));
  return g.add(g.mul(y, gain), bias);
}

function gelu(g, x) {
  const cube = g.mul(x, g.mul(x, x));
  const inner = g.mul(g.const(Math.sqrt(2 / Math.PI)), g.add(x, g.mul(g.const(0.044715), cube)));
  return g.mul(g.mul(g.const(0.5), x), g.add(g.const(1), g.tanh(inner)));
}

function attention(g, a, p, B, cfg, mask) {
  const { T, d, H, dh } = cfg;
  const heads = (w) => g.transpose(g.reshape(g.matmul(a, p[w]), [B, T, H, dh]), [0, 2, 1, 3]);
  const q = heads('wq'), k = heads('wk'), v = heads('wv');
  let s = g.matmul(q, g.transpose(k, [0, 1, 3, 2]));
  s = g.mul(s, g.const(1 / Math.sqrt(dh)));
  s = g.add(s, g.const(mask, [T, T]));
  const probs = g.softmax(s, 3);
  const o = g.matmul(probs, v);
  const merged = g.reshape(g.transpose(o, [0, 2, 1, 3]), [B * T, d]);
  return g.add(g.matmul(merged, p.wo), p.bo);
}

/**
 * The logits' id, [B·T, V]; `ids` maps every parameter name and 'x' to node ids.
 * `masks[l]`, if given, replaces block l's mask (sabotage checks only).
 */
export function logitsOf(g, ids, V, B, cfg, { mask = causalMask(cfg), masks } = {}) {
  const { T, d, L } = cfg;
  let h = g.reshape(g.add(g.reshape(g.matmul(ids.x, ids.tok), [B, T, d]), ids.pos), [B * T, d]);
  for (let l = 0; l < L; l++) {
    const p = Object.fromEntries(BLOCK_PARAMS.map((k) => [k, ids[`b${l}.${k}`]]));
    h = g.add(h, attention(g, layerNorm(g, h, p['ln1.g'], p['ln1.b'], cfg), p, B, cfg, masks?.[l] ?? mask));
    const m = layerNorm(g, h, p['ln2.g'], p['ln2.b'], cfg);
    h = g.add(h, g.add(g.matmul(gelu(g, g.add(g.matmul(m, p.w1), p.b1)), p.w2), p.b2));
  }
  return g.add(g.matmul(layerNorm(g, h, ids['lnf.g'], ids['lnf.b'], cfg), ids.head), ids.headb);
}

/** Mean next-token negative log-likelihood over all `rows` positions; `y` is one-hot [B·T, V]. */
export function lossOf(g, logits, y, rows) {
  const logp = g.logSoftmax(logits, 1);
  return g.div(g.neg(g.sum(g.sum(g.mul(y, logp), 1), 0)), g.const(rows));
}

/** A forward graph whose inputs are the parameters, x and y. Returns { graph, ids, logits, loss }. */
export function buildForward(V, B, cfg, options = {}) {
  const g = new Graph();
  const ids = {};
  for (const [name, shape] of paramSpec(V, cfg)) ids[name] = g.input(name, shape);
  ids.x = g.input('x', [B * cfg.T, V]);
  ids.y = g.input('y', [B * cfg.T, V]);
  const logits = logitsOf(g, ids, V, B, cfg, options);
  const loss = lossOf(g, logits, ids.y, B * cfg.T);
  return { graph: g, ids, logits, loss };
}
