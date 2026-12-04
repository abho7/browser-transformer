// An independent float64 reference for one optimizer step: global-norm
// clipping and Adam, written as plain loops over arrays. It deliberately
// imports nothing (no graph, no vendored code, no helpers shared with
// src/train-step.js), so a mistake in the step graph's optimizer is not
// repeated here by construction. The constants are restated from
// results/m3-criteria.json, not imported.

const BETA1 = 0.9;
const BETA2 = 0.99;
const EPS = 1e-8;
const CLIP = 1.0;
const CLIP_EPS = 1e-12;

/** The float32 spacing at |x|: 2^(floor(log2|x|) - 23), or 2^-149 at 0 (results/m3-amendment-2026-12-02-1.json, A1). */
export function float32Spacing(x) {
  const a = Math.abs(x);
  if (a === 0) return 2 ** -149;
  return Math.max(2 ** -149, 2 ** (Math.floor(Math.log2(a)) - 23));
}

/**
 * Amendment 1, A1: the parameter update recomputed from the GPU's own moments
 * and beta powers after the step. params: name -> parameters before the step;
 * m, v: name -> moments after the step; b1pow, b2pow: beta powers after the
 * step. Returns { params: name -> p - delta, delta: name -> delta }.
 */
export function referenceUpdateFromState(names, params, m, v, b1pow, b2pow, lr) {
  const bc1 = 1 - b1pow;
  const bc2 = 1 - b2pow;
  const out = { params: {}, delta: {} };
  for (const n of names) {
    const p = params[n], M = m[n], W = v[n];
    const P = new Float64Array(p.length), D = new Float64Array(p.length);
    for (let i = 0; i < p.length; i++) {
      D[i] = lr * ((M[i] / bc1) / (Math.sqrt(W[i] / bc2) + EPS));
      P[i] = p[i] - D[i];
    }
    out.params[n] = P; out.delta[n] = D;
  }
  return out;
}

/**
 * state: { params, m, v } (each name -> array), b1pow, b2pow; grads: name ->
 * array (before clipping); lr: number. Returns { norm, scale, b1pow, b2pow,
 * params, m, v } with Float64Arrays.
 */
export function referenceStep(names, state, grads, lr) {
  let sumSq = 0;
  for (const n of names) {
    const g = grads[n];
    for (let i = 0; i < g.length; i++) sumSq += g[i] * g[i];
  }
  const norm = Math.sqrt(sumSq);
  const scale = Math.min(1, CLIP / (norm + CLIP_EPS));
  const b1pow = state.b1pow * BETA1;
  const b2pow = state.b2pow * BETA2;
  const bc1 = 1 - b1pow;
  const bc2 = 1 - b2pow;
  const out = { norm, scale, b1pow, b2pow, params: {}, m: {}, v: {} };
  for (const n of names) {
    const g = grads[n], p = state.params[n], m = state.m[n], v = state.v[n];
    const P = new Float64Array(p.length), M = new Float64Array(p.length), W = new Float64Array(p.length);
    for (let i = 0; i < p.length; i++) {
      const gi = g[i] * scale;
      M[i] = BETA1 * m[i] + (1 - BETA1) * gi;
      W[i] = BETA2 * v[i] + (1 - BETA2) * gi * gi;
      P[i] = p[i] - (lr * (M[i] / bc1)) / (Math.sqrt(W[i] / bc2) + EPS);
    }
    out.params[n] = P; out.m[n] = M; out.v[n] = W;
  }
  return out;
}
