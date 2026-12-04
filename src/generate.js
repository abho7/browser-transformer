// Text generation for the app: the context window, choosing the next
// character (greedy or temperature sampling) and loading the committed
// checkpoint. results/m4-criteria.json fixes the rules; the sabotage options
// exist only for M4's checks.

import { paramSpec } from './model.js';

export const T_CONTEXT = 128;
export const FILLER = ' ';

/**
 * The model's input window for a token list and the row to read the next
 * character from. Up to 128 tokens: the tokens, then the filler; row n - 1.
 * Longer: the last 128 tokens; row 127.
 * sabotage 'row-n': read row n (min 127) instead of n - 1.
 * sabotage 'late-window': for more than 128 tokens, the last 127 plus one filler, row 126.
 */
export function contextWindow(tokens, fillerId, { sabotage } = {}) {
  const n = tokens.length;
  let window, row;
  if (n <= T_CONTEXT) {
    window = [...tokens, ...new Array(T_CONTEXT - n).fill(fillerId)];
    row = n - 1;
  } else if (sabotage === 'late-window') {
    window = [...tokens.slice(-(T_CONTEXT - 1)), fillerId];
    row = T_CONTEXT - 2;
  } else {
    window = tokens.slice(-T_CONTEXT);
    row = T_CONTEXT - 1;
  }
  if (sabotage === 'row-n') row = Math.min(row + 1, T_CONTEXT - 1);
  return { window, row };
}

export const argmax = (row) => { let b = 0; for (let i = 1; i < row.length; i++) if (row[i] > row[b]) b = i; return b; };

/**
 * The character for draw u in [0, 1) from softmax(logits / temperature), in float64.
 * sabotage 'no-softmax': exp(logits / temperature) without dividing by the sum.
 * sabotage 'temp-mul': logits * temperature instead of logits / temperature.
 */
export function sampleIndex(row, temperature, u, { sabotage } = {}) {
  const z = Array.from(row, (x) => (sabotage === 'temp-mul' ? x * temperature : x / temperature));
  const m = Math.max(...z);
  const w = z.map((x) => Math.exp(x - m));
  const total = sabotage === 'no-softmax' ? 1 : w.reduce((a, b) => a + b, 0);
  let c = 0;
  for (let i = 0; i < w.length; i++) { c += w[i] / total; if (u < c) return i; }
  return w.length - 1;
}

/** SHA-256 of bytes, hex (Web Crypto: browser and Node). */
export async function sha256Hex(bytes) {
  return [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map((b) => b.toString(16).padStart(2, '0')).join('');
}

/**
 * Parameters from checkpoint bytes, after checking their SHA-256 against the
 * expected one. Throws if it differs (sabotage 'skip-sha' skips the check).
 */
export async function loadCheckpoint(bytes, expectedSha256, V, cfg, { sabotage } = {}) {
  if (sabotage !== 'skip-sha') {
    const got = await sha256Hex(bytes);
    if (got !== expectedSha256) throw new Error(`checkpoint SHA-256 ${got} is not the committed ${expectedSha256}`);
  }
  const flat = new Float32Array(bytes.slice(0));
  const params = {};
  let o = 0;
  for (const [n, shape] of paramSpec(V, cfg)) { const k = shape.reduce((a, b) => a * b, 1); params[n] = flat.subarray(o, o + k); o += k; }
  if (o !== flat.length) throw new Error('checkpoint size does not match the model');
  return params;
}
