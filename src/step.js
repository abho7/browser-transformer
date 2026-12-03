// The gradient graph M2 runs: the loss and its gradient with respect to every
// parameter (forward and backward, no optimizer), with its inputs. Shared by
// Node (CPU checks) and the browser (GPU checks).

import { grad } from '../vendor/tensor-compiler-webgpu/src/autodiff.js';
import { lower } from '../vendor/tensor-compiler-webgpu/src/gpu/lower.js';
import { buildForward, initParams, paramSpec } from './model.js';
import { windows, encodeBatch } from './data.js';

/** M2's graphs (results/m2-criteria.json): config name, batch, window offsets. */
export const M2_GRAPHS = {
  small: { config: 'm3b', B: 2, offsets: [0, 1000] },
  full4: { config: 'full', B: 4, offsets: [0, 1000, 2000, 3000] },
  full16: { config: 'full', B: 16, offsets: Array.from({ length: 16 }, (_, i) => i * 1000) },
};
export const M2_SEED = 1;

/**
 * Build graph `name`. `configs` is results/m1-criteria.json's configs; `ids`
 * the text as token ids. Returns { graph, lowered, outputs, pinned, inputs }:
 * outputs maps 'loss', 'logits' and 'grad:<param>' to node ids; pinned holds
 * the inputs, constants and outputs.
 */
export function buildM2Graph(name, configs, V, ids) {
  const spec = M2_GRAPHS[name];
  const cfg = configs[spec.config];
  const f = buildForward(V, spec.B, cfg);
  const names = paramSpec(V, cfg).map(([n]) => n);
  const G = grad(f.graph, [f.loss], names.map((n) => f.ids[n]));
  const graph = G.graph;
  const outputs = { loss: f.loss, logits: f.logits };
  names.forEach((n, i) => { outputs[`grad:${n}`] = G.grads[i]; });
  const pinned = new Set([
    ...graph.nodes.filter((n) => n.op === 'input' || n.op === 'const').map((n) => n.id),
    ...Object.values(outputs),
  ]);
  const { x, y } = encodeBatch(windows(ids, spec.offsets, cfg.T), V, cfg.T);
  const inputs = { ...initParams(V, M2_SEED, cfg), x, y, [G.cotangents[0]]: [1] };
  return { graph, lowered: lower(graph, { matmul: 'tiled' }), outputs, pinned, inputs };
}
