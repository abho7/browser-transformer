// C4: every kernel launch of a graph judged on its own (browser only).
//
// The float64 interpreter's kernels evaluate the whole graph in order. For
// each launch, its operands' reference values are rounded to float32; the
// vendored referenceWithBounds gives that one op's float64 result and its
// per-element bound E from those operands; the GPU runs that launch alone on
// the same operands; an element passes when |gpu - ref| <= S * E (S = 2, the
// compiler's budget). Values are dropped after their last use, so the whole
// graph's float64 values are never held at once.

import { Graph } from '../vendor/tensor-compiler-webgpu/src/ir/graph.js';
import { KERNELS } from '../vendor/tensor-compiler-webgpu/src/interp.js';
import { lower } from '../vendor/tensor-compiler-webgpu/src/gpu/lower.js';
import { referenceWithBounds, unjudgeable, S } from '../vendor/tensor-compiler-webgpu/src/gpu/bounds.js';
import { liveness } from './plan.js';

/** The exp kernel's sabotage: exp(x) * (1 + 2^-10). */
export const sabotageExp = (code) => {
  const out = code.replace('OUT[i] = exp(A[i]);', 'OUT[i] = exp(A[i]) * (1.0 + 1.0 / 1024.0);');
  if (out === code) throw new Error('exp sabotage did not apply');
  return out;
};

function score(gpu, ref, bound) {
  let over = 0, worst = 0, first = null;
  for (let i = 0; i < ref.length; i++) {
    const d = Math.abs(gpu[i] - ref[i]);
    const ratio = d === 0 ? 0 : (Number.isNaN(d) ? Infinity : d / (S * bound[i]));
    if (ratio > 1) { over++; if (!first) first = { index: i, gpu: gpu[i], ref: ref[i], bound: bound[i], ratio }; }
    if (ratio > worst) worst = ratio;
  }
  return { over, worst, first };
}

/** Judge every launch of `g` ({ graph, lowered, inputs }) with `runner` (a vendored GpuRunner). */
export async function nodeLocal(runner, g, { onProgress } = {}) {
  const { graph, lowered, inputs } = g;
  const { last } = liveness(graph, lowered);
  const launchOf = new Int32Array(graph.nodes.length).fill(-1);
  lowered.launches.forEach((l, i) => { launchOf[l.node] = i; });
  const values = new Array(graph.nodes.length);
  const out = { launches: lowered.launches.length, judged: 0, elements: 0, overBudget: 0, unjudgeable: 0, worst: 0, first: null, byKind: {} };
  const sab = { expLaunches: 0, elements: 0, overBudget: 0, worst: 0 };

  for (const node of graph.nodes) {
    if (node.op === 'input') { values[node.id] = Float64Array.from(inputs[node.attrs.name]); continue; }
    if (node.op === 'const') { values[node.id] = KERNELS.const(node, [], graph); continue; }
    const i = launchOf[node.id];
    const launch = lowered.launches[i];

    // The one-op graph on float32-rounded operands.
    const mini = new Graph();
    const raw = {};
    const ins = node.inputs.map((id, k) => {
      raw[`a${k}`] = Float64Array.from(values[id], Math.fround);
      return mini.input(`a${k}`, graph.nodes[id].shape);
    });
    const outId = mini.emit(node.op, ins, node.attrs);
    const ref = referenceWithBounds(mini, raw);
    const lowMini = lower(mini, { matmul: 'tiled' });
    const gpu = await runner.run(mini, lowMini, ref.inputs);
    const s = score(gpu.values[outId], ref.values[outId], ref.bounds[outId]);
    const u = unjudgeable([ref.values[outId]], [ref.bounds[outId]]);
    out.judged++;
    out.elements += ref.values[outId].length;
    out.overBudget += s.over;
    out.unjudgeable += u;
    if (s.worst > out.worst) out.worst = s.worst;
    if (s.first && !out.first) out.first = { launch: i, node: node.id, op: node.op, kind: launch.kind, ...s.first };
    const k = (out.byKind[launch.kind] ??= { launches: 0, elements: 0, overBudget: 0, unjudgeable: 0, worst: 0 });
    k.launches++; k.elements += ref.values[outId].length; k.overBudget += s.over; k.unjudgeable += u; k.worst = Math.max(k.worst, s.worst);

    if (launch.kind === 'exp') {
      lowMini.launches[0].code = sabotageExp(lowMini.launches[0].code);
      const bad = await runner.run(mini, lowMini, ref.inputs);
      const t = score(bad.values[outId], ref.values[outId], ref.bounds[outId]);
      sab.expLaunches++; sab.elements += ref.values[outId].length; sab.overBudget += t.over; sab.worst = Math.max(sab.worst, t.worst);
    }

    // The reference value itself, from the unrounded float64 operands.
    values[node.id] = KERNELS[node.op](node, node.inputs.map((id) => values[id]), graph);
    for (const id of new Set(node.inputs)) if (last[id] <= i) values[id] = undefined;
    if (onProgress && out.judged % 50 === 0) await onProgress(out.judged, out.launches);
  }
  return { ...out, sabotage: sab };
}
