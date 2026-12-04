// The vendored float64 interpreter's kernels, run in graph order like its
// evaluate(), but dropping each value after its last use so a full-size
// training step fits in memory. Returns the values of the `keep` node ids.

import { KERNELS } from '../vendor/tensor-compiler-webgpu/src/interp.js';
import { size } from '../vendor/tensor-compiler-webgpu/src/ir/shapes.js';

export function evaluateKeeping(graph, inputs, keep) {
  const keepSet = new Set(keep);
  const last = new Int32Array(graph.nodes.length).fill(-1);
  for (const node of graph.nodes) for (const id of node.inputs) last[id] = node.id;
  const values = new Array(graph.nodes.length);
  for (const node of graph.nodes) {
    if (node.op === 'input') {
      const v = inputs[node.attrs.name];
      if (v === undefined) throw new Error(`no value for input '${node.attrs.name}'`);
      if (v.length !== size(node.shape)) {
        throw new Error(`input '${node.attrs.name}': expected ${size(node.shape)} numbers, got ${v.length}`);
      }
      values[node.id] = Float64Array.from(v);
    } else {
      values[node.id] = KERNELS[node.op](node, node.inputs.map((id) => values[id]), graph);
    }
    for (const id of new Set(node.inputs)) if (last[id] === node.id && !keepSet.has(id)) values[id] = undefined;
  }
  return Object.fromEntries([...keepSet].map((id) => [id, values[id]]));
}
