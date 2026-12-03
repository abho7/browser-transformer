// The buffer planner: which GPU buffer each graph node lives in.
//
// Pinned nodes (inputs, constants, and the outputs read back) get a buffer of
// their own. Every other node gets a pooled buffer when its launch writes it
// and gives it back after the last launch that reads it. Launches run in
// order, so a buffer given back after launch i can serve launch i + 1.
//
// Allocation is best fit: the smallest free buffer big enough; else the
// largest free buffer, grown (buffers are created once, at their final size,
// before the run); else a new buffer. A launch never gets one of its own
// inputs' buffers (WebGPU forbids binding one buffer as both read and write).
// Kernels take their element count from their parameters, so a buffer larger
// than its tensor is safe.
//
// The plan records each release, because the check runs fill a released
// buffer with NaN. src/verify-plan.js checks a plan independently.

import { size } from '../vendor/tensor-compiler-webgpu/src/ir/shapes.js';

/** Bytes of one node's buffer: max(1, elements) * 4, as the vendored runtime allocates. */
export const nodeBytes = (shape) => Math.max(1, size(shape)) * 4;

/** Per node: the launch that writes it (-1 for inputs and constants) and the last launch that reads it (-1 if none). */
export function liveness(graph, lowered) {
  const def = new Int32Array(graph.nodes.length).fill(-1);
  const last = new Int32Array(graph.nodes.length).fill(-1);
  lowered.launches.forEach((l, i) => {
    def[l.node] = i;
    for (const id of l.inputs) last[id] = i;
  });
  return { def, last };
}

/** What one buffer per node needs, from the node shapes alone. */
export const unplannedBytes = (graph) => graph.nodes.reduce((s, n) => s + nodeBytes(n.shape), 0);

/** The largest total size of values live at once: pinned values, plus each pooled value from its launch to its last read. */
export function lowerBoundBytes(graph, lowered, pinned) {
  const { last } = liveness(graph, lowered);
  let live = 0;
  for (const id of pinned) live += nodeBytes(graph.nodes[id].shape);
  let peak = live;
  lowered.launches.forEach((l, i) => {
    if (!pinned.has(l.node)) live += nodeBytes(graph.nodes[l.node].shape);
    peak = Math.max(peak, live);
    if (!pinned.has(l.node) && last[l.node] < i) live -= nodeBytes(graph.nodes[l.node].shape); // never read
    for (const id of new Set(l.inputs)) if (last[id] === i && !pinned.has(id)) live -= nodeBytes(graph.nodes[id].shape);
  });
  return peak;
}

export const PLAN_SABOTAGE = ['free-early', 'output-in-input'];

/**
 * Plan buffers for `lowered`. `pinned` is a Set of node ids. Returns
 * { slotOf, slots, releasesBefore, releasesAfter, bytes }: the buffer of each
 * node (-1 if it has none), each buffer's size and whether it is pinned, the
 * buffers released before and after each launch, and the total bytes.
 *
 * sabotage 'free-early': every value released one launch before its last read.
 * sabotage 'output-in-input': values whose last read is launch i are released
 * before launch i, and a launch may be given one of its inputs' buffers.
 */
export function plan(graph, lowered, pinned, { sabotage } = {}) {
  if (sabotage && !PLAN_SABOTAGE.includes(sabotage)) throw new Error(`unknown sabotage ${sabotage}`);
  const L = lowered.launches;
  const { last } = liveness(graph, lowered);
  const slotOf = new Int32Array(graph.nodes.length).fill(-1);
  const slots = [];
  for (const node of graph.nodes) {
    if (pinned.has(node.id)) { slotOf[node.id] = slots.length; slots.push({ bytes: nodeBytes(node.shape), pinned: true }); }
  }

  // When each pooled value is released: after its last read (after its own launch if never read).
  const releaseAt = L.map(() => []);
  L.forEach((l, i) => {
    if (pinned.has(l.node)) return;
    let r = last[l.node] >= 0 ? last[l.node] : i;
    if (sabotage === 'free-early' && last[l.node] >= 0) r = Math.max(i, r - 1);
    releaseAt[r].push(l.node);
  });

  const free = [];
  const releasesBefore = L.map(() => []);
  const releasesAfter = L.map(() => []);
  const release = (list, i, node) => { const s = slotOf[node]; free.push(s); list[i].push(s); };

  // A value that is never read has no read to release it before; it is released after its own launch.
  const early = (node) => sabotage === 'output-in-input' && last[node] >= 0;
  L.forEach((l, i) => {
    for (const node of releaseAt[i]) if (early(node)) release(releasesBefore, i, node);
    if (!pinned.has(l.node)) {
      const need = nodeBytes(graph.nodes[l.node].shape);
      const own = new Set(l.inputs.map((id) => slotOf[id]));
      const candidates = free.filter((s) => sabotage === 'output-in-input' || !own.has(s));
      let pick = -1;
      for (const s of candidates) if (slots[s].bytes >= need && (pick < 0 || slots[s].bytes < slots[pick].bytes)) pick = s;
      if (pick < 0) {
        for (const s of candidates) if (pick < 0 || slots[s].bytes > slots[pick].bytes) pick = s;
        if (pick >= 0) slots[pick].bytes = need; // grow the largest free buffer
      }
      if (pick < 0) { pick = slots.length; slots.push({ bytes: need, pinned: false }); } else free.splice(free.indexOf(pick), 1);
      slotOf[l.node] = pick;
    }
    for (const node of releaseAt[i]) if (!early(node)) release(releasesAfter, i, node);
  });
  return { slotOf, slots, releasesBefore, releasesAfter, bytes: slots.reduce((s, b) => s + b.bytes, 0) };
}
