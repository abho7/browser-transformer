// Checks a buffer plan without trusting the planner: it replays the launches
// in order and tracks which node occupies each buffer. A release empties a
// buffer (the check runs fill it with NaN), and a launch's output takes over
// its buffer. Uses only the plan's buffer assignment and release lists, not
// the planner's liveness.
//
// Violations (results/m2-criteria.json, C1):
//  a  a launch reads a node that is no longer its buffer's occupant
//  b  a launch's output buffer is one of its input buffers
//  c  a pinned node shares its buffer with any other node
//  d  a buffer is smaller than a node placed in it
//  e  a pinned node is read, or read back at the end, after being overwritten

import { nodeBytes } from './plan.js';

export function verifyPlan(graph, lowered, pinned, p) {
  const violations = [];
  const add = (kind, detail) => violations.push({ kind, ...detail });
  const occupant = new Array(p.slots.length).fill(null);

  const users = new Map();
  graph.nodes.forEach((node) => {
    const s = p.slotOf[node.id];
    if (s < 0) return;
    if (!users.has(s)) users.set(s, []);
    users.get(s).push(node.id);
    if (nodeBytes(node.shape) > p.slots[s].bytes) add('d', { node: node.id, slot: s });
  });
  for (const [s, ids] of users) if (ids.length > 1 && ids.some((id) => pinned.has(id))) add('c', { slot: s, nodes: ids });

  graph.nodes.forEach((node) => {
    if (node.op === 'input' || node.op === 'const') {
      const s = p.slotOf[node.id];
      if (s < 0) add('a', { node: node.id, missing: true }); else occupant[s] = node.id;
    }
  });

  lowered.launches.forEach((l, i) => {
    for (const s of p.releasesBefore[i] ?? []) occupant[s] = null;
    for (const id of l.inputs) {
      const s = p.slotOf[id];
      if (s < 0 || occupant[s] !== id) add(pinned.has(id) ? 'e' : 'a', { launch: i, node: id, slot: s });
    }
    const out = p.slotOf[l.node];
    if (out < 0) add('a', { launch: i, node: l.node, missing: true });
    else {
      if (l.inputs.some((id) => p.slotOf[id] === out)) add('b', { launch: i, node: l.node, slot: out });
      occupant[out] = l.node;
    }
    for (const s of p.releasesAfter[i] ?? []) occupant[s] = null;
  });

  for (const id of pinned) if (occupant[p.slotOf[id]] !== id) add('e', { node: id, atEnd: true });

  const counts = { a: 0, b: 0, c: 0, d: 0, e: 0 };
  for (const v of violations) counts[v.kind]++;
  return { violations: violations.length, counts, first: violations.slice(0, 5) };
}
