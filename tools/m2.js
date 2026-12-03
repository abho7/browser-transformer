// M2: the CPU checks (C1, C2) and the verdicts.
//
//   node tools/m2.js cpu       C1 and C2, written to results/m2-cpu.json
//   node tools/m2.js combine   applies results/m2-criteria.json's thresholds to
//                              m2-cpu.json, m2-gpu.json and m2-adapter.json,
//                              writes results/m2.json
//
// Refuses to run unless results/m2-criteria.json has the SHA-256 it was locked with.

import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { KERNELS } from '../vendor/tensor-compiler-webgpu/src/interp.js';
import { emulateLaunch } from '../vendor/tensor-compiler-webgpu/src/gpu/emulate.js';
import { size } from '../vendor/tensor-compiler-webgpu/src/ir/shapes.js';
import { encodeText } from '../src/data.js';
import { buildM2Graph } from '../src/step.js';
import { plan, unplannedBytes, lowerBoundBytes } from '../src/plan.js';
import { verifyPlan } from '../src/verify-plan.js';

export const LOCKED_SHA256 = '783abd0693020cf1216ebe46b0b105adb80d50b15056d623d13edbad0f07edc1';

const ROOT = new URL('..', import.meta.url).pathname;
const read = (p) => readFileSync(`${ROOT}${p}`);
const sha256 = (b) => createHash('sha256').update(b).digest('hex');
const criteriaText = read('results/m2-criteria.json');
if (sha256(criteriaText) !== LOCKED_SHA256) throw new Error('results/m2-criteria.json differs from the locked version');
const criteria = JSON.parse(criteriaText);
const crit = Object.fromEntries(criteria.criteria.map((c) => [c.id, c]));
const write = (name, obj) => writeFileSync(`${ROOT}results/${name}`, JSON.stringify(obj, null, 2) + '\n');

function setup() {
  const configs = JSON.parse(read('results/m1-criteria.json')).configs;
  const { vocab, ids } = encodeText(read('vendor/tensor-compiler-webgpu/data/alice/alice.txt').toString('utf8'));
  return { configs, V: vocab.length, ids };
}

/** Emulate graph `g` launch by launch; with plan `p`, nodes share the planned buffers and released ones are filled with NaN. */
function emulateRun(g, p) {
  const { graph, lowered, inputs, outputs } = g;
  const len = graph.nodes.map((n) => Math.max(1, size(n.shape)));
  const mem = p ? p.slots.map((s) => new Float32Array(s.bytes / 4)) : len.map((n) => new Float32Array(n));
  const view = (id) => mem[p ? p.slotOf[id] : id].subarray(0, len[id]);
  for (const node of graph.nodes) {
    if (node.op === 'input') view(node.id).set(inputs[node.attrs.name]);
    else if (node.op === 'const') view(node.id).set(KERNELS.const(node, [], graph));
  }
  const poison = (list) => { for (const s of list) mem[s].fill(NaN); };
  lowered.launches.forEach((l, i) => {
    if (p) poison(p.releasesBefore[i]);
    const r = emulateLaunch(l, len[l.node], (id) => view(id));
    view(l.node).set(r.out);
    if (p) poison(p.releasesAfter[i]);
  });
  return Object.fromEntries(Object.entries(outputs).map(([k, id]) => [k, Float32Array.from(view(id))]));
}

function differingBits(a, b) {
  let differing = 0, compared = 0;
  for (const k of Object.keys(a)) {
    const x = new Uint32Array(a[k].buffer), y = new Uint32Array(b[k].buffer);
    for (let i = 0; i < x.length; i++) { compared++; if (x[i] !== y[i]) differing++; }
  }
  return { differing, compared };
}

function cpu() {
  const { configs, V, ids } = setup();
  const c1 = { graphs: {} };
  let c2;
  for (const name of ['small', 'full4', 'full16']) {
    const g = buildM2Graph(name, configs, V, ids);
    const real = plan(g.graph, g.lowered, g.pinned);
    const entry = {
      nodes: g.graph.nodes.length, launches: g.lowered.launches.length, pinned: g.pinned.size, buffers: real.slots.length,
      plannedBytes: real.bytes, unplannedBytes: unplannedBytes(g.graph), lowerBound: lowerBoundBytes(g.graph, g.lowered, g.pinned),
      real: verifyPlan(g.graph, g.lowered, g.pinned, real),
      sabotage: Object.fromEntries(['free-early', 'output-in-input'].map((s) => [s, verifyPlan(g.graph, g.lowered, g.pinned, plan(g.graph, g.lowered, g.pinned, { sabotage: s }))])),
    };
    c1.graphs[name] = entry;
    console.log('C1', name, JSON.stringify({ violations: entry.real.violations, sabotage: Object.fromEntries(Object.entries(entry.sabotage).map(([k, v]) => [k, v.violations])) }));
    if (name === 'small') {
      const unplanned = emulateRun(g, null);
      const planned = emulateRun(g, real);
      const early = emulateRun(g, plan(g.graph, g.lowered, g.pinned, { sabotage: 'free-early' }));
      c2 = { graph: name, plannedVsUnplanned: differingBits(planned, unplanned), sabotage: differingBits(early, unplanned), loss: unplanned.loss[0] };
      console.log('C2', JSON.stringify(c2));
    }
  }
  write('m2-cpu.json', { criteriaSha256: LOCKED_SHA256, node: process.version, c1, c2 });
}

function combine() {
  const cpuR = JSON.parse(read('results/m2-cpu.json'));
  const gpu = JSON.parse(read('results/m2-gpu.json'));
  const adapter = JSON.parse(read('results/m2-adapter.json'));
  if (cpuR.criteriaSha256 !== LOCKED_SHA256) throw new Error('m2-cpu.json was written against another criteria file');
  if (!gpu.done || gpu.error) throw new Error(`m2-gpu.json is incomplete: ${gpu.error ?? 'not done'}`);
  const out = [];

  {
    const c = crit['C1-planner-verifier'];
    const g = cpuR.c1.graphs;
    const pass = c.graphs.every((n) => g[n].real.violations <= c.threshold.violations);
    const caught = c.graphs.every((n) => Object.values(g[n].sabotage).every((s) => s.violations >= 1));
    out.push({ id: c.id, outcome: pass && caught ? 'pass' : 'fail', violations: Object.fromEntries(c.graphs.map((n) => [n, g[n].real.violations])),
      sabotageViolations: Object.fromEntries(c.graphs.map((n) => [n, Object.fromEntries(Object.entries(g[n].sabotage).map(([k, v]) => [k, v.violations]))])), sabotageCaught: caught });
  }
  {
    const c = crit['C2-planner-emulated'];
    const r = cpuR.c2;
    const pass = r.plannedVsUnplanned.differing <= c.threshold.differing_float32_bit_patterns;
    const caught = r.sabotage.differing >= 1;
    out.push({ id: c.id, outcome: pass && caught ? 'pass' : 'fail', differing: r.plannedVsUnplanned.differing, compared: r.plannedVsUnplanned.compared, sabotageDiffering: r.sabotage.differing, sabotageCaught: caught });
  }
  {
    const c = crit['C3-planner-gpu-bitwise'];
    const per = {};
    let outcome = 'pass';
    for (const n of c.threshold.graphs_compared) {
      const e = gpu.c3.graphs[n];
      if (!e) { per[n] = 'missing'; outcome = 'fail'; continue; }
      if (e.unplannedA.status !== 'ok' || e.unplannedB.status !== 'ok') {
        per[n] = { status: 'did not fit', errors: [e.unplannedA.error, e.unplannedB.error].filter(Boolean), planned: e.planned.status };
        if (outcome === 'pass') outcome = 'partial';
        continue;
      }
      if (e.planned.status !== 'ok') { per[n] = { status: `planned run: ${e.planned.status}`, error: e.planned.error }; outcome = 'fail'; continue; }
      const controlOk = e.control.differing <= c.threshold.control_differing;
      const ok = e.plannedVsUnplanned.differing <= c.threshold.differing_float32_bit_patterns;
      per[n] = { controlDiffering: e.control.differing, plannedDiffering: e.plannedVsUnplanned.differing, compared: e.plannedVsUnplanned.compared };
      if (!controlOk) { if (outcome !== 'fail') outcome = 'unjudgeable'; } else if (!ok) outcome = 'fail';
    }
    const caught = gpu.c3.sabotage?.status === 'ok' && gpu.c3.sabotage.differing >= 1;
    if (!caught && outcome === 'pass') outcome = 'fail';
    out.push({ id: c.id, outcome, graphs: per, sabotageDiffering: gpu.c3.sabotage?.differing ?? null, sabotageCaught: caught });
  }
  {
    const c = crit['C4-node-local-full'];
    const r = gpu.c4;
    const pass = r.judged === r.launches && r.overBudget <= c.threshold.elements_over_budget && r.unjudgeable <= c.threshold.elements_unjudgeable;
    const caught = r.sabotage.overBudget >= 1;
    out.push({ id: c.id, outcome: pass && caught ? 'pass' : 'fail', launches: r.launches, judged: r.judged, elements: r.elements, overBudget: r.overBudget,
      unjudgeable: r.unjudgeable, worstRatio: r.worst, first: r.first, sabotage: r.sabotage, sabotageCaught: caught });
  }
  {
    const c = crit['C5-peak-memory'];
    const per = {};
    let pass = true;
    for (const n of c.graphs) {
      const m = gpu.c5[n];
      const cpuG = cpuR.c1.graphs[n];
      const unplannedRan = gpu.c3.graphs[n].unplannedA.status === 'ok';
      const predictedMatches = m.measuredPlannedNodePeak === m.plannedBytes && m.plannedBytes === cpuG.plannedBytes;
      const unplannedMatches = !unplannedRan || m.measuredUnplannedNodePeak === m.unplannedBytes;
      const overLower = m.plannedBytes / m.lowerBound;
      const overUnplanned = m.plannedBytes / m.unplannedBytes;
      per[n] = { plannedBytes: m.plannedBytes, measuredPlannedNodePeak: m.measuredPlannedNodePeak, lowerBound: m.lowerBound, unplannedBytes: m.unplannedBytes,
        measuredUnplannedNodePeak: unplannedRan ? m.measuredUnplannedNodePeak : 'did not fit', plannedOverLowerBound: overLower, plannedOverUnplanned: overUnplanned,
        predictedMatches, unplannedMatches };
      pass &&= predictedMatches && unplannedMatches && overLower <= c.threshold.plan_bytes_at_most_x_lower_bound;
      if (n === 'full16') pass &&= overUnplanned <= c.threshold.plan_bytes_at_most_x_unplanned_bytes_at_full16;
    }
    const s = gpu.c5.sabotage;
    const caught = s.measuredNodePeak !== s.plannedBytes;
    out.push({ id: c.id, outcome: pass && caught ? 'pass' : 'fail', graphs: per, sabotage: s, sabotageCaught: caught });
  }

  const outcomes = out.map((r) => r.outcome);
  write('m2.json', {
    milestone: 'M2', criteriaSha256: LOCKED_SHA256,
    adapter: { vendor: adapter.vendor, architecture: adapter.architecture, isFallbackAdapter: adapter.isFallbackAdapter, userAgent: adapter.userAgent },
    outcome: outcomes.every((o) => o === 'pass') ? 'pass' : outcomes.includes('fail') ? 'fail' : 'partial',
    criteria: out,
  });
  for (const r of out) console.log(r.id, r.outcome);
}

const mode = process.argv[2];
if (mode === 'cpu') cpu(); else if (mode === 'combine') combine(); else throw new Error('usage: node tools/m2.js cpu|combine');
