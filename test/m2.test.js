// M2: the criteria file is the locked one, the recorded results were written
// against it, and the planner and verifier are rechecked here on the small
// graph (the GPU checks are re-run with tools/m2-gpu.js).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { encodeText } from '../src/data.js';
import { buildM2Graph } from '../src/step.js';
import { plan, lowerBoundBytes, unplannedBytes } from '../src/plan.js';
import { verifyPlan } from '../src/verify-plan.js';
import { duplicateKeys } from '../tools/json-dupkeys.js';

const LOCKED = '783abd0693020cf1216ebe46b0b105adb80d50b15056d623d13edbad0f07edc1';
const ROOT = new URL('..', import.meta.url).pathname;
const read = (p) => readFileSync(`${ROOT}${p}`);
const json = (p) => JSON.parse(read(p));

test('the M2 criteria file is the locked one, with no duplicate keys', () => {
  const text = read('results/m2-criteria.json');
  assert.equal(createHash('sha256').update(text).digest('hex'), LOCKED);
  assert.deepEqual(duplicateKeys(text.toString('utf8')), []);
});

test('the M2 results were written against the locked criteria', () => {
  assert.equal(json('results/m2-cpu.json').criteriaSha256, LOCKED);
  assert.equal(json('results/m2.json').criteriaSha256, LOCKED);
});

test('the GPU run was on a hardware adapter and finished', () => {
  const a = json('results/m2-adapter.json');
  assert.equal(a.isFallbackAdapter, false);
  const g = json('results/m2-gpu.json');
  assert.equal(g.done, true);
  assert.equal(g.error, undefined);
});

test('the small graph\'s plan verifies, and both sabotaged plans fail', () => {
  const configs = json('results/m1-criteria.json').configs;
  const { vocab, ids } = encodeText(read('vendor/tensor-compiler-webgpu/data/alice/alice.txt').toString('utf8'));
  const g = buildM2Graph('small', configs, vocab.length, ids);
  const p = plan(g.graph, g.lowered, g.pinned);
  assert.equal(verifyPlan(g.graph, g.lowered, g.pinned, p).violations, 0);
  for (const s of ['free-early', 'output-in-input']) {
    assert.ok(verifyPlan(g.graph, g.lowered, g.pinned, plan(g.graph, g.lowered, g.pinned, { sabotage: s })).violations > 0, s);
  }
  const rec = json('results/m2-cpu.json').c1.graphs.small;
  assert.equal(rec.plannedBytes, p.bytes);
  assert.equal(rec.lowerBound, lowerBoundBytes(g.graph, g.lowered, g.pinned));
  assert.equal(rec.unplannedBytes, unplannedBytes(g.graph));
});

test('results/m2.json records an outcome for every criterion', () => {
  const r = json('results/m2.json');
  const ids = json('results/m2-criteria.json').criteria.map((c) => c.id).sort();
  assert.deepEqual(r.criteria.map((c) => c.id).sort(), ids);
  for (const c of r.criteria) assert.ok(['pass', 'fail', 'partial', 'unjudgeable'].includes(c.outcome), c.id);
});
