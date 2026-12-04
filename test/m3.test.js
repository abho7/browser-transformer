// M3 up to the selection: the criteria and amendment are the locked ones, the
// results were written against them, the selection follows its rule, the
// committed checkpoint is the selected one, and the README's M3 figures are
// exactly the ones generated from the results.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, existsSync } from 'node:fs';
import { duplicateKeys } from '../tools/json-dupkeys.js';
import { m3ReadmeBlock, m3TestBlock, m3Limitations } from '../tools/readme-m3.js';

const CRITERIA = 'c4299c5b561dcbe580c72c794a95120721e9cdad7aa5e2781eafd8422bbe574a';
const AMENDMENT_1 = 'aaa3d4a08b6aab2ba6b5645709c3b3b06b2b7ea9511e61278dbb55cf0148dc3c';
const ROOT = new URL('..', import.meta.url).pathname;
const read = (p) => readFileSync(`${ROOT}${p}`);
const json = (p) => JSON.parse(read(p));
const sha = (b) => createHash('sha256').update(b).digest('hex');

test('the M3 criteria and amendment 1 are the locked files, with no duplicate keys', () => {
  assert.equal(sha(read('results/m3-criteria.json')), CRITERIA);
  assert.equal(sha(read('results/m3-amendment-2026-12-02-1.json')), AMENDMENT_1);
  for (const f of ['results/m3-criteria.json', 'results/m3-amendment-2026-12-02-1.json']) assert.deepEqual(duplicateKeys(read(f).toString('utf8')), [], f);
});

test('the M3 results were written against them', () => {
  assert.equal(json('results/m3-cpu.json').criteriaSha256, CRITERIA);
  const checks = json('results/m3-checks.json');
  assert.equal(checks.criteriaSha256, CRITERIA);
  assert.deepEqual(checks.amendments.map((a) => a.sha256), [AMENDMENT_1]);
  assert.equal(json('results/m3-selection.json').criteriaSha256, CRITERIA);
  assert.equal(json('results/m3-d4-amendment-1.json').amendment, 'results/m3-amendment-2026-12-02-1.json');
});

test('D4 is recorded as failed under the original criteria, the failed run is kept, and every check the selection needs passed', () => {
  const o = json('results/m3-checks.json').outcomes;
  assert.equal(o.D4.outcome, 'fail');
  assert.ok(existsSync(`${ROOT}results/m3-d4.json`));
  for (const k of ['D1', 'D2', 'D3', 'D4-amendment-1', 'D5', 'D6']) assert.ok(o[k].outcome.startsWith('pass'), k);
});

test('the selection is the lowest validation loss over all runs and steps, ties to the earlier step, made before the test slice was evaluated', () => {
  const tr = json('results/m3-train.json');
  const s = json('results/m3-selection.json');
  assert.equal(tr.runs.length, 3);
  assert.deepEqual(tr.runs.map((r) => r.peak), [5e-4, 1e-3, 2e-3]);
  let best = null;
  for (const r of tr.runs) {
    assert.equal(r.loss.length, 4000);
    assert.deepEqual(r.validation.map((v) => v.step), Array.from({ length: 16 }, (_, i) => 250 * (i + 1)));
    for (const v of r.validation) if (!best || v.loss < best.loss || (v.loss === best.loss && v.step < best.step)) best = { peak: r.peak, step: v.step, loss: v.loss };
  }
  assert.deepEqual({ peak: s.selected.peak, step: s.selected.step, loss: s.selected.validationLoss }, best);
  assert.equal(s.testSliceEvaluated, false);
  assert.ok(s.d3a.every((r) => r.differingSteps === 0 && r.steps === 4000));
  assert.ok(s.d1drawn.ok);
});

test('the committed checkpoint is the selected one', () => {
  const c = json('results/m3-selection.json').selected.checkpoint;
  const bytes = read(c.file);
  assert.equal(bytes.length, c.float32Count * 4);
  assert.equal(sha(bytes), c.sha256);
});

const SELECTION_COMMIT = 'bbb8a72bd9851bdc776a31ee5adb35b998197de1';

test('the test evaluation was written against the locked criteria, the amendment and the committed selection', () => {
  const t = json('results/m3-test.json');
  assert.equal(t.criteriaSha256, CRITERIA);
  assert.deepEqual(t.amendments.map((a) => a.sha256), [AMENDMENT_1]);
  assert.equal(t.selection.commit, SELECTION_COMMIT);
  assert.equal(t.selection.sha256, sha(read('results/m3-selection.json')));
  assert.equal(t.outcomes['D1-test-part'].selectionCommit, SELECTION_COMMIT);
  assert.deepEqual(duplicateKeys(read('results/m3-test.json').toString('utf8')), []);
  const g = json('results/m3-test-gpu.json');
  assert.equal(g.done, true);
  assert.equal(g.checkpoint.sha256, json('results/m3-selection.json').selected.checkpoint.sha256);
  assert.equal(t.reported.lossesOfSelectedCheckpoint.test, g.test.loss);
});

test('the README\'s M3 figures are exactly the ones generated from the results files', () => {
  const readme = read('README.md').toString('utf8');
  assert.ok(readme.includes(m3TestBlock()), 'test block');
  assert.ok(readme.includes(m3ReadmeBlock()), 'validation table');
  assert.ok(readme.includes(m3Limitations()), 'limitations');
  assert.ok(readme.indexOf(m3TestBlock()) < readme.indexOf(m3ReadmeBlock()), 'the test loss leads');
});
