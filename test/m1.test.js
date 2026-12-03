// M1's recorded results: written against the criteria file as it stands, all
// passing, and the cheap parts recomputed here (the full checks take a while
// and are re-run with `node tools/m1.js`).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import * as ref from '../vendor/tensor-compiler-webgpu/src/m3b/model.js';
import { buildForward, paramCount } from '../src/model.js';
import { encodeText } from '../src/data.js';

const ROOT = new URL('..', import.meta.url).pathname;
const read = (p) => readFileSync(`${ROOT}${p}`);
const criteriaText = read('results/m1-criteria.json');
const criteria = JSON.parse(criteriaText);
const results = JSON.parse(read('results/m1.json'));
const data = JSON.parse(read('results/data.json'));

test('results/m1.json was written against the criteria file as it stands', () => {
  assert.equal(results.criteriaSha256, createHash('sha256').update(criteriaText).digest('hex'));
  assert.deepEqual(results.criteria.map((c) => c.id).sort(), criteria.criteria.map((c) => c.id).sort());
});

test('every M1 criterion passed, and every sabotage was caught', () => {
  for (const c of results.criteria) {
    assert.ok(c.pass, c.id);
    if (c.sabotage) assert.ok(c.sabotage.caught, `${c.id} sabotage`);
  }
  assert.ok(results.pass);
});

test('results/data.json matches the text', () => {
  const text = read(criteria.data.text);
  assert.equal(createHash('sha256').update(text).digest('hex'), data.sha256);
  const { vocab, ids, nTrain } = encodeText(text.toString('utf8'));
  assert.equal(data.vocabulary, vocab.length);
  assert.equal(data.characters, ids.length);
  assert.equal(data.trainCharacters, nTrain);
});

test('at milestone 3b\'s config the graph is milestone 3b\'s, node for node', () => {
  const V = data.vocabulary;
  assert.equal(JSON.stringify(buildForward(V, 2, criteria.configs.m3b).graph.toJSON()),
    JSON.stringify(ref.buildForward(V, 2).graph.toJSON()));
  assert.equal(paramCount(V, criteria.configs.m3b), ref.paramCount(V));
});

test('the recorded parameter count is the full config\'s', () => {
  const c4 = results.criteria.find((c) => c.id === 'C4-parameter-count');
  assert.equal(c4.measured.parameters, paramCount(data.vocabulary, criteria.configs.full));
});
