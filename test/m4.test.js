// M4: the criteria are the locked file, the results were written against it,
// every check passed and caught its deliberately broken version, the samples
// are the declared runs exactly as the page produced them, and the README's
// M4 section is exactly the text generated from the results.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { duplicateKeys } from '../tools/json-dupkeys.js';
import { m4ChecksBlock, m4SamplesBlock, m4Limitations, PROMPT_LABELS } from '../tools/readme-m4.js';

const CRITERIA = '4894016f4a308c8c083d0784a5b19bacc415b555290c20f82fe31db3bc88ad9a';
const ROOT = new URL('..', import.meta.url).pathname;
const read = (p) => readFileSync(`${ROOT}${p}`);
const json = (p) => JSON.parse(read(p));
const sha = (b) => createHash('sha256').update(b).digest('hex');

test('the M4 criteria are the locked file, with no duplicate keys', () => {
  assert.equal(sha(read('results/m4-criteria.json')), CRITERIA);
  for (const f of ['results/m4-criteria.json', 'results/m4.json']) assert.deepEqual(duplicateKeys(read(f).toString('utf8')), [], f);
});

test('the M4 results were written against the locked criteria, by a run that finished', () => {
  assert.equal(json('results/m4.json').criteriaSha256, CRITERIA);
  const app = json('results/m4-app.json');
  assert.equal(app.done, true);
  assert.equal(app.adapter.isFallbackAdapter, false);
});

test('every check E1 to E7 passed and caught its deliberately broken version', () => {
  const o = json('results/m4.json').outcomes;
  assert.deepEqual(Object.keys(o), ['E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7']);
  for (const [k, v] of Object.entries(o)) assert.equal(v.outcome, 'pass', k);
  for (const k of ['E1', 'E2', 'E3']) assert.ok(Object.values(o[k].sabotageCaught).every(Boolean), k);
  assert.ok(Object.values(o.E4.sabotageDifferingValues).every((n) => n > 0));
  assert.ok(Object.values(o.E5.sabotageMissingOrDiffering).every((n) => n > 0));
  assert.equal(o.E6.sabotageSkipShaAlteredLoads, true);
  assert.ok(o.E7.sabotageExternalRequests.length > 0);
});

test('the samples are the declared runs, exactly as the page produced them, from the declared prompts', () => {
  const c = json('results/m4-criteria.json').samples;
  const m = json('results/m4.json').samples;
  const app = json('results/m4-app.json');
  assert.deepEqual(Object.keys(m), c.runs.map((r) => r.id));
  for (const run of c.runs) {
    assert.equal(m[run.id].text, app.runs[run.id].text, run.id);
    assert.equal([...m[run.id].text].length, run.characters, run.id);
  }
  for (const [name, p] of Object.entries(c.prompts)) {
    assert.equal(sha(Buffer.from(app.prompts[name], 'utf8')), p.sha256, name);
    assert.equal([...app.prompts[name]].length, p.characters, name);
  }
  assert.deepEqual(Object.keys(PROMPT_LABELS), Object.keys(c.prompts));
  assert.ok(c.prompts.long300.source.includes('validation part') && PROMPT_LABELS.long300.startsWith('validation'));
});

test('the README\'s M4 section is exactly the text generated from the results files', () => {
  const readme = read('README.md').toString('utf8');
  assert.ok(readme.includes(m4ChecksBlock()), 'checks');
  assert.ok(readme.includes(m4SamplesBlock()), 'samples');
  assert.ok(readme.includes(m4Limitations()), 'limitations');
  assert.equal(readme.split('(illustrative, not selected)').length - 1, 4);
});
