// The GitHub Pages deployment: the criteria are the locked file, the local
// checks were run against them and passed, the files they served are the files
// git tracks now, the app files are the ones E1-E7 checked, and the README and
// index.html carry the generated live-demo and memory notes.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { duplicateKeys } from '../tools/json-dupkeys.js';
import { LOCKED_SHA256, APP_COMMIT } from '../tools/pages-check.js';
import { liveDemoBlock, trainingMegabytes } from '../tools/readme-summary.js';

const CRITERIA = 'ba6b21b5b15f1c9ce2f05b502a198b99011da2c0dd5edb2e32050a66f2002967';
const ROOT = new URL('..', import.meta.url).pathname;
const read = (p) => readFileSync(`${ROOT}${p}`);
const json = (p) => JSON.parse(read(p));
const sha = (b) => createHash('sha256').update(b).digest('hex');
const git = (...a) => execFileSync('git', a, { cwd: ROOT, maxBuffer: 1 << 28 });

test('the Pages criteria are the locked file, with no duplicate keys, and the check tool uses that hash', () => {
  assert.equal(sha(read('results/pages-criteria.json')), CRITERIA);
  assert.equal(LOCKED_SHA256, CRITERIA);
  for (const f of ['results/pages-criteria.json', 'results/pages.json']) assert.deepEqual(duplicateKeys(read(f).toString('utf8')), [], f);
});

test('P1-P4 were run against the locked criteria, passed, and caught their broken versions', () => {
  const r = json('results/pages.json');
  assert.equal(r.criteriaSha256, CRITERIA);
  assert.deepEqual(Object.keys(r.outcomes).sort(), ['P1', 'P2', 'P3', 'P4']);
  for (const [k, v] of Object.entries(r.outcomes)) {
    assert.equal(v.outcome, 'pass', k);
    assert.equal(v.sabotageCaught, true, k);
  }
  assert.equal(r.outcomes.P1.generated, json('results/m4.json').samples['greedy-short'].text);
});

test('the files the checks served are the files git tracks now', () => {
  const served = json('results/pages.json').servedFiles;
  const tracked = new Map(git('ls-files', '-s', '-z').toString('utf8').split('\0').filter(Boolean).map((l) => { const [m, p] = l.split('\t'); return [p, m.split(' ')[1]]; }));
  for (const [path, id] of Object.entries(served)) assert.equal(tracked.get(path), id, path);
  for (const path of tracked.keys()) if (!(path in served)) assert.ok(['results/pages.json', 'test/pages.test.js'].includes(path), `tracked but not served: ${path}`);
});

test('web/app.js and web/app.html are exactly the files E1-E7 checked', () => {
  for (const f of ['web/app.js', 'web/app.html']) assert.equal(sha(read(f)), sha(git('show', `${APP_COMMIT}:${f}`)), f);
});

test('the README and index.html carry the generated live-demo and memory notes', () => {
  assert.ok(read('README.md').toString('utf8').includes(liveDemoBlock()));
  assert.ok(read('index.html').toString('utf8').includes(`Training requests at least ${trainingMegabytes()} MB of GPU buffers at batch 16.`));
  assert.equal(trainingMegabytes(), Math.round(json('results/m2.json').criteria.find((c) => c.id === 'C5-peak-memory').graphs.full16.plannedBytes / 1e6));
});
