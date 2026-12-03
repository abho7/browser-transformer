// The vendored compiler is exactly the pinned commit's files: every file
// listed is present with the SHA-256 recorded in vendor/MANIFEST.json, and
// nothing else is in vendor/tensor-compiler-webgpu/.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, readdirSync } from 'node:fs';
import { join, relative } from 'node:path';
import { FILES, COMMIT } from '../tools/vendor.js';

const ROOT = new URL('..', import.meta.url).pathname;
const DEST = join(ROOT, 'vendor/tensor-compiler-webgpu');
const manifest = JSON.parse(readFileSync(join(ROOT, 'vendor/MANIFEST.json'), 'utf8'));

function walk(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) =>
    e.isDirectory() ? walk(join(dir, e.name)) : [relative(DEST, join(dir, e.name))]);
}

test('the manifest is for the pinned commit and lists exactly the vendored files', () => {
  assert.ok(manifest.commit.startsWith(COMMIT));
  assert.deepEqual(Object.keys(manifest.files).sort(), [...FILES].sort());
  assert.deepEqual(walk(DEST).sort(), [...FILES].sort());
});

test('every vendored file has the SHA-256 in the manifest', () => {
  for (const path of FILES) {
    const h = createHash('sha256').update(readFileSync(join(DEST, path))).digest('hex');
    assert.equal(h, manifest.files[path], path);
  }
});

test('the Alice text has the checksum milestone 3b recorded', () => {
  assert.equal(manifest.files['data/alice/alice.txt'],
    'e3917589f48b4e9f4b731a6b7e127cf9ddd6e1b3819c78be02a2702ee73bfdb1');
});
