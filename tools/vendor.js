// Copies the listed files of tensor-compiler-webgpu at a pinned commit into
// vendor/tensor-compiler-webgpu/, byte for byte (read with `git show`, so the
// bytes are the commit's, not a working tree's), and writes vendor/MANIFEST.json
// with each file's SHA-256.
//
// usage: node tools/vendor.js <path to a clone of tensor-compiler-webgpu>
// With --check, writes nothing and fails if any vendored file or manifest hash
// differs from the commit.

import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

export const SOURCE = 'https://github.com/abho7/tensor-compiler-webgpu';
export const COMMIT = '3355a35';

export const FILES = [
  'LICENSE',
  // the compiler
  'src/ir/graph.js',
  'src/ir/shapes.js',
  'src/autodiff.js',
  'src/interp.js',
  'src/gpu/bounds.js',
  'src/gpu/codegen.js',
  'src/gpu/emulate.js',
  'src/gpu/lower.js',
  'src/gpu/runtime.js',
  'src/testing/rng.js',
  'src/testing/gradcheck.js',
  'src/testing/random-graph.js',
  // milestone 3b's model, the fixed point M1 is checked against
  'src/m3b/model.js',
  // the data
  'data/alice/alice.txt',
  // the compiler's own tests for the files above, and the goldens they read
  'test/ir.test.js',
  'test/interp.test.js',
  'test/autodiff.test.js',
  'test/gpu-bounds.test.js',
  'test/gpu-codegen.test.js',
  'golden/wgsl.json',
  'golden/wgsl-m3.json',
];

const ROOT = new URL('..', import.meta.url).pathname;
const DEST = join(ROOT, 'vendor/tensor-compiler-webgpu');
const MANIFEST = join(ROOT, 'vendor/MANIFEST.json');

const sha256 = (buf) => createHash('sha256').update(buf).digest('hex');

if (process.argv[1] === new URL(import.meta.url).pathname) {
  const clone = process.argv[2];
  const check = process.argv.includes('--check');
  if (!clone) throw new Error('usage: node tools/vendor.js <clone> [--check]');
  const full = execFileSync('git', ['-C', clone, 'rev-parse', `${COMMIT}^{commit}`]).toString().trim();
  const files = {};
  const bad = [];
  for (const path of FILES) {
    const bytes = execFileSync('git', ['-C', clone, 'show', `${full}:${path}`], { maxBuffer: 64 << 20 });
    files[path] = sha256(bytes);
    if (check) {
      let ours = null;
      try { ours = readFileSync(join(DEST, path)); } catch { /* missing */ }
      if (!ours || sha256(ours) !== files[path]) bad.push(path);
    } else {
      mkdirSync(dirname(join(DEST, path)), { recursive: true });
      writeFileSync(join(DEST, path), bytes);
    }
  }
  if (check) {
    const recorded = JSON.parse(readFileSync(MANIFEST, 'utf8'));
    if (recorded.commit !== full) bad.push(`manifest commit ${recorded.commit}`);
    for (const path of FILES) if (recorded.files[path] !== files[path]) bad.push(`manifest ${path}`);
    if (bad.length) { console.error('differs from the commit:\n  ' + bad.join('\n  ')); process.exit(1); }
    console.log(`all ${FILES.length} files match ${full}`);
  } else {
    writeFileSync(MANIFEST, JSON.stringify({ source: SOURCE, commit: full, files }, null, 2) + '\n');
    console.log(`copied ${FILES.length} files from ${full}`);
  }
}
