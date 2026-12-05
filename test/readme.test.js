// The README's opening: the summary is the very first text under the title and
// is exactly the text generated from the results files, the pipeline diagram is
// the approved one, and the verification table and the causality limitation
// are generated too. The M3 and M4
// sections are checked by test/m3.test.js and test/m4.test.js.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { summaryBlock, verificationBlock, causalityLimitation } from '../tools/readme-summary.js';

const ROOT = new URL('..', import.meta.url).pathname;
const readme = () => readFileSync(`${ROOT}README.md`, 'utf8');

const DIAGRAM = `\`\`\`mermaid
flowchart LR
  Text[Alice text] --> Split[Train val test split]
  Split --> Model[Model graph]
  Model --> Compiler[Tensor compiler]
  Compiler --> Kernels[GPU kernels]
  Compiler --> Ref[Float64 reference]
  Kernels --> Train[Training in browser]
  Train --> Ckpt[Checkpoint]
  Ckpt --> App[Generate text]
  Ref --> Checks[Checks]
  Kernels --> Checks
  Train --> Checks
\`\`\``;

test('the README opens with the summary generated from the results files', () => {
  assert.ok(readme().startsWith(`# browser-transformer\n\n${summaryBlock()}\n\n`));
});

test('the summary is three sentences', () => {
  assert.equal(summaryBlock().replace(/\s+/g, ' ').split(/(?<=\.) (?=[A-Z])/).length, 3);
});

test('the pipeline diagram is the approved one, in simple Mermaid syntax', () => {
  const r = readme();
  assert.ok(r.includes(DIAGRAM));
  const body = DIAGRAM.split('\n').slice(2, -1);
  for (const line of body) assert.match(line, /^ {2}[A-Za-z0-9]+(\[[A-Za-z0-9 ]+\])? --> [A-Za-z0-9]+(\[[A-Za-z0-9 ]+\])?$/, line);
});

test('the verification section is the generated one, before the detailed results', () => {
  const r = readme();
  assert.ok(r.includes(`## What I verified and how\n\n${verificationBlock()}\n`));
  assert.ok(r.indexOf('## What I verified and how') < r.indexOf('## Results in detail'));
  assert.ok(r.indexOf(DIAGRAM) < r.indexOf('## What I verified and how'));
});

test('the causality limitation is the generated one, and the old wording is gone', () => {
  const r = readme();
  assert.ok(r.includes(`${causalityLimitation()}\n`));
  assert.ok(!r.includes('Causality has so far been checked only at initialisation'));
});
