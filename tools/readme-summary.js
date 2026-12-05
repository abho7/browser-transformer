// The README's opening summary and its "What I verified and how" table,
// generated from the results files, so every number there comes from a file
// the code wrote. test/readme.test.js checks that the README contains this text
// exactly, with the summary at the very top.
//
// usage: node tools/readme-summary.js   (prints the blocks)

import { readFileSync } from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname;
const readJson = (p) => JSON.parse(readFileSync(`${ROOT}${p}`, 'utf8'));
const r3 = (x) => x.toFixed(3);
const thousands = (n) => n.toLocaleString('en-US');
const passed = (s) => typeof s === 'string' && s.startsWith('pass');

/** The three-sentence summary for a first-time reader. */
export function summaryBlock() {
  const params = readJson('results/m1.json').criteria.find((c) => c.id === 'C4-parameter-count').measured.parameters;
  const t = readJson('results/m3-test.json');
  return [
    `This project trains a small language model, ${thousands(params)} parameters, that learns to predict English text`,
    'one character at a time, entirely inside a web browser on the computer\'s graphics chip. It uses no',
    'machine-learning library: the gradients and GPU code come from a tensor compiler I wrote myself, the memory',
    'planning and training loop are written in this project, and the work was checked against a slow but exact',
    `float64 reference at each stage. On part of the book it never trained on, it scores a loss of ${r3(t.reported.lossesOfSelectedCheckpoint.test)}`,
    `nats per character, against ${r3(t.outcomes.D9.bigramTest)} for a simple baseline that only looks at the previous character`,
    '(lower is better); it is a small model trained on one book, and the text it generates is still rough.',
  ].join('\n');
}

/** Per milestone: how many of the checks fixed in advance passed, from each milestone's results files. */
export function verificationCounts() {
  const m1c = readJson('results/m1-criteria.json').criteria;
  const m1 = readJson('results/m1.json').criteria;
  const m2c = readJson('results/m2-criteria.json').criteria;
  const m2 = readJson('results/m2.json').criteria;
  const m3c = readJson('results/m3-criteria.json').criteria;
  const checks = readJson('results/m3-checks.json').outcomes;
  const test = readJson('results/m3-test.json').outcomes;
  const sel = readJson('results/m3-selection.json');
  const m4c = readJson('results/m4-criteria.json').criteria;
  const m4 = readJson('results/m4.json').outcomes;

  // M3: a check passes only if every recorded part of it passed.
  const m3Parts = {
    D1: [checks.D1.outcome, test['D1-test-part'].outcome],
    D2: [checks.D2.outcome, test['D2-test-part'].outcome],
    D3: [checks.D3.outcome, sel.d3a.every((r) => r.differingSteps === 0) ? 'pass' : 'fail'],
    D4: [checks.D4.outcome],
    D5: [checks.D5.outcome], D6: [checks.D6.outcome],
    D7: [test.D7.outcome], D8: [test.D8.outcome], D9: [test.D9.outcome],
  };
  const m3Original = m3c.filter((c) => m3Parts[c.id.split('-')[0]].every(passed)).length;
  const m3Amended = m3c.filter((c) => {
    const k = c.id.split('-')[0];
    return (k === 'D4' ? [checks['D4-amendment-1'].outcome] : m3Parts[k]).every(passed);
  }).length;

  const withSabotage = [m1c, m2c, m3c, m4c].flat().filter((c) => Object.keys(c).some((k) => k.startsWith('sabotage'))).length;
  return {
    m1: { passed: m1.filter((c) => c.pass === true).length, of: m1c.length },
    m2: { passed: m2.filter((c) => c.outcome === 'pass').length, of: m2c.length },
    m3: { original: m3Original, amended: m3Amended, of: m3c.length, d4Failed: checks.D4.outcome === 'fail', d4AmendedPassed: passed(checks['D4-amendment-1'].outcome) },
    m4: { passed: Object.values(m4).filter((o) => o.outcome === 'pass').length, of: m4c.length },
    sabotage: { withSabotage, of: [m1c, m2c, m3c, m4c].flat().length },
  };
}

/** The "What I verified and how" table and the method notes under it. */
export function verificationBlock() {
  const n = verificationCounts();
  const m3 = n.m3.original === n.m3.amended
    ? `${n.m3.original} of ${n.m3.of}`
    : `${n.m3.original} of ${n.m3.of} under the original rules; ${n.m3.amended} of ${n.m3.of} with amendment 1`;
  return [
    '| milestone | question | compared against | checks passed |',
    '|---|---|---|---|',
    '| M0 | Is the copied compiler exactly the pinned version? | the pinned commit, file by file (SHA-256) | checked by `npm run vendor:check` |',
    `| M1 | Is the model built correctly? | the compiler's own earlier model (bit for bit), finite differences, a test that no position sees the future | ${n.m1.passed} of ${n.m1.of} |`,
    `| M2 | Does the GPU compute the same as the exact reference, while reusing memory? | the float64 interpreter, kernel by kernel; the same graph without memory reuse | ${n.m2.passed} of ${n.m2.of} |`,
    `| M3 | Does training on the GPU work, and does the model beat simple baselines? | an independent plain-JavaScript optimizer, float64 evaluation, unigram and bigram baselines on text never trained on | ${m3} |`,
    `| M4 | Does the browser app train and generate exactly as checked? | M3's training run loss by loss, float64 generation | ${n.m4.passed} of ${n.m4.of} |`,
    '',
    '- **The rules came first.** Each milestone\'s pass rules were written down before its runs and, from M2 on,',
    '  locked by SHA-256; a rule is never edited after locking.',
    `- **Checks were shown to be able to fail.** ${n.sabotage.withSabotage} of the ${n.sabotage.of} checks were also run against a deliberately`,
    '  broken version, declared in advance, recorded next to the result in `results/`.',
    ...(n.m3.d4Failed ? [
      `- **One check failed, and is reported.** M3's D4 failed under its original rule, which asked float32 for more`,
      `  precision than it can store. A dated amendment, written after the failure and before the re-run, replaced the`,
      `  rule; D4 ${n.m3.d4AmendedPassed ? 'passed' : 'failed'} under it. The failed run is kept (\`results/m3-d4.json\`).`,
    ] : []),
  ].join('\n');
}

/** The causality limitation: what M1's C3, M3's D8 and M4's E4 checked, and what they leave out. */
export function causalityLimitation() {
  const list = (xs) => `${xs.slice(0, -1).join(', ')} and ${xs.at(-1)}`;
  const c3 = readJson('results/m1.json').criteria.find((c) => c.id === 'C3-full-causality');
  const d8 = readJson('results/m3-test.json').outcomes.D8;
  const e4 = readJson('results/m4.json').outcomes.E4;
  const c3p = c3.measured.map((m) => m.p), d8p = d8.measured.map((m) => m.p);
  if (!c3.pass || !passed(d8.outcome) || !passed(e4.outcome)) throw new Error('a causality check did not pass');
  if (c3p.join() !== d8p.join()) throw new Error('C3 and D8 positions differ');
  return [
    '- **Causality is checked by example, not proved.** Changing one future character left every earlier',
    `  output unchanged, bit for bit, at initialisation (M1's C3) and on the selected trained model (M3's D8),`,
    `  at positions ${list(c3p)} of one training window, on the float64 interpreter. In the app (M4's E4),`,
    `  on the GPU, the filler after a prompt did not change the row the next character is read from, at context`,
    `  lengths ${list(e4.contextLengths)} with ${e4.fillers.length} fillers. Not covered: other positions, windows and`,
    '  prompts, and the full future-character test on the GPU.',
  ].join('\n');
}

/** GPU memory the training step needs at least: M2's planned buffer peak for the forward and backward pass at batch 16. */
export function trainingMegabytes() {
  const c5 = readJson('results/m2.json').criteria.find((c) => c.id === 'C5-peak-memory');
  return Math.round(c5.graphs.full16.plannedBytes / 1e6);
}

/** The live-demo paragraph: link, browser note and the memory note. */
export function liveDemoBlock() {
  return [
    '**Live demo: <https://abho7.github.io/browser-transformer/>.** It needs WebGPU and has been checked only in',
    'Chrome on one Apple GPU. If the page says WebGPU is unavailable, use a recent desktop Chrome or Edge and',
    'check `chrome://gpu`. On other GPUs, training losses may differ in the last digits, and greedy text may differ',
    'where the top two characters are close in probability; the figures in this README come from the one machine',
    `they were measured on. Training requests at least ${trainingMegabytes()} MB of GPU buffers at batch 16 (the forward and`,
    'backward pass alone, measured in M2); on a weaker GPU, use Load and Generate instead of Train. Before',
    'publishing, the files were checked locally as Pages serves them (`results/pages.json`). Text the app',
    'generated is under [Samples](#samples).',
  ].join('\n');
}

if (process.argv[1] === new URL(import.meta.url).pathname) console.log(`${summaryBlock()}\n\n${verificationBlock()}\n\n${causalityLimitation()}`);
