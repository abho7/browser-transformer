// The README's M3 figures, generated from results/m3-selection.json, so every
// number there comes from a file the code wrote. test/m3.test.js checks that
// the README contains this text exactly.
//
// usage: node tools/readme-m3.js   (prints the block)

import { readFileSync } from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname;

export function m3ReadmeBlock() {
  const s = JSON.parse(readFileSync(`${ROOT}results/m3-selection.json`, 'utf8'));
  const r3 = (x) => x.toFixed(3);
  const at = (curve, step) => curve.find(([st]) => st === step)[1];
  const rows = s.validationCurves.map(({ peak, validation }) => {
    const best = validation.reduce((b, v) => (v[1] < b[1] ? v : b));
    return `| ${peak} | ${[1000, 2000, 3000, 4000].map((st) => r3(at(validation, st))).join(' | ')} | ${r3(best[1])} (step ${best[0]}) |`;
  });
  const ms = s.msPerStepMedian100to3999.map((m) => m.ms.toFixed(1));
  return [
    '| peak lr | val @1000 | val @2000 | val @3000 | val @4000 | best (step) |',
    '|---|---|---|---|---|---|',
    ...rows,
    '',
    `Selected: peak ${s.selected.peak}, step ${s.selected.step}; validation ${r3(s.selected.validationLoss)}, ` +
      `training windows ${r3(s.selectedTrainLoss.loss)} (nats per character). Baselines on validation: ` +
      `unigram ${r3(s.baselinesOnValidation.unigram)}, bigram ${r3(s.baselinesOnValidation.bigram)} (k = ${s.baselinesOnValidation.bigramK}). ` +
      `Median time per training step: ${[...new Set(ms)].join(' / ')} ms.`,
  ].join('\n');
}

const readJson = (p) => JSON.parse(readFileSync(`${ROOT}${p}`, 'utf8'));
const r3 = (x) => x.toFixed(3);
const thousands = (n) => n.toLocaleString('en-US');

/** The M3 headline: the one test evaluation, from results/m3-test.json and results/m3-checks.json. */
export function m3TestBlock() {
  const t = readJson('results/m3-test.json');
  const checks = readJson('results/m3-checks.json').outcomes;
  const d9 = t.outcomes.D9, L = t.reported.lossesOfSelectedCheckpoint;
  const targets = t.outcomes['D2-test-part'].test.targets;
  const passed = (o) => o.outcome.startsWith('pass');
  const names = ['D1', 'D2', 'D3', 'D5', 'D6'].filter((k) => passed(checks[k]));
  const testNames = ['D7', 'D8', 'D9'].filter((k) => passed(t.outcomes[k]));
  const d4 = passed(checks.D4) ? 'D4 passed'
    : passed(checks['D4-amendment-1']) ? 'D4 failed under the original criteria and passed under amendment 1'
      : 'D4 failed, also under amendment 1';
  return [
    `**Test loss of the selected model: ${r3(L.test)} nats per character**, on ${thousands(targets)} test targets, ` +
      `evaluated once, after the selection was committed (${t.selection.commit.slice(0, 7)}).`,
    '',
    `| on the same test targets | loss | model ahead by | 95% bootstrap interval |`,
    `|---|---|---|---|`,
    `| this model | ${r3(L.test)} | | |`,
    `| bigram baseline | ${r3(d9.bigramTest)} | ${r3(d9.vsBigram.meanDifference)} | ${r3(d9.vsBigram.lower)} to ${r3(d9.vsBigram.upper)} |`,
    `| unigram baseline | ${r3(d9.unigramTest)} | ${r3(d9.vsUnigram.meanDifference)} | ${r3(d9.vsUnigram.lower)} to ${r3(d9.vsUnigram.upper)} |`,
    '',
    `Selected checkpoint: training windows ${r3(L.trainWindows)}, validation ${r3(L.validation)}, test ${r3(L.test)}. ` +
      `Checks passed: ${[...names, ...testNames].join(', ')}; ${d4}.`,
  ].join('\n');
}

/** Two limitations whose figures come from the results files. */
export function m3Limitations() {
  const t = readJson('results/m3-test.json');
  const s = readJson('results/m3-selection.json');
  const evaluations = s.validationCurves.reduce((n, c) => n + c.validation.length, 0);
  const targets = t.outcomes['D2-test-part'].test.targets;
  return [
    `- **Test loss is higher than validation loss**, by ${r3(t.reported.gaps.testMinusValidation)} nats. Two possible reasons,`,
    `  neither tested: the selection took the lowest of ${evaluations} validation measurements, which makes the`,
    `  validation figure optimistic; and the test slice is the end of the book, a different stretch of text.`,
    `- **One book, one seed.** Every result is on *Alice's Adventures in Wonderland*: ${thousands(targets)} test targets`,
    `  and one seed per learning rate. It says nothing about other text, or about how much results vary between seeds.`,
  ].join('\n');
}

if (process.argv[1] === new URL(import.meta.url).pathname) console.log(`${m3TestBlock()}\n\n${m3ReadmeBlock()}\n\n${m3Limitations()}`);
