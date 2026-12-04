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

if (process.argv[1] === new URL(import.meta.url).pathname) console.log(m3ReadmeBlock());
