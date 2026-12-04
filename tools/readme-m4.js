// The README's M4 section, generated from results/m4.json, results/m4-app.json
// and results/m4-criteria.json, so every number and sample there comes from a
// file the code wrote. test/m4.test.js checks that the README contains this
// text exactly.
//
// usage: node tools/readme-m4.js   (prints the blocks)

import { readFileSync } from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname;
const readJson = (p) => JSON.parse(readFileSync(`${ROOT}${p}`, 'utf8'));
const r3 = (x) => x.toFixed(3);
const sci = (x) => x.toExponential(1).replace(/e([+-])(\d+)$/, (_, s, d) => `e${s === '-' ? '-' : ''}${d}`);
const thousands = (n) => n.toLocaleString('en-US');

// The source labels the criteria fix for each prompt (results/m4-criteria.json, samples.rules).
export const PROMPT_LABELS = {
  short: 'training text, may be memorized',
  exact128: 'training text, may be memorized',
  long300: 'validation text, not trained on',
};

/** The M4 checks, speeds and the live run's final losses. */
export function m4ChecksBlock() {
  const m = readJson('results/m4.json');
  const app = readJson('results/m4-app.json');
  const o = m.outcomes, r = m.reported;
  const lastVal = app.E1.validation.at(-1);
  const row = (id, what, measured, sabotage) => `| ${id} | ${what} | ${o[id].outcome} | ${measured} | ${sabotage} |`;
  return [
    '| check | what | outcome | measured | deliberately broken version |',
    '|---|---|---|---|---|',
    row('E1', 'live training in the app matches M3\'s run, loss by loss',
      `${o.E1.differingSteps} of ${thousands(o.E1.steps)} losses differ`,
      `10× learning rate: first differs at step ${o.E1.sabotage.lr10xFirstDifferingStep}; reused batch from step 2,500: first differs at step ${thousands(o.E1.sabotage.batch2500FirstDifferingStep)}`),
    row('E2', 'greedy generation against the float64 interpreter',
      `${o.E2.steps} steps; largest logit difference ${sci(o.E2.maxLogitRowRelative)}; ${o.E2.disagreements.length} disagreements; smallest top-two margin ${o.E2.smallestTopTwoMargin.toPrecision(2)}`,
      'reading row n, and a window one character late: both caught'),
    row('E3', 'temperature sampling against the float64 interpreter',
      `${o.E3.steps} steps; ${o.E3.mismatches.length} mismatches; closest draw ${sci(o.E3.smallestBoundaryDistance)} from a boundary`,
      `no softmax normalisation: ${o.E3.sabotageMismatchesOutsideBand['no-softmax']} mismatches; temperature multiplied: ${o.E3.sabotageMismatchesOutsideBand['temp-mul']}`),
    row('E4', 'the filler before a short prompt does not change the next character',
      `${o.E4.differingValues} values differ (${o.E4.contextLengths.length} context lengths, ${o.E4.fillers.length} fillers)`,
      `no mask: ${o.E4.sabotageDifferingValues['all-visible']} differ; mask one step ahead: ${o.E4.sabotageDifferingValues['last-block-plus-one']}`),
    row('E5', 'the plot is handed every loss, unaltered',
      `${o.E5.missingOrDifferingPoints} missing or differing points`,
      `moving average: ${thousands(o.E5.sabotageMissingOrDiffering['moving-average'])}; every 10th dropped: ${thousands(o.E5.sabotageMissingOrDiffering['drop-10th'])}`),
    row('E6', 'the checkpoint is loaded only if its SHA-256 matches',
      `committed copy loads: ${o.E6.committedLoads ? 'yes' : 'no'}; copy with one byte changed loads: ${o.E6.alteredLoads ? 'yes' : 'no'}`,
      `hash check skipped: the altered copy loads (${o.E6.sabotageSkipShaAlteredLoads ? 'caught' : 'not caught'})`),
    row('E7', 'no request leaves the page\'s origin',
      `${o.E7.externalRequests.length} of ${o.E7.requests} requests external`,
      `stylesheet from another origin: ${o.E7.sabotageExternalRequests.length} external request seen`),
    '',
    `The live run in the app ended at training loss ${r3(app.E1.losses.at(-1))} and validation ${r3(lastVal[1])} ` +
      `(step ${thousands(lastVal[0])}). Median time per training step in the app: ${r.msPerTrainingStepMedian100to3999.toFixed(1)} ms ` +
      `(${r.m3HarnessMsPerStep.toFixed(1)} ms in the M3 harness). Greedy generation: ${Math.round(r.greedyCharactersPerSecond)} characters per second.`,
  ].join('\n');
}

/** The four declared samples, exactly as produced, with each prompt's source. */
export function m4SamplesBlock() {
  const m = readJson('results/m4.json');
  const c = readJson('results/m4-criteria.json');
  const out = [];
  for (const run of c.samples.runs) {
    const s = m.samples[run.id];
    const p = c.samples.prompts[run.prompt];
    const promptText = p.text !== undefined ? `"${p.text}"` : p.source.replace(/ \(.*$/, '');
    out.push(
      `**${run.id}** (illustrative, not selected). Prompt: ${promptText}, ${PROMPT_LABELS[run.prompt]}. Decoding: ${s.decoding}.`,
      '',
      '```',
      s.text,
      '```',
      '',
    );
  }
  return out.join('\n').trimEnd();
}

/** Limitations added at M4. */
export function m4Limitations() {
  const o = readJson('results/m4.json').outcomes;
  return [
    '- **The generated text is poor.** Greedy decoding falls into loops and sampling produces',
    '  words that are not English. Nothing in M4 measures text quality; the samples are shown',
    '  only to show what the model does.',
    '- **The screenshots are not a test.** They were looked at, not checked. The plot check (E5)',
    '  checks the series handed to the drawing code, not the pixels drawn; the generated text in',
    '  the screenshot was put there by the check code calling the same `generate()` as the',
    '  button, not by a click.',
    '- **The checks share the model graph with the app.** E2 and E3 compare the GPU with the',
    '  float64 interpreter running the same model definition, so they test the GPU kernels and',
    '  the generation code, not the model definition itself (M1 checked that).',
    `- **E1's learning-rate sabotage first differs at step ${o.E1.sabotage.lr10xFirstDifferingStep}, not step 0.** Step 0's loss is computed`,
    '  before any update, so no learning-rate error can change it.',
  ].join('\n');
}

if (process.argv[1] === new URL(import.meta.url).pathname) console.log(`${m4ChecksBlock()}\n\n${m4SamplesBlock()}\n\n${m4Limitations()}`);
