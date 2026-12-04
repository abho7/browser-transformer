// M3's one test evaluation: D1's test part, D2 on test, D7, D8 and D9, for
// the committed selection. Run once:
//
//   caffeinate -i -m node tools/m3-test.js --profile <empty directory>
//
// Refuses to run if results/m3-test.json or results/m3-test-gpu.json exists,
// if the criteria or amendment changed, or if results/m3-selection.json or the
// selected checkpoint differ from what is committed at HEAD. The GPU part runs
// in headless Chrome (web/m3.html?mode=test) and its raw measurements go to
// results/m3-test-gpu.json; the verdicts go to results/m3-test.json, written
// atomically. Thresholds are read from results/m3-criteria.json.

import { spawn, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, renameSync, existsSync } from 'node:fs';
import { Rng } from '../vendor/tensor-compiler-webgpu/src/testing/rng.js';
import { encodeText, windows, encodeBatch } from '../src/data.js';
import { buildForward, paramSpec, causalMask } from '../src/model.js';
import { buildEvalGraph, evalOffsets } from '../src/train-step.js';
import { evaluateKeeping } from '../src/eval64.js';
import { LOCKED_SHA256, AMENDMENT_1, baselines, scoreTable, scoreDirect } from './m3.js';
import { serve } from './serve.js';

const ROOT = new URL('..', import.meta.url).pathname;
const read = (p) => readFileSync(`${ROOT}${p}`);
const json = (p) => JSON.parse(read(p));
const sha256 = (b) => createHash('sha256').update(b).digest('hex');
const git = (...a) => execFileSync('git', ['-C', ROOT, ...a], { maxBuffer: 64 << 20 });
const TRAIN_END = 130143, VAL_START = 130143, VAL_END = 137373, TEST_START = 137373, TEST_END = 144604;
const OUT = 'results/m3-test.json', GPU_OUT = 'results/m3-test-gpu.json';

// ---- preconditions ----------------------------------------------------------
for (const f of [OUT, GPU_OUT]) if (existsSync(`${ROOT}${f}`)) throw new Error(`${f} exists: the test slice is evaluated once; not running`);
const criteria = json('results/m3-criteria.json');
const crit = Object.fromEntries(criteria.criteria.map((c) => [c.id.split('-')[0], c]));
const selBytes = read('results/m3-selection.json');
if (!git('show', 'HEAD:results/m3-selection.json').equals(selBytes)) throw new Error('results/m3-selection.json differs from HEAD; commit the selection first');
const selection = JSON.parse(selBytes);
const ckptFile = selection.selected.checkpoint.file;
const ckptBytes = read(ckptFile);
if (!git('show', `HEAD:${ckptFile}`).equals(ckptBytes) || sha256(ckptBytes) !== selection.selected.checkpoint.sha256) throw new Error('the checkpoint differs from HEAD or from the selection');
const selectionCommit = git('log', '-1', '--format=%H', '--', 'results/m3-selection.json').toString().trim();
const checks = json('results/m3-checks.json').outcomes;
for (const k of ['D1', 'D2', 'D3', 'D4-amendment-1', 'D5', 'D6']) if (!checks[k]?.outcome.startsWith('pass')) throw new Error(`${k} has not passed`);
const textStr = read('vendor/tensor-compiler-webgpu/data/alice/alice.txt').toString('utf8');
const chars = [...textStr];
if (sha256(Buffer.from(chars.slice(TEST_START, TEST_END).join(''), 'utf8')) !== criteria.data.test_sha256) throw new Error('test slice checksum');
const { vocab, ids } = encodeText(textStr);
const V = vocab.length;
const cfg = json('results/m1-criteria.json').configs.full;

// ---- GPU part, in headless Chrome -----------------------------------------------
const args = process.argv.slice(2);
const profile = args[args.indexOf('--profile') + 1];
if (!profile || args.indexOf('--profile') < 0) throw new Error('usage: node tools/m3-test.js --profile <empty dir>');
const server = await serve({ allowedUploads: ['m3-test-gpu.json'] });
const url = `http://127.0.0.1:${server.port}/web/m3.html?mode=test`;
console.log(`serving on 127.0.0.1:${server.port}; opening ${url}`);
const browser = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', [
  '--headless=new', `--user-data-dir=${profile}`, '--no-first-run', '--no-default-browser-check',
  '--disable-extensions', '--disable-background-networking', '--disable-sync', '--disable-component-update', url,
], { stdio: 'ignore' });
const gpuOutcome = await new Promise((resolve) => {
  const timer = setTimeout(() => resolve({ ok: false, why: 'timed out' }), 3600e3);
  server.events.on('log', (t) => console.log(`[page] ${t}`));
  server.events.on('upload', (name, body) => { const j = JSON.parse(body); if (j.done) { clearTimeout(timer); resolve({ ok: !j.error, why: j.error }); } });
  browser.on('exit', (code, signal) => { clearTimeout(timer); resolve({ ok: false, why: `Chrome exited (code ${code}, signal ${signal})` }); });
});
browser.kill('SIGTERM');
await server.close();
if (!gpuOutcome.ok) { console.error(`GPU part FAILED: ${gpuOutcome.why}`); process.exit(1); }
const gpu = json(GPU_OUT);

// ---- checkpoint as float64 parameters ------------------------------------------------
const flat = new Float32Array(ckptBytes.buffer.slice(ckptBytes.byteOffset, ckptBytes.byteOffset + ckptBytes.length));
const params = {};
let off = 0;
for (const [n, shape] of paramSpec(V, cfg)) { const k = shape.reduce((a, b) => a * b, 1); params[n] = Float64Array.from(flat.subarray(off, off + k)); off += k; }

// ---- D1, test part ---------------------------------------------------------------------
const testOffsets = evalOffsets(TEST_START, TEST_END, 128);
const d1Violations = testOffsets.filter((o) => o < TEST_START || o + 129 > TEST_END).map((o) => `test window ${o}`);
if (JSON.stringify(gpu.test.offsets) !== JSON.stringify(testOffsets)) d1Violations.push('GPU test windows differ from the declared ones');
const D1 = { outcome: d1Violations.length === 0 ? 'pass' : 'fail', violations: d1Violations, testWindows: testOffsets.length,
  selectionSha256: sha256(selBytes), selectionCommit };

// ---- D2, test part -----------------------------------------------------------------------
const cpuR = json('results/m3-cpu.json');
const k = cpuR.d2.real.bigram.chosenK;
const b = baselines(ids, V);
const P = b.bigP(k);
let rowErr = Math.abs(b.uniP.reduce((a, x) => a + x, 0) - 1);
for (const row of P) rowErr = Math.max(rowErr, Math.abs(row.reduce((a, x) => a + x, 0) - 1));
const uniTest = scoreTable(ids, TEST_START, TEST_END, (a, c) => b.uniP[c]);
const bigTest = scoreTable(ids, TEST_START, TEST_END, (a, c) => P[a][c]);
const uniDirect = scoreDirect(ids, TEST_START, TEST_END, b.raw, V, 'unigram');
const bigDirect = scoreDirect(ids, TEST_START, TEST_END, b.raw, V, 'bigram', k);
const disagreement = Math.max(Math.abs(uniTest.loss - uniDirect) / uniDirect, Math.abs(bigTest.loss - bigDirect) / bigDirect);
const t2 = crit.D2.threshold;
const D2 = { outcome: rowErr <= t2.row_sum_error && disagreement <= t2.loss_relative_disagreement ? 'pass' : 'fail',
  rowSumError: rowErr, disagreement, test: { unigram: uniTest.loss, bigram: bigTest.loss, bigramK: k, targets: uniTest.targets } };

// ---- D7: GPU evaluation against the float64 interpreter, on validation -----------------------
const ev = buildEvalGraph(V, 8, cfg);
const f64Nll = (offsets) => {
  const seqs = windows(ids, offsets, 128);
  const means = [];
  let s = 0, n = 0;
  for (let i = 0; i < seqs.length; i += 8) {
    const v = evaluateKeeping(ev.graph, { ...params, ...encodeBatch(seqs.slice(i, i + 8), V, 128) }, [ev.outputs.nll])[ev.outputs.nll];
    for (let w = 0; w < 8; w++) { let ws = 0; for (let t = 0; t < 128; t++) { ws += v[w * 128 + t]; s += v[w * 128 + t]; n++; } means.push(ws / 128); }
  }
  return { loss: s / n, targets: n, windowMeans: means };
};
console.log('float64 validation evaluation');
const f64Val = f64Nll(evalOffsets(VAL_START, VAL_END, 128));
console.log('float64 test evaluation (reported, not a criterion)');
const f64Test = f64Nll(testOffsets);
const t7 = crit.D7.threshold;
const rel7 = Math.abs(gpu.validation.loss - f64Val.loss) / f64Val.loss;
const D7 = {
  outcome: rel7 <= t7.loss_relative && gpu.validation.targets === t7.targets ? 'pass' : 'fail',
  gpuValidation: gpu.validation.loss, f64Validation: f64Val.loss, relative: rel7, targets: gpu.validation.targets,
  sabotage: {
    shiftedTargets: { relative: Math.abs(gpu.sabotage.shiftedTargetsValidation.loss - f64Val.loss) / f64Val.loss, caught: Math.abs(gpu.sabotage.shiftedTargetsValidation.loss - f64Val.loss) / f64Val.loss > t7.loss_relative },
    skipFirstTarget: { targets: gpu.sabotage.skipFirstTargetValidation.targets, caught: gpu.sabotage.skipFirstTargetValidation.targets !== t7.targets },
  },
};
if (!(D7.sabotage.shiftedTargets.caught && D7.sabotage.skipFirstTarget.caught)) D7.outcome = 'fail';

// ---- D8: causality on the selected checkpoint (float64) ----------------------------------------
const positions = [1, 40, 77, 127];
const [seq] = windows(ids, [0], 128);
const rowBits = (a, r) => new BigUint64Array(Float64Array.from(a.subarray(r * V, (r + 1) * V)).buffer);
const rowDiff = (a, c, r) => { const x = rowBits(a, r), y = rowBits(c, r); let d = 0; for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) d++; return d; };
const probe = (opts) => {
  const f = buildForward(V, 1, cfg, opts);
  const logits = (s) => evaluateKeeping(f.graph, { ...params, ...encodeBatch([s], V, 128) }, [f.logits])[f.logits];
  const base = logits(seq);
  return positions.map((p) => {
    const ch = [...seq]; ch[p] = (ch[p] + 1) % V;
    const l = logits(ch);
    let before = 0; for (let r = 0; r < p; r++) before += rowDiff(base, l, r);
    return { p, differingBeforeP: before, rowPChanged: rowDiff(base, l, p) > 0, rowPMinus1Changed: rowDiff(base, l, p - 1) > 0 };
  });
};
console.log('float64 causality probes');
const real8 = probe({});
const every8 = probe({ mask: causalMask(cfg, 1) });
const last8 = probe({ masks: Object.assign([], { [cfg.L - 1]: causalMask(cfg, 1) }) });
const D8 = {
  outcome: real8.every((r) => r.differingBeforeP === 0 && r.rowPChanged) && every8.every((r) => r.rowPMinus1Changed) && last8.every((r) => r.rowPMinus1Changed) ? 'pass' : 'fail',
  measured: real8, sabotage: { everyBlock: every8, lastBlockOnly: last8 },
};

// ---- D9: beat both baselines on test ---------------------------------------------------------
const perWindow = (prob) => testOffsets.map((o) => { let s = 0; for (let t = o + 1; t <= o + 128; t++) s -= Math.log(prob(ids[t - 1], ids[t])); return s / 128; });
const uniW = perWindow((a, c) => b.uniP[c]);
const bigW = perWindow((a, c) => P[a][c]);
const modelW = gpu.test.windowMeans;
const rng = new Rng(1);
const resamples = Array.from({ length: 10000 }, () => Array.from({ length: modelW.length }, () => rng.int(0, modelW.length - 1)));
const interval = (base, model) => {
  const diffs = base.map((x, i) => x - model[i]);
  const means = resamples.map((idx) => idx.reduce((s, i) => s + diffs[i], 0) / idx.length).sort((x, y) => x - y);
  return { meanDifference: diffs.reduce((s, x) => s + x, 0) / diffs.length, lower: means[Math.floor(0.025 * means.length)], upper: means[Math.ceil(0.975 * means.length) - 1] };
};
const vsUni = interval(uniW, modelW), vsBig = interval(bigW, modelW);
const sabSwap = interval(modelW, bigW);
const sabClose = interval(modelW.map((x) => x - 0.001), modelW);
const D9 = {
  outcome: vsUni.lower > 0 && vsBig.lower > 0 && !(sabSwap.lower > 0) && !(sabClose.lower > 0) ? 'pass' : 'fail',
  method: 'paired percentile bootstrap over the 56 test windows: 10,000 resamples of window indices with replacement (vendored Rng, seed 1, shared by both baselines); interval = [sorted means at floor(0.025 n), at ceil(0.975 n) - 1]',
  modelTest: gpu.test.loss, unigramTest: uniTest.loss, bigramTest: bigTest.loss,
  vsUnigram: vsUni, vsBigram: vsBig,
  sabotage: { swapped: { ...sabSwap, reportsFail: !(sabSwap.lower > 0) }, bigramJustBelowModel: { ...sabClose, reportsFail: !(sabClose.lower > 0) } },
};

const result = {
  criteriaSha256: LOCKED_SHA256, amendments: [AMENDMENT_1], selection: { sha256: sha256(selBytes), commit: selectionCommit, ...selection.selected },
  outcomes: { 'D1-test-part': D1, 'D2-test-part': D2, D7, D8, D9 },
  reported: {
    lossesOfSelectedCheckpoint: { trainWindows: selection.selectedTrainLoss.loss, validation: gpu.validation.loss, test: gpu.test.loss, testFloat64: f64Test.loss },
    gaps: { validationMinusTrain: gpu.validation.loss - selection.selectedTrainLoss.loss, testMinusValidation: gpu.test.loss - gpu.validation.loss },
    baselines: { validation: { unigram: cpuR.d2.real.unigram.validation, bigram: cpuR.d2.real.bigram.validation }, test: { unigram: uniTest.loss, bigram: bigTest.loss }, bigramK: k },
  },
};
writeFileSync(`${ROOT}${OUT}.tmp`, JSON.stringify(result, (key, v) => (typeof v === 'number' && !Number.isFinite(v) ? String(v) : v), 2) + '\n');
renameSync(`${ROOT}${OUT}.tmp`, `${ROOT}${OUT}`);
for (const [id, o] of Object.entries(result.outcomes)) console.log(id, o.outcome);
