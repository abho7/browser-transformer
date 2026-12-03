// M2's GPU checks in the browser. ?mode=probe records the adapter to
// results/m2-adapter.json; ?mode=run runs C3 to C5 and records raw
// measurements to results/m2-gpu.json (uploaded after each section, with
// done: true at the end). Thresholds are applied by tools/m2.js, not here.

import { GpuRunner } from '../vendor/tensor-compiler-webgpu/src/gpu/runtime.js';
import { encodeText } from '../src/data.js';
import { buildM2Graph } from '../src/step.js';
import { plan, unplannedBytes, lowerBoundBytes } from '../src/plan.js';
import { runOnGpu, compareOutputs } from '../src/gpu-run.js';
import { nodeLocal } from '../src/node-local.js';

const mode = new URLSearchParams(location.search).get('mode');
const post = (name, obj) => fetch(`/results/${name}`, { method: 'POST', body: JSON.stringify(obj, null, 2) + '\n' });
const log = (msg) => { document.body.textContent += `${msg}\n`; return fetch('/log', { method: 'POST', body: String(msg) }); };

async function adapterInfo() {
  if (!navigator.gpu) return { available: false, reason: 'navigator.gpu is undefined' };
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return { available: false, reason: 'requestAdapter() returned null' };
  const i = adapter.info ?? {};
  return {
    available: true,
    adapter,
    record: {
      available: true,
      vendor: i.vendor ?? '', architecture: i.architecture ?? '', device: i.device ?? '', description: i.description ?? '',
      isFallbackAdapter: i.isFallbackAdapter ?? adapter.isFallbackAdapter ?? null,
      features: [...adapter.features].sort(),
      limits: Object.fromEntries(['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupsPerDimension', 'maxStorageBuffersPerShaderStage'].map((k) => [k, adapter.limits[k]])),
      userAgent: navigator.userAgent,
    },
  };
}

async function probe() {
  const a = await adapterInfo();
  await post('m2-adapter.json', a.available ? a.record : a);
  await log('probe done');
}

async function run() {
  const a = await adapterInfo();
  if (!a.available) throw new Error(a.reason);
  if (a.record.isFallbackAdapter) throw new Error('software fallback adapter; not running');
  const device = await a.adapter.requestDevice();
  let lost = null;
  device.lost.then((info) => { lost = info; });
  const configs = (await (await fetch('/results/m1-criteria.json')).json()).configs;
  const text = await (await fetch('/vendor/tensor-compiler-webgpu/data/alice/alice.txt')).text();
  const { vocab, ids } = encodeText(text);
  const V = vocab.length;
  const result = { adapter: a.record, started: new Date().toISOString(), c3: { graphs: {} }, c5: {}, done: false };
  const save = () => post('m2-gpu.json', result);

  const brief = (r) => ({ status: r.status, error: r.error, peakBytes: r.peak });
  for (const name of ['small', 'full4', 'full16']) {
    const g = buildM2Graph(name, configs, V, ids);
    const p = plan(g.graph, g.lowered, g.pinned);
    await log(`${name}: unplanned A`);
    const uA = await runOnGpu(device, g);
    await log(`${name}: unplanned B`);
    const uB = await runOnGpu(device, g);
    await log(`${name}: planned with poison`);
    const pl = await runOnGpu(device, g, { plan: p, poison: true });
    const entry = { unplannedA: brief(uA), unplannedB: brief(uB), planned: brief(pl), deviceLost: lost ? lost.message || 'lost' : null };
    if (uA.status === 'ok' && uB.status === 'ok') entry.control = compareOutputs(uA.values, uB.values);
    if (uA.status === 'ok' && pl.status === 'ok') entry.plannedVsUnplanned = compareOutputs(pl.values, uA.values);
    if (pl.status === 'ok') entry.loss = pl.values.loss[0];
    if (name === 'small') {
      await log('small: free-early sabotage');
      const bad = await runOnGpu(device, g, { plan: plan(g.graph, g.lowered, g.pinned, { sabotage: 'free-early' }), poison: true });
      result.c3.sabotage = { ...brief(bad), ...(bad.status === 'ok' && uA.status === 'ok' ? compareOutputs(bad.values, uA.values) : {}) };
    }
    result.c3.graphs[name] = entry;
    if (name !== 'small') {
      result.c5[name] = {
        unplannedBytes: unplannedBytes(g.graph), plannedBytes: p.bytes, lowerBound: lowerBoundBytes(g.graph, g.lowered, g.pinned),
        measuredUnplannedNodePeak: uA.peak.node, measuredPlannedNodePeak: pl.peak.node,
      };
      if (name === 'full4') {
        await log('full4: extra-buffer sabotage');
        const extra = await runOnGpu(device, g, { plan: p, extraNodeBytes: 1 << 20 });
        result.c5.sabotage = { status: extra.status, measuredNodePeak: extra.peak.node, plannedBytes: p.bytes };
      }
    }
    await save();
  }

  await log('C4: node-local, full4');
  const g4 = buildM2Graph('full4', configs, V, ids);
  const runner = new GpuRunner(a.adapter, device);
  const t0 = performance.now();
  result.c4 = await nodeLocal(runner, g4, { onProgress: (k, n) => log(`C4 ${k}/${n}`) });
  result.c4.seconds = (performance.now() - t0) / 1000;
  result.deviceLost = lost ? lost.message || 'lost' : null;
  result.done = true;
  result.finished = new Date().toISOString();
  await save();
  await log('run done');
}

(mode === 'probe' ? probe() : run()).catch(async (e) => {
  await log(`ERROR ${e.stack || e}`);
  await post(mode === 'probe' ? 'm2-adapter.json' : 'm2-gpu.json', { error: String(e.stack || e), done: true });
});
