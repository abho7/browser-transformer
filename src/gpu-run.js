// Runs a lowered graph on WebGPU (browser only), with or without a buffer
// plan, and reads back only the named outputs.
//
// Without a plan: one buffer per node, as the vendored runtime allocates.
// With a plan: one buffer per planned slot; with `poison`, every released
// buffer is filled with NaN at the moment of release, so a value read after
// its buffer was given back shows up as a difference rather than passing by luck.
//
// Every buffer goes through a Tracker, which counts bytes requested per
// category (node, params, staging) on create and destroy. WebGPU does not
// report driver or resident memory; this is bytes requested.

import { grid1d } from '../vendor/tensor-compiler-webgpu/src/gpu/codegen.js';
import { size } from '../vendor/tensor-compiler-webgpu/src/ir/shapes.js';
import { nodeBytes } from './plan.js';

export const NAN_BITS = 0x7fc00000;

const FILL = `@group(0) @binding(0) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(1) var<storage, read> P: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.x + gid.y * nwg.x * 64u;
  if (i >= P[0]) { return; }
  OUT[i] = bitcast<f32>(P[1]);
}
`;

export class Tracker {
  constructor(device) {
    this.device = device;
    this.live = { node: 0, params: 0, staging: 0 };
    this.peak = { node: 0, params: 0, staging: 0 };
    this.buffers = new Map();
  }

  create(category, desc) {
    const b = this.device.createBuffer(desc);
    this.buffers.set(b, [category, desc.size]);
    this.live[category] += desc.size;
    this.peak[category] = Math.max(this.peak[category], this.live[category]);
    return b;
  }

  destroyAll() {
    for (const [b, [category, bytes]] of this.buffers) { b.destroy(); this.live[category] -= bytes; }
    this.buffers.clear();
  }
}

const pipelines = new Map();
function pipeline(device, code) {
  let p = pipelines.get(code);
  if (!p) {
    p = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
    pipelines.set(code, p);
  }
  return p;
}

/**
 * Run graph `g` ({ graph, lowered, outputs, inputs }) on `device`. Options:
 * plan (from src/plan.js), poison, extraNodeBytes (C5's sabotage: one buffer
 * outside the plan). Returns { status: 'ok' | 'did not fit', error?, values?,
 * peak }: values maps each output name to a Float32Array.
 */
export async function runOnGpu(device, g, { plan = null, poison = false, extraNodeBytes = 0 } = {}) {
  const { graph, lowered, outputs, inputs } = g;
  const tracker = new Tracker(device);
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const align4 = (n) => Math.ceil(n / 4) * 4;
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  let popped = false;
  const popScopes = async () => { popped = true; const invalid = await device.popErrorScope(); const oom = await device.popErrorScope(); return { invalid, oom }; };
  try {
    const bufs = plan
      ? plan.slots.map((s) => tracker.create('node', { size: s.bytes, usage }))
      : graph.nodes.map((n) => tracker.create('node', { size: nodeBytes(n.shape), usage }));
    if (extraNodeBytes) tracker.create('node', { size: extraNodeBytes, usage });
    const bufOf = (id) => (plan ? bufs[plan.slotOf[id]] : bufs[id]);

    for (const node of graph.nodes) {
      let data;
      if (node.op === 'input') data = Float32Array.from(inputs[node.attrs.name]);
      else if (node.op === 'const') {
        const v = node.attrs.value;
        data = new Float32Array(Math.max(1, size(node.shape)));
        if (typeof v === 'number') data.fill(v); else data.set(v);
      } else continue;
      device.queue.writeBuffer(bufOf(node.id), 0, data);
    }

    const encoder = device.createCommandEncoder();
    const dispatch = (code, buffers, params, grid) => {
      const p = pipeline(device, code);
      const pb = tracker.create('params', { size: align4(params.length * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(pb, 0, params);
      const entries = [...buffers, pb].map((buffer, binding) => ({ binding, resource: { buffer } }));
      const pass = encoder.beginComputePass();
      pass.setPipeline(p);
      pass.setBindGroup(0, device.createBindGroup({ layout: p.getBindGroupLayout(0), entries }));
      pass.dispatchWorkgroups(...grid);
      pass.end();
    };
    const fill = (s) => { const n = plan.slots[s].bytes / 4; dispatch(FILL, [bufs[s]], Uint32Array.of(n, NAN_BITS), grid1d(n)); };

    lowered.launches.forEach((l, i) => {
      if (poison && plan) for (const s of plan.releasesBefore[i]) fill(s);
      dispatch(l.code, [...l.inputs.map(bufOf), bufOf(l.node)], l.params, l.grid);
      if (poison && plan) for (const s of plan.releasesAfter[i]) fill(s);
    });

    const names = Object.keys(outputs);
    const offsets = [];
    let total = 0;
    for (const name of names) { offsets.push(total); total += nodeBytes(graph.nodes[outputs[name]].shape); }
    const staging = tracker.create('staging', { size: total, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    names.forEach((name, k) => encoder.copyBufferToBuffer(bufOf(outputs[name]), 0, staging, offsets[k], nodeBytes(graph.nodes[outputs[name]].shape)));
    device.queue.submit([encoder.finish()]);

    const { invalid, oom } = await popScopes();
    if (oom) return { status: 'did not fit', error: `out of memory: ${oom.message}`, peak: { ...tracker.peak } };
    if (invalid) throw new Error(`WebGPU validation error: ${invalid.message}`);
    await staging.mapAsync(GPUMapMode.READ);
    const all = staging.getMappedRange();
    const values = {};
    names.forEach((name, k) => { values[name] = Float32Array.from(new Float32Array(all, offsets[k], size(graph.nodes[outputs[name]].shape) || 1)); });
    staging.unmap();
    return { status: 'ok', values, peak: { ...tracker.peak } };
  } catch (error) {
    if (!popped) await popScopes().catch(() => {});
    if (error instanceof RangeError || /out of memory|OOM|lost/i.test(error.message)) {
      return { status: 'did not fit', error: error.message, peak: { ...tracker.peak } };
    }
    throw error;
  } finally {
    tracker.destroyAll();
  }
}

/** Elements whose float32 bit patterns differ between two output sets, and the elements compared. */
export function compareOutputs(a, b) {
  let differing = 0, compared = 0;
  for (const name of Object.keys(a)) {
    const x = new Uint32Array(a[name].buffer, a[name].byteOffset, a[name].length);
    const y = new Uint32Array(b[name].buffer, b[name].byteOffset, b[name].length);
    if (x.length !== y.length) { differing += Math.max(x.length, y.length); continue; }
    for (let i = 0; i < x.length; i++) { compared++; if (x[i] !== y[i]) differing++; }
  }
  return { differing, compared };
}
