// Training on WebGPU (browser only): one planned set of buffers for the step
// graph, built once; parameters and optimizer state stay on the GPU, copied
// from each step's outputs back into its inputs. Bind groups and launch
// parameters are built once and reused every step. All launches of a step
// are dispatched in one compute pass, in order (WebGPU makes each dispatch's
// storage writes visible to the next).

import { size } from '../vendor/tensor-compiler-webgpu/src/ir/shapes.js';
import { plan } from './plan.js';
import { nodeBytes } from './plan.js';
import { stateMap } from './train-step.js';
import { runOnGpu } from './gpu-run.js';

const pipelines = new Map();
function pipeline(device, code) {
  let p = pipelines.get(code);
  if (!p) {
    p = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
    pipelines.set(code, p);
  }
  return p;
}

export class GpuTrainer {
  /** `step` from buildTrainStep; `codeFor(launch)` may replace a kernel's WGSL (sabotage checks only). */
  constructor(device, step, { codeFor } = {}) {
    this.device = device;
    this.step = step;
    const { graph, lowered, pinned } = step;
    this.plan = plan(graph, lowered, pinned);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    device.pushErrorScope('validation');
    this.buffers = this.plan.slots.map((s) => device.createBuffer({ size: s.bytes, usage }));
    this.inputId = Object.fromEntries(graph.inputs().map((n) => [n.attrs.name, n.id]));
    for (const node of graph.nodes) {
      if (node.op !== 'const') continue;
      const v = node.attrs.value;
      const data = new Float32Array(Math.max(1, size(node.shape)));
      if (typeof v === 'number') data.fill(v); else data.set(v);
      device.queue.writeBuffer(this.bufOf(node.id), 0, data);
    }
    this.write(step.cotangent, [1]);
    this.launches = lowered.launches.map((l) => {
      const p = pipeline(device, codeFor ? codeFor(l) : l.code);
      const params = device.createBuffer({ size: Math.ceil(l.params.length * 4 / 4) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(params, 0, l.params);
      const entries = [...l.inputs.map((id) => this.bufOf(id)), this.bufOf(l.node), params].map((buffer, binding) => ({ binding, resource: { buffer } }));
      return { pipeline: p, bindGroup: device.createBindGroup({ layout: p.getBindGroupLayout(0), entries }), grid: l.grid, params };
    });
    this.copies = stateMap(step.names).map(([inp, out]) => [this.bufOf(this.inputId[inp]), this.bufOf(step.outputs[out]), nodeBytes(graph.nodes[step.outputs[out]].shape)]);
    this.lossStaging = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.ready = device.popErrorScope().then((e) => { if (e) throw new Error(`WebGPU validation error: ${e.message}`); });
  }

  bufOf(id) { return this.buffers[this.plan.slotOf[id]]; }

  /** Write an input by name. */
  write(name, values) {
    const id = this.inputId[name];
    if (id === undefined) throw new Error(`no input '${name}'`);
    this.device.queue.writeBuffer(this.bufOf(id), 0, Float32Array.from(values));
  }

  /** Write parameters, moments and beta powers (keys as the step's input names). */
  setState(state) { for (const [inp] of stateMap(this.step.names)) this.write(inp, state[inp]); }

  /** Read node values: entries are input names (prefix 'in:') or output names. Returns Float32Arrays. */
  async read(names) {
    const { graph, outputs } = this.step;
    const ids = names.map((n) => (n.startsWith('in:') ? this.inputId[n.slice(3)] : outputs[n]));
    let total = 0;
    const offsets = ids.map((id) => { const o = total; total += nodeBytes(graph.nodes[id].shape); return o; });
    const staging = this.device.createBuffer({ size: Math.max(4, total), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    ids.forEach((id, k) => enc.copyBufferToBuffer(this.bufOf(id), 0, staging, offsets[k], nodeBytes(graph.nodes[id].shape)));
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const all = staging.getMappedRange();
    const out = Object.fromEntries(names.map((n, k) => [n, Float32Array.from(new Float32Array(all, offsets[k], size(graph.nodes[ids[k]].shape)))]));
    staging.unmap();
    staging.destroy();
    return out;
  }

  /** The current state (inputs), as Float32Arrays keyed by input name. */
  async readState() {
    const names = stateMap(this.step.names).map(([inp]) => `in:${inp}`);
    const r = await this.read(names);
    return Object.fromEntries(Object.entries(r).map(([k, v]) => [k.slice(3), v]));
  }

  /**
   * One step on batch { x, y } at learning rate lr. Returns { loss, lr32, ms }:
   * ms from before the batch upload to onSubmittedWorkDone (encoding included).
   */
  async stepOnce({ x, y }, lr) {
    await this.ready;
    const t0 = performance.now();
    const lr32 = Math.fround(lr);
    this.write('x', x);
    this.write('y', y);
    this.write('lr', [lr32]);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (const l of this.launches) {
      pass.setPipeline(l.pipeline);
      pass.setBindGroup(0, l.bindGroup);
      pass.dispatchWorkgroups(...l.grid);
    }
    pass.end();
    for (const [dst, src, bytes] of this.copies) enc.copyBufferToBuffer(src, 0, dst, 0, bytes);
    enc.copyBufferToBuffer(this.bufOf(this.step.outputs.loss), 0, this.lossStaging, 0, 4);
    this.device.queue.submit([enc.finish()]);
    await this.device.queue.onSubmittedWorkDone();
    const ms = performance.now() - t0;
    await this.lossStaging.mapAsync(GPUMapMode.READ);
    const loss = new Float32Array(this.lossStaging.getMappedRange().slice(0))[0];
    this.lossStaging.unmap();
    return { loss, lr32, ms };
  }

  destroy() {
    for (const b of this.buffers) b.destroy();
    for (const l of this.launches) l.params.destroy();
    this.lossStaging.destroy();
  }
}

/**
 * Per-target negative log-likelihood of `params` (Float32Arrays by name) on
 * windows of token ids, on the GPU, `B` windows at a time. `ev` from
 * buildEvalGraph(V, B, cfg) with its plan in ev.plan. Returns Float64Array per window.
 */
export async function gpuWindowNll(device, ev, params, seqs, encode) {
  const B = ev.B;
  const out = [];
  for (let i = 0; i < seqs.length; i += B) {
    const chunk = seqs.slice(i, i + B);
    if (chunk.length !== B) throw new Error(`evaluation windows (${seqs.length}) not a multiple of ${B}`);
    const { x, y } = encode(chunk);
    const r = await runOnGpu(device, { graph: ev.graph, lowered: ev.lowered, outputs: ev.outputs, inputs: { ...params, x, y } }, { plan: ev.plan });
    if (r.status !== 'ok') throw new Error(`evaluation: ${r.status} ${r.error ?? ''}`);
    const T = r.values.nll.length / B;
    for (let b = 0; b < B; b++) out.push(Float64Array.from(r.values.nll.subarray(b * T, (b + 1) * T)));
  }
  return out;
}
