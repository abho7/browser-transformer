// Runs web/m3.html in headless Chrome with a throwaway profile, in one mode,
// and waits for its final upload.
//
// usage: node tools/m3-gpu.js d4|d5|d6|train --profile <empty directory> [--chrome <path>]

import { spawn } from 'node:child_process';
import { serve } from './serve.js';

const args = process.argv.slice(2);
const mode = args[0];
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const profile = opt('--profile');
const chrome = opt('--chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
const FILES = { d4: 'm3-d4.json', d4a1: 'm3-d4-amendment-1.json', d5: 'm3-d5.json', d6: 'm3-d6.json', train: 'm3-train.json' };
if (!FILES[mode] || !profile) throw new Error('usage: node tools/m3-gpu.js d4|d4a1|d5|d6|train --profile <dir>');
if (mode === 'd4') throw new Error('D4 under the original criteria has run (results/m3-d4.json, kept); amendment 1 re-runs it as d4a1');

const server = await serve({
  allowedUploads: [FILES[mode], 'm3-error.json'],
  allowedCheckpoints: mode === 'train' ? ['m3-peak-0.0005.f32', 'm3-peak-0.001.f32', 'm3-peak-0.002.f32'] : [],
});
const url = `http://127.0.0.1:${server.port}/web/m3.html?mode=${mode}`;
console.log(`serving on 127.0.0.1:${server.port}; opening ${url}`);
const browser = spawn(chrome, [
  '--headless=new', `--user-data-dir=${profile}`, '--no-first-run', '--no-default-browser-check',
  '--disable-extensions', '--disable-background-networking', '--disable-sync', '--disable-component-update', url,
], { stdio: ['ignore', 'ignore', 'pipe'] });
let stderr = '';
browser.stderr.on('data', (d) => { stderr += d; });

const timeoutMs = 4 * 3600e3;
const outcome = await new Promise((resolve) => {
  const timer = setTimeout(() => resolve({ ok: false, why: `timed out after ${timeoutMs / 1000} s` }), timeoutMs);
  server.events.on('log', (t) => console.log(`[page] ${t}`));
  server.events.on('checkpoint', (name) => console.log(`[checkpoint] checkpoints/${name}`));
  server.events.on('upload', (name, body) => {
    const j = JSON.parse(body);
    if (j.done) { clearTimeout(timer); console.log(`[upload] results/${name}`); resolve({ ok: !j.error, why: j.error }); }
  });
  browser.on('exit', (code, signal) => { clearTimeout(timer); resolve({ ok: false, why: `Chrome exited (code ${code}, signal ${signal})` }); });
});
browser.kill('SIGTERM');
await server.close();
if (!outcome.ok) {
  console.error(`FAILED: ${outcome.why}`);
  if (stderr) console.error(`Chrome stderr (last 2000 chars):\n${stderr.slice(-2000)}`);
  process.exit(1);
}
console.log('done');
