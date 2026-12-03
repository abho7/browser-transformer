// Runs web/m2.html in headless Chrome with a throwaway profile and waits for
// its upload.
//
// usage: node tools/m2-gpu.js probe|run --profile <empty directory> [--chrome <path>]
//   probe  writes results/m2-adapter.json
//   run    writes results/m2-gpu.json

import { spawn } from 'node:child_process';
import { serve } from './serve.js';

const args = process.argv.slice(2);
const mode = args[0];
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const profile = opt('--profile');
const chrome = opt('--chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
if (!['probe', 'run'].includes(mode) || !profile) throw new Error('usage: node tools/m2-gpu.js probe|run --profile <dir>');

const file = mode === 'probe' ? 'm2-adapter.json' : 'm2-gpu.json';
const timeoutMs = mode === 'probe' ? 90e3 : 90 * 60e3;
const server = await serve({ allowedUploads: [file] });
const url = `http://127.0.0.1:${server.port}/web/m2.html?mode=${mode}`;
console.log(`serving on 127.0.0.1:${server.port}; opening ${url}`);

const browser = spawn(chrome, [
  '--headless=new', `--user-data-dir=${profile}`, '--no-first-run', '--no-default-browser-check',
  '--disable-extensions', '--disable-background-networking', '--disable-sync', '--disable-component-update', url,
], { stdio: ['ignore', 'ignore', 'pipe'] });
let stderr = '';
browser.stderr.on('data', (d) => { stderr += d; });

const outcome = await new Promise((resolve) => {
  const timer = setTimeout(() => resolve({ ok: false, why: `timed out after ${timeoutMs / 1000} s` }), timeoutMs);
  server.events.on('log', (t) => console.log(`[page] ${t}`));
  server.events.on('upload', (name, body) => {
    const j = JSON.parse(body);
    console.log(`[upload] results/${name}${j.done === false ? ' (partial)' : ''}`);
    if (mode === 'probe' || j.done) { clearTimeout(timer); resolve({ ok: !j.error, why: j.error }); }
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
