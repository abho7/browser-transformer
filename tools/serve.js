// A local server for the GPU checks: serves this repository's files read-only
// on 127.0.0.1, prints POST /log bodies, and accepts POST /results/<name> only
// for the file names it was started with. Node built-ins only.

import { createServer } from 'node:http';
import { readFile, writeFile, mkdir, rename } from 'node:fs/promises';
import { EventEmitter } from 'node:events';
import { join, normalize, extname } from 'node:path';

const ROOT = new URL('..', import.meta.url).pathname;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.txt': 'text/plain; charset=utf-8', '.css': 'text/css' };
const MAX_UPLOAD = 64 << 20;

/**
 * Start the server. Resolves to { port, events, close }; events emits ('upload', name, text) and ('log', text).
 * allowedCheckpoints: binary file names accepted at POST /checkpoints/<name>, written to checkpoints/.
 */
export function serve({ allowedUploads, allowedCheckpoints = [] }) {
  const events = new EventEmitter();
  const server = createServer(async (req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1');
    try {
      if (req.method === 'POST') {
        const chunks = [];
        let n = 0;
        for await (const c of req) { n += c.length; if (n > MAX_UPLOAD) throw new Error('upload too large'); chunks.push(c); }
        const cp = /^\/checkpoints\/([\w.-]+)$/.exec(url.pathname);
        if (cp) {
          if (!allowedCheckpoints.includes(cp[1])) { res.writeHead(403).end('upload not allowed'); return; }
          await mkdir(join(ROOT, 'checkpoints'), { recursive: true });
          await writeFile(join(ROOT, 'checkpoints', cp[1]), Buffer.concat(chunks));
          events.emit('checkpoint', cp[1]);
          res.end('ok');
          return;
        }
        const body = Buffer.concat(chunks).toString('utf8');
        if (url.pathname === '/log') { events.emit('log', body); res.end('ok'); return; }
        const m = /^\/results\/([\w.-]+)$/.exec(url.pathname);
        if (!m || !allowedUploads.includes(m[1])) { res.writeHead(403).end('upload not allowed'); return; }
        JSON.parse(body);
        // Atomic: a reader sees the old file or the new one, never a partial write.
        await writeFile(join(ROOT, 'results', `${m[1]}.tmp`), body);
        await rename(join(ROOT, 'results', `${m[1]}.tmp`), join(ROOT, 'results', m[1]));
        events.emit('upload', m[1], body);
        res.end('ok');
        return;
      }
      if (req.method !== 'GET') { res.writeHead(405).end(); return; }
      const rel = normalize(decodeURIComponent(url.pathname)).replace(/^\/+/, '');
      if (rel.startsWith('..') || rel.split('/').some((s) => s.startsWith('.'))) { res.writeHead(403).end(); return; }
      const data = await readFile(join(ROOT, rel));
      res.writeHead(200, { 'content-type': TYPES[extname(rel)] ?? 'application/octet-stream', 'cache-control': 'no-store' }).end(data);
    } catch (e) {
      if (!res.headersSent) res.writeHead(e.code === 'ENOENT' ? 404 : 500);
      res.end(String(e.message));
    }
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve({
    port: server.address().port, events, close: () => new Promise((r) => { server.closeAllConnections(); server.close(r); }),
  })));
}
