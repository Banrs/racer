#!/usr/bin/env node
// Local dev server for visual work: serves the repository and accepts the captures and lap files the page's
// developer hooks post to /__save (app.sheet, app.film, hotlap-best.json), writing them under shots/.
//
//   node tools/devserver.mjs [--port 8650]        then open http://localhost:8650/Alpenglow.html
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const argPort = process.argv.indexOf('--port');
const rawPort = argPort > 0 ? process.argv[argPort + 1] : undefined;
const port = argPort > 0 ? Number(rawPort) : 8650;
if (!Number.isInteger(port) || port < 0 || port > 65535) throw new Error(`invalid --port: ${rawPort}`);
const shots = path.join(root, 'shots');
const MAX_SAVE_BYTES = 32 << 20;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg', '.css': 'text/css', '.woff2': 'font/woff2' };

function safeResolve(urlPath) {
  let decoded;
  try { decoded = decodeURIComponent(urlPath === '/' ? '/Alpenglow.html' : urlPath); } catch { return null; }
  if (decoded.includes('\\') || decoded.includes('\0') || decoded.split('/').includes('..')) return null;
  const file = path.resolve(root, '.' + path.posix.normalize('/' + decoded));
  const rel = path.relative(root, file);
  if (!rel || rel.startsWith('..') || path.isAbsolute(rel)) return null;
  return file;
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url, 'http://localhost');
  if (req.method === 'POST' && url.pathname === '/__save') {
    let name = (url.searchParams.get('name') || 'shot').replace(/[^\w.-]/g, '_').replace(/^\.+/, '');
    if (!name) name = 'shot';
    const file = path.join(shots, /\.\w+$/.test(name) ? name : name + '.png');
    const chunks = [];
    let total = 0, aborted = false;
    req.on('error', () => { aborted = true; res.destroy(); });
    req.on('data', (c) => {
      if (aborted) return;
      total += c.length;
      if (total > MAX_SAVE_BYTES) {
        aborted = true;
        res.statusCode = 413;
        res.end('payload too large');
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => {
      if (aborted) return;
      fs.mkdirSync(shots, { recursive: true });
      fs.writeFileSync(file, Buffer.concat(chunks));
      res.end('saved ' + path.relative(root, file));
    });
    return;
  }
  const file = safeResolve(url.pathname);
  if (!file) { res.statusCode = 400; res.end('bad path'); return; }
  if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.statusCode = 404; res.end('not found'); return; }
  res.setHeader('Content-Type', TYPES[path.extname(file)] || 'application/octet-stream');
  res.setHeader('Cache-Control', 'no-store');
  fs.createReadStream(file).pipe(res);
});

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  server.listen(port, '127.0.0.1', () => console.log(`dev server on http://127.0.0.1:${server.address().port}/Alpenglow.html (captures -> shots/)`));
}

export { safeResolve, server };
