#!/usr/bin/env node
// Local dev server for visual work: serves the repository and accepts the captures and lap files the page's
// developer hooks post to /__save (app.sheet, app.film, hotlap-best.json), writing them under shots/.
//
//   node tools/devserver.mjs [--port 8650]        then open http://localhost:8650/Alpenglow.html
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');
const argPort = process.argv.indexOf('--port');
const port = argPort > 0 ? +process.argv[argPort + 1] : 8650;
const shots = path.join(root, 'shots');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg', '.css': 'text/css', '.woff2': 'font/woff2' };

http.createServer((req, res) => {
  const url = new URL(req.url, 'http://localhost');
  if (req.method === 'POST' && url.pathname === '/__save') {
    const name = (url.searchParams.get('name') || 'shot').replace(/[^\w.-]/g, '_');
    const file = path.join(shots, /\.\w+$/.test(name) ? name : name + '.png');
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      fs.mkdirSync(shots, { recursive: true });
      fs.writeFileSync(file, Buffer.concat(chunks));
      res.end('saved ' + path.relative(root, file));
    });
    return;
  }
  const rel = decodeURIComponent(url.pathname === '/' ? '/Alpenglow.html' : url.pathname);
  const file = path.join(root, rel);
  if (!file.startsWith(root) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.statusCode = 404; res.end('not found'); return; }
  res.setHeader('Content-Type', TYPES[path.extname(file)] || 'application/octet-stream');
  res.setHeader('Cache-Control', 'no-store');
  fs.createReadStream(file).pipe(res);
}).listen(port, '127.0.0.1', () => console.log(`dev server on http://localhost:${port}/Alpenglow.html (captures -> shots/)`));
