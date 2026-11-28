#!/usr/bin/env node
// Alpenglow race server: serves the game and runs its network races (server/room.mjs).
//
//   npm run serve -- [--port 8642] [--grid-size 20] [--lan | --tailscale | --cert <file> --key <file>]
//   --grid-size: the lobby's grid size to begin with: the drivers and AI rivals up to this many cars (0: drivers only)
//
//   (none)        plain HTTP on every interface. Fine on this machine (http://localhost:8642); other machines
//                 need HTTPS, since browsers only give WebGPU to secure pages.
//   --lan         HTTPS on every interface with server/certs/cert.pem and key.pem (made with mkcert; see
//                 docs/MULTIPLAYER.md, "Hosting").
//   --tailscale   plain HTTP on 127.0.0.1 only, behind `tailscale serve`, which adds HTTPS on the machine's ts.net name.
//   --cert/--key  HTTPS with these files.
import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { WebSocketServer } from 'ws';
import { KIND, decode } from '../src/net/protocol.js';
import { Room } from './room.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const GAME = path.join(ROOT, 'Alpenglow.html');

function options(argv) {
  const o = { port: 8642, bind: '0.0.0.0', cert: null, key: null, quiet: false, gridSize: 20 };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--port') o.port = +argv[++i];
    else if (a === '--lan') { o.cert = path.join(ROOT, 'server/certs/cert.pem'); o.key = path.join(ROOT, 'server/certs/key.pem'); }
    else if (a === '--tailscale') o.bind = '127.0.0.1';
    else if (a === '--cert') o.cert = argv[++i];
    else if (a === '--key') o.key = argv[++i];
    else if (a === '--quiet') o.quiet = true;
    else if (a === '--grid-size') o.gridSize = +argv[++i];
    else throw new Error(`unknown option ${a}`);
  }
  return o;
}

function serveGame(req, res) {
  const url = new URL(req.url, 'http://x');
  if (req.method !== 'GET' || (url.pathname !== '/' && url.pathname !== '/Alpenglow.html')) { res.writeHead(404).end(); return; }
  fs.stat(GAME, (err, st) => {
    if (err) { res.writeHead(500, { 'content-type': 'text/plain' }).end('Alpenglow.html is missing: run npm run build'); return; }
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'content-length': st.size, 'cache-control': 'no-cache' });
    fs.createReadStream(GAME).pipe(res);
  });
}

// A connection from this machine itself (its player is the host player). Through a proxy on this machine
// (tailscale serve) every player arrives from loopback: the forwarding headers tell them apart.
function fromThisMachine(req) {
  const a = req.socket.remoteAddress || '';
  const loop = a === '127.0.0.1' || a === '::1' || a === '::ffff:127.0.0.1';
  return loop && !req.headers['x-forwarded-for'] && !req.headers['tailscale-user-login'];
}

// Start a server; resolves with { port, close() } once it listens.
function startServer(o) {
  const log = o.quiet ? () => {} : (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
  const tls = o.cert && o.key;
  if (tls && !(fs.existsSync(o.cert) && fs.existsSync(o.key))) throw new Error(`certificate files not found: ${o.cert}, ${o.key}`);
  const server = tls ? https.createServer({ cert: fs.readFileSync(o.cert), key: fs.readFileSync(o.key) }, serveGame) : http.createServer(serveGame);
  const room = new Room({ log, defaults: { gridSize: o.gridSize ?? 20 }, name: os.hostname() });
  const wss = new WebSocketServer({ server, path: '/net', maxPayload: 1 << 16 });
  wss.on('connection', (ws, req) => {
    ws.binaryType = 'nodebuffer';
    const player = room.join({
      send: (bytes) => { if (ws.readyState === ws.OPEN) ws.send(bytes); },
      close: () => ws.close(),
      get buffered() { return ws.bufferedAmount; },
    }, { local: fromThisMachine(req) });
    ws.on('message', (data, binary) => {
      const m = binary ? decode(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)) : null;
      if (m?.kind === KIND.JSON) room.message(player, m.msg);
      else if (m?.kind === KIND.CAR) room.carState(player, m.t, m.rec);
    });
    ws.on('close', () => room.leave(player));
    ws.on('error', () => ws.close());
  });
  return new Promise((resolve) => server.listen(o.port, o.bind, () => {
    const port = server.address().port, scheme = tls ? 'https' : 'http';
    log(`Alpenglow server on ${scheme}://localhost:${port}/`);
    if (o.bind !== '127.0.0.1') {
      for (const list of Object.values(os.networkInterfaces())) {
        for (const a of list || []) if (a.family === 'IPv4' && !a.internal) log(`  join from another machine: ${scheme}://${a.address}:${port}/`);
      }
      if (!tls) log('  (plain HTTP: other machines get no WebGPU; start with --lan or --tailscale for them)');
    }
    resolve({ port, room, close: () => new Promise((r) => { for (const c of wss.clients) c.terminate(); wss.close(); server.close(r); }) });
  }));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try { await startServer(options(process.argv.slice(2))); } catch (e) { console.error('server: ' + e.message); process.exit(1); }
}

export { startServer };
