// Alpenglow race server: serves the game and runs its network races (server/room.mjs). Node only, no packages.
// Started from the repository (server/main.mjs, `npm run serve`) or from the game file itself (server/standalone.mjs,
// the command on the Multiplayer › Host a race page).
//
//   startServer({ game, build, port = 8642, bind = '0.0.0.0', cert, key, quiet, gridSize }) -> { port, room, close() }
//   game: the Alpenglow.html file to serve · build: its version (players with another one are turned away)
//
//   GET /         the game
//   GET /status   { app: 'alpenglow', protocol, build, name, port, join: ['address:port', ...], players, state } (CORS open:
//                 a game page on this machine asks whether a server runs here)
//   /net          the race's WebSocket
import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import os from 'node:os';
import { pipeline } from 'node:stream';
import { createGzip } from 'node:zlib';
import { KIND, PROTOCOL, decode } from '../src/net/protocol.js';
import { MAX_CARS } from '../src/core/limits.js';
import { Room } from './room.mjs';
import { WebSocketServer } from './ws.mjs';

function options(argv, o = {}) {
  o = { port: 8642, bind: '0.0.0.0', cert: null, key: null, quiet: false, gridSize: MAX_CARS, ...o };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--port') o.port = +argv[++i];
    else if (a === '--tailscale') o.bind = '127.0.0.1';
    else if (a === '--cert') o.cert = argv[++i];
    else if (a === '--key') o.key = argv[++i];
    else if (a === '--quiet') o.quiet = true;
    else if (a === '--grid-size') o.gridSize = +argv[++i];
    else throw new Error(`unknown option ${a}`);
  }
  if (!!o.cert !== !!o.key) throw new Error('--cert and --key must be given together');
  if (!Number.isInteger(o.port) || o.port < 0 || o.port > 65535) throw new Error(`invalid port: ${o.port}`);
  if (!Number.isInteger(o.gridSize) || o.gridSize < 0 || o.gridSize > MAX_CARS) throw new Error(`invalid grid size: ${o.gridSize}`);
  return o;
}

// This machine's addresses on its networks (what other players type to join).
function lanAddresses() {
  const out = [];
  for (const list of Object.values(os.networkInterfaces())) for (const a of list || []) if (a.family === 'IPv4' && !a.internal) out.push(a.address);
  return out;
}

// A connection from this machine itself (its player is the host player). Through a proxy on this machine
// (tailscale serve) every player arrives from loopback: the forwarding headers tell them apart.
function fromThisMachine(req) {
  const a = req.socket.remoteAddress || '';
  const loop = a === '127.0.0.1' || a === '::1' || a === '::ffff:127.0.0.1';
  return loop && !req.headers['x-forwarded-for'] && !req.headers['tailscale-user-login'];
}

// Prefer an explicit gzip weight to the wildcard when both are offered.
function acceptsGzip(header = '') {
  let wildcard = false;
  for (const item of header.split(',')) {
    const [coding, weight = '1'] = item.trim().toLowerCase().split(/\s*;\s*q\s*=\s*/);
    if (coding === 'gzip') return Number(weight) > 0;
    if (coding === '*') wildcard = Number(weight) > 0;
  }
  return wildcard;
}

// Start a server; resolves with { port, room, close() } once it listens.
function startServer(o) {
  const log = o.quiet ? () => {} : (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
  if (!!o.cert !== !!o.key) throw new Error('cert and key must be given together');
  const tls = !!o.cert;
  if (tls && !(fs.existsSync(o.cert) && fs.existsSync(o.key))) throw new Error(`certificate files not found: ${o.cert}, ${o.key}`);
  const room = new Room({ log, defaults: { gridSize: o.gridSize ?? MAX_CARS }, name: os.hostname(), build: o.build });
  let port = 0;
  const status = () => ({ app: 'alpenglow', protocol: PROTOCOL, build: o.build, name: room.name, port, join: room.joinAt, players: room.players.filter((p) => p.greeted).length, state: room.state });
  const serve = (req, res) => {
    const path = new URL(req.url, 'http://x').pathname;
    const open = { 'access-control-allow-origin': '*', 'access-control-allow-private-network': 'true', 'cache-control': 'no-cache' };
    if (req.method === 'OPTIONS') { res.writeHead(204, open).end(); return; }
    if (req.method !== 'GET') { res.writeHead(405).end(); return; }
    if (path === '/status') { res.writeHead(200, { ...open, 'content-type': 'application/json' }).end(JSON.stringify(status())); return; }
    if (path !== '/' && path !== '/Alpenglow.html') { res.writeHead(404).end(); return; }
    fs.stat(o.game, (err, st) => {
      if (err) { res.writeHead(500, { 'content-type': 'text/plain' }).end(`${o.game} is missing`); return; }
      const tag = 'W/"' + st.size + '-' + st.mtimeMs + '"';
      const headers = { etag: tag, vary: 'Accept-Encoding', 'cache-control': 'no-cache' };
      const matches = (req.headers['if-none-match'] || '').split(',').map(value => value.trim().replace(/^W\//, ''));
      if (matches.includes('*') || matches.includes(tag.slice(2))) { res.writeHead(304, headers).end(); return; }
      headers['content-type'] = 'text/html; charset=utf-8';
      const gzip = acceptsGzip(req.headers['accept-encoding']);
      if (gzip) headers['content-encoding'] = 'gzip';
      else headers['content-length'] = st.size;
      res.writeHead(200, headers);
      const source = fs.createReadStream(o.game);
      const streams = gzip ? [source, createGzip({ level: 1 }), res] : [source, res];
      pipeline(streams, err => { if (err && err.code !== 'ERR_STREAM_PREMATURE_CLOSE') log(err.message); });
    });
  };
  const server = tls ? https.createServer({ cert: fs.readFileSync(o.cert), key: fs.readFileSync(o.key) }, serve) : http.createServer(serve);
  const wss = new WebSocketServer({ server, path: '/net', maxPayload: 1 << 16 });
  wss.on('connection', (ws, req) => {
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
    ws.on('error', () => ws.terminate());
  });
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(o.port, o.bind, () => {
      port = server.address().port;
      const scheme = tls ? 'https' : 'http';
      room.joinAt = o.bind === '127.0.0.1' ? [] : lanAddresses().map((a) => `${a}:${port}`);
      log(`Alpenglow server running (port ${port}). Keep this window open; close it to stop the server.`);
      log(`  on this computer: open the game, Multiplayer, Connect (or ${scheme}://localhost:${port}/)`);
      for (const a of room.joinAt) log(`  other players on your network: Multiplayer, Server ${a}, Connect`);
      resolve({ port, room, close: () => new Promise((r) => { for (const c of wss.clients) c.terminate(); wss.close(); server.close(r); }) });
    });
  });
}

export { startServer, options };
