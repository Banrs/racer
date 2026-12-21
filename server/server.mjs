// Alpenglow race server: serves the game and runs its network races (server/room.mjs). Node only, no packages.
// Started from the repository (server/main.mjs, `npm run serve`) or from the game file itself (the bootstrap
// serverBlock in tools/build.mjs writes into it: the command on the Multiplayer › Host a race page).
//
//   startServer({ game, build, port = 8642, bind = '0.0.0.0', cert, key, quiet, gridSize }) -> { port, room, close() }
//   game: the Alpenglow.html file to serve · build: the running game's version (players with another one are turned away)
//   run(argv, defaults): options() and startServer() for a command line, which exits with the reason if it cannot start
//
//   GET /         the game (HEAD too)
//   GET /status   { app: 'alpenglow', protocol, build, name, port, players, state } (CORS open: a game page on this
//                 machine asks whether a server runs here)
//   /net          the race's WebSocket
import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import os from 'node:os';
import { pipeline } from 'node:stream';
import { createGzip } from 'node:zlib';
import { KIND, PROTOCOL, decode } from '../src/net/protocol.js';
import { Room } from './room.mjs';
import { WebSocketServer } from './ws.mjs';

// What one connection may say in a second, by kind of message: the rest is not read. A driver's machine sends at most 120
// states and a handful of the others; the room is for all it sent while its link stood still, which arrives at once.
const MOST = { [KIND.JSON]: 60, [KIND.CAR]: 600 };
const HELLO_MS = 10000;         // a connection that has not joined by then is dropped (one that was turned away never will)

function options(argv, o = {}) {
  o = { port: 8642, bind: '0.0.0.0', cert: null, key: null, quiet: false, gridSize: 20, ...o };
  const intArg = (flag, val, lo, hi) => {
    const n = Number(val);
    if (val === undefined || !Number.isInteger(n) || n < lo || n > hi) throw new Error(`invalid ${flag}: ${val}`);
    return n;
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--port') o.port = intArg('--port', argv[++i], 0, 65535);
    else if (a === '--tailscale') o.bind = '127.0.0.1';
    else if (a === '--cert') o.cert = argv[++i];
    else if (a === '--key') o.key = argv[++i];
    else if (a === '--quiet') o.quiet = true;
    else if (a === '--grid-size') o.gridSize = intArg('--grid-size', argv[++i], 0, 20);
    else throw new Error(`unknown option ${a}`);
  }
  if (!o.cert !== !o.key) throw new Error('--cert and --key go together');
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
  const tls = o.cert && o.key;
  if (tls && !(fs.existsSync(o.cert) && fs.existsSync(o.key))) throw new Error(`certificate files not found: ${o.cert}, ${o.key}`);
  // the version of the game file served now (cached by its time stamp): after a rebuild it is newer than the running one
  let served = { mtime: -1, build: o.build };
  const servedBuild = () => {
    if (!o.game) return o.build;
    try {
      const st = fs.statSync(o.game);
      if (st.mtimeMs !== served.mtime) served = { mtime: st.mtimeMs, build: /const __BUILD = '([0-9a-f]+)';/.exec(fs.readFileSync(o.game, 'utf8'))?.[1] ?? o.build };
    } catch { /* keep the last */ }
    return served.build;
  };
  const room = new Room({ log, defaults: { gridSize: o.gridSize ?? 20 }, name: os.hostname(), build: o.build, served: servedBuild });
  let port = 0;
  const status = () => ({ app: 'alpenglow', protocol: PROTOCOL, build: o.build, name: room.name, port, players: room.players.filter((p) => p.greeted).length, state: room.state });
  const serve = (req, res) => {
    let path = null;
    try { path = new URL(req.url, 'http://x').pathname; } catch { /* malformed URL */ }
    if (!path) { res.writeHead(400).end(); return; }
    const open = { 'access-control-allow-origin': '*', 'access-control-allow-private-network': 'true', 'cache-control': 'no-cache' };
    if (req.method === 'OPTIONS') { res.writeHead(204, open).end(); return; }
    if (req.method !== 'GET' && req.method !== 'HEAD') { res.writeHead(405, { allow: 'GET, HEAD, OPTIONS' }).end(); return; }
    if (path === '/status') { res.writeHead(200, { ...open, 'content-type': 'application/json' }).end(JSON.stringify(status())); return; }
    if (!o.game || (path !== '/' && path !== '/Alpenglow.html')) { res.writeHead(404).end(); return; }
    fs.stat(o.game, (err, st) => {
      if (err) { res.writeHead(500, { 'content-type': 'text/plain' }).end('Alpenglow.html is missing'); return; }
      const tag = 'W/"' + st.size + '-' + st.mtimeMs + '"';
      const headers = { etag: tag, vary: 'Accept-Encoding', 'cache-control': 'no-cache' };
      const matches = (req.headers['if-none-match'] || '').split(',').map(value => value.trim().replace(/^W\//, ''));
      if (matches.includes('*') || matches.includes(tag.slice(2))) { res.writeHead(304, headers).end(); return; }
      headers['content-type'] = 'text/html; charset=utf-8';
      const gzip = acceptsGzip(req.headers['accept-encoding']);
      if (gzip) headers['content-encoding'] = 'gzip';
      else headers['content-length'] = st.size;
      res.writeHead(200, headers);
      if (req.method === 'HEAD') { res.end(); return; }
      const source = fs.createReadStream(o.game);
      const streams = gzip ? [source, createGzip({ level: 1 }), res] : [source, res];
      pipeline(streams, err => { if (err && err.code !== 'ERR_STREAM_PREMATURE_CLOSE') log(err.message); });
    });
  };
  const server = tls ? https.createServer({ cert: fs.readFileSync(o.cert), key: fs.readFileSync(o.key) }, serve) : http.createServer(serve);
  const wss = new WebSocketServer({ server, path: '/net', maxPayload: 1 << 16 });
  wss.on('connection', (ws, req) => {
    const player = room.join({
      // (a peer that lets 1 MB pile up has stalled: dropped, rather than queue for it without end)
      send: (bytes) => { if (ws.readyState !== ws.OPEN) return; if (ws.bufferedAmount > 1 << 20) ws.terminate(); else ws.send(bytes); },
      close: () => ws.close(),
      get buffered() { return ws.bufferedAmount; },
    }, { local: fromThisMachine(req) });
    setTimeout(() => { if (!player.greeted) ws.terminate(); }, HELLO_MS).unref();
    let second = 0, left;
    ws.on('message', (data, binary) => {
      const t = Date.now();
      if (Math.abs(t - second) >= 1000) { second = t; left = { ...MOST }; }
      if (!(left[data[0]]-- > 0)) return;
      const m = binary ? decode(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)) : null;
      // (a message the room trips over drops its sender, not the room)
      try {
        if (m?.kind === KIND.JSON) room.message(player, m.msg);
        else if (m?.kind === KIND.CAR) room.carState(player, m.t, m.rec);
      } catch (e) { log('bad message from a player: ' + e.message); ws.terminate(); }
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
      resolve({ port, room, close: () => new Promise((r) => { room._end(); for (const c of wss.clients) c.close(); wss.close(); server.close(r); }) });
    });
  });
}

// For a command line: start, or say why not and exit.
async function run(argv, defaults) {
  try { await startServer(options(argv, defaults)); } catch (e) {
    console.error(e.code === 'EADDRINUSE' ? 'A server is already running on this port (another window?).' : 'server: ' + e.message);
    process.exit(1);
  }
}

export { startServer, options, run };
