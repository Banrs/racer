// A minimal WebSocket server (RFC 6455) on Node's own modules, so the race server needs nothing but Node: the
// handshake on an HTTP server's 'upgrade', and unfragmented-or-fragmented binary/text messages (of maxPayload bytes
// and MAX_FRAMES frames at most: a peer that sends more is dropped), ping and close. No extensions (the browser
// offers permessage-deflate; it is simply not accepted). Every PING_MS the server pings each client (browsers answer
// by themselves, even in a hidden tab) and drops one it has not heard from in DEAD_MS: a link that dies without
// closing would otherwise hold its player for as long as TCP takes to give up.
//
//   const wss = new WebSocketServer({ server, path: '/net', maxPayload })
//   wss.on('connection', (ws, req) => { ws.send(bytes); ws.on('message', (data, binary) => ...); ws.on('close', ...) })
//   ws.readyState (ws.OPEN) · ws.bufferedAmount · ws.close() · ws.terminate() · wss.clients · wss.close()
import { EventEmitter } from 'node:events';
import { createHash } from 'node:crypto';

const GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';
const OPEN = 1, CLOSED = 3;
const PING_MS = 5000, DEAD_MS = 20000;
const MAX_CLIENTS = 64;         // connections at a time: more are refused before the handshake
const MAX_FRAMES = 64;          // the frames one message may come in (each is kept until the last: empty ones would pile up without end)

class Socket extends EventEmitter {
  constructor(sock, maxPayload) {
    super();
    this.sock = sock; this.maxPayload = maxPayload; this.readyState = OPEN; this.buf = Buffer.alloc(0); this.parts = null;
    this.heardAt = Date.now();
    sock.setNoDelay(true);
    sock.on('data', (d) => this._data(d));
    sock.on('close', () => this._closed());
    sock.on('error', (e) => this.emit('error', e));
  }
  get OPEN() { return OPEN; }
  get bufferedAmount() { return this.sock.writableLength; }

  send(data) {
    if (this.readyState !== OPEN) return;
    const binary = typeof data !== 'string', body = binary ? Buffer.from(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength) : Buffer.from(data);
    this._frame(binary ? 2 : 1, body);
  }
  close() {
    if (this.readyState !== OPEN) return;
    this._frame(8, Buffer.alloc(0));
    this.readyState = 2;
    this.sock.end();
  }
  terminate() { this.sock.destroy(); }

  _frame(op, body) {
    if (this.readyState !== OPEN || !this.sock.writable) return;
    const n = body.length, head = n < 126 ? Buffer.from([0x80 | op, n]) : n < 65536 ? Buffer.alloc(4) : Buffer.alloc(10);
    if (n >= 126) {
      head[0] = 0x80 | op;
      if (n < 65536) { head[1] = 126; head.writeUInt16BE(n, 2); } else { head[1] = 127; head.writeBigUInt64BE(BigInt(n), 2); }
    }
    this.sock.write(Buffer.concat([head, body]));
  }
  _data(d) {
    if (this.readyState !== OPEN) return;                  // (closed on our side: nothing it sends counts, and DEAD_MS runs)
    this.heardAt = Date.now();
    this.buf = this.buf.length ? Buffer.concat([this.buf, d]) : d;
    while (this.readyState === OPEN) {
      const b = this.buf;
      if (b.length < 2) return;
      const fin = b[0] & 0x80, op = b[0] & 0x0f, masked = b[1] & 0x80;
      let n = b[1] & 0x7f, at = 2;
      if (n === 126) { if (b.length < 4) return; n = b.readUInt16BE(2); at = 4; } else if (n === 127) { if (b.length < 10) return; n = Number(b.readBigUInt64BE(2)); at = 10; }
      if (!masked || n > this.maxPayload || (op >= 8 && (!fin || n > 125))) { this.terminate(); return; }   // clients must mask; control frames unfragmented & <=125 B
      if (b.length < at + 4 + n) return;
      const mask = b.subarray(at, at + 4), body = Buffer.from(b.subarray(at + 4, at + 4 + n));
      for (let i = 0; i < n; i++) body[i] ^= mask[i & 3];
      this.buf = b.subarray(at + 4 + n);
      if (op === 8) { this.close(); return; }
      if (op === 9) { this._frame(10, body); continue; }
      if (op === 10) continue;
      if (op === 1 || op === 2) {
        if (this.parts) { this.terminate(); return; }
        this.parts = { binary: op === 2, list: [body], size: n };
      } else if (op === 0 && this.parts) { this.parts.list.push(body); this.parts.size += n; }
      else { this.terminate(); return; }
      if (this.parts.size > this.maxPayload || this.parts.list.length > MAX_FRAMES) { this.terminate(); return; }
      if (fin) { const p = this.parts; this.parts = null; this.emit('message', p.list.length === 1 ? p.list[0] : Buffer.concat(p.list), p.binary); }
    }
  }
  _closed() {
    if (this.readyState === CLOSED) return;
    this.readyState = CLOSED;
    this.emit('close');
  }
}

class WebSocketServer extends EventEmitter {
  constructor({ server, path, maxPayload = 1 << 20 }) {
    super();
    this.clients = new Set();
    this.server = server;
    this.onUpgrade = (req, sock, head) => {
      let pathname = null;
      try { pathname = new URL(req.url, 'http://x').pathname; } catch { /* malformed URL */ }
      const key = req.headers['sec-websocket-key'];
      if (pathname !== path || !key || req.headers.upgrade?.toLowerCase() !== 'websocket' || this.clients.size >= MAX_CLIENTS) { sock.destroy(); return; }
      const accept = createHash('sha1').update(key + GUID).digest('base64');
      sock.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`);
      const ws = new Socket(sock, maxPayload);
      this.clients.add(ws);
      ws.on('close', () => this.clients.delete(ws));
      this.emit('connection', ws, req);
      if (head?.length) ws._data(head);
    };
    server.on('upgrade', this.onUpgrade);
    this.pinger = setInterval(() => {
      for (const ws of this.clients) if (Date.now() - ws.heardAt > DEAD_MS) ws.terminate(); else ws._frame(9, Buffer.alloc(0));
    }, PING_MS);
    this.pinger.unref();
  }
  close() { clearInterval(this.pinger); this.server.off('upgrade', this.onUpgrade); }
}

export { WebSocketServer };
