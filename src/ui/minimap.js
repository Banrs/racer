// HUD minimap (full circuit and zoomed heading-up modes), corner call-out lookup, and intro circuit SVG.
import { clamp } from '../core/math.js';

const disc = (c, x, y, r, fill) => { c.fillStyle = fill; c.beginPath(); c.arc(x, y, r, 0, 6.2832); c.fill(); };

function createMinimap(canvas) {
  const T = { points: null, n: 0, name: 'Circuit du Val d’Arvenne', length: 5199, corners: [], sectorMarks: [], minX: 0, minZ: 0, maxX: 1, maxZ: 1 };
  const map = { sc: 1, ox: 0, oz: 0, px: 0, layer: null, ctx: null, fade: null, near: -1, ang: null, look: 300, tPrev: 0 };

  function mapLayout() {
    if (!map.ro && typeof ResizeObserver === 'function') { map.ro = new ResizeObserver(() => { map.css = canvas.clientWidth; }); map.ro.observe(canvas); }
    const css = map.ro ? (map.css ?? (map.css = canvas.clientWidth)) : canvas.clientWidth;
    if (!css || !T.points) return false;
    const px = Math.round(css * Math.min(window.devicePixelRatio || 1, 3));
    if (px === map.px) return true;
    map.px = px; canvas.width = canvas.height = px;
    map.ctx = canvas.getContext('2d');
    // the zoomed map's rim fade (drawZoom)
    const fade = map.fade = map.ctx.createRadialGradient(px / 2, px * 0.5, px * 0.36, px / 2, px * 0.5, px * 0.49);
    fade.addColorStop(0, 'rgba(0,0,0,1)'); fade.addColorStop(1, 'rgba(0,0,0,0)');
    const pad = px * 0.1, sc = Math.min((px - 2 * pad) / (T.maxX - T.minX), (px - 2 * pad) / (T.maxZ - T.minZ));
    map.sc = sc; map.ox = (px - (T.maxX - T.minX) * sc) / 2 - T.minX * sc; map.oz = (px - (T.maxZ - T.minZ) * sc) / 2 - T.minZ * sc;
    const layer = map.layer || (map.layer = document.createElement('canvas'));
    layer.width = layer.height = px;
    const c = layer.getContext('2d'), P = T.points;
    c.beginPath();
    for (let i = 0; i < T.n; i++) { const x = P[2 * i] * sc + map.ox, y = P[2 * i + 1] * sc + map.oz; if (i) c.lineTo(x, y); else c.moveTo(x, y); }
    c.closePath();
    c.lineJoin = 'round';
    c.strokeStyle = 'rgba(7,10,18,.62)'; c.lineWidth = px * 0.05; c.stroke();
    c.strokeStyle = 'rgba(243,239,232,.92)'; c.lineWidth = Math.max(1.5, px * 0.017); c.stroke();
    const tick = (idx, len, color, width) => {
      const i = ((idx % T.n) + T.n) % T.n, j = (i + 1) % T.n;
      const x = P[2 * i] * sc + map.ox, y = P[2 * i + 1] * sc + map.oz;
      let dx = P[2 * j] - P[2 * i], dy = P[2 * j + 1] - P[2 * i + 1];
      const d = Math.hypot(dx, dy) || 1; dx /= d; dy /= d;
      c.beginPath(); c.moveTo(x - dy * len, y + dx * len); c.lineTo(x + dy * len, y - dx * len);
      c.strokeStyle = color; c.lineWidth = width; c.stroke();
    };
    for (const sm of T.sectorMarks) if (sm % T.n !== 0) tick(sm, px * 0.035, 'rgba(159,216,255,.95)', Math.max(1.5, px * 0.012));
    tick(0, px * 0.05, '#ff8a5b', Math.max(2, px * 0.02));
    return true;
  }

  function drawMap(mm, st) {
    if (!mm || !mm.cars || !mapLayout()) return;
    const c = map.ctx, px = map.px, cars = mm.cars, n = cars.length >> 1, me = mm.playerIndex, sc = map.sc;
    c.clearRect(0, 0, px, px);
    c.drawImage(map.layer, 0, 0);
    const r = Math.max(2, px * 0.019);
    // the other cars in their team colours, last place first so the leaders sit on top
    for (let i = n - 1; i >= 0; i--) {
      if (i === me) continue;
      const x = cars[2 * i] * sc + map.ox, y = cars[2 * i + 1] * sc + map.oz;
      disc(c, x, y, r * 1.4, 'rgba(11,13,20,.85)');
      disc(c, x, y, r, (st && st[i] && st[i].color) || '#c9cedb');
    }
    if (me >= 0 && me < n) {
      const x = cars[2 * me] * sc + map.ox, y = cars[2 * me + 1] * sc + map.oz;
      disc(c, x, y, r * 3.1, 'rgba(255,138,91,.28)');
      disc(c, x, y, r * 1.75, '#0b0d14');
      disc(c, x, y, r * 1.3, '#ff8a5b');
    }
  }

  // Centreline point nearest (x, z): a short search around the last answer (which also keeps to the right piece of
  // road where two run side by side), the whole lap when that one is lost.
  function nearIdx(x, z) {
    const P = T.points, n = T.n;
    let best = -1, bd = Infinity;
    const scan = (from, count) => {
      for (let k = 0; k < count; k++) { const i = ((from + k) % n + n) % n, dx = P[2 * i] - x, dz = P[2 * i + 1] - z, d = dx * dx + dz * dz; if (d < bd) { bd = d; best = i; } }
    };
    if (map.near >= 0) scan(map.near - 24, 49);
    if (best < 0 || bd > 3600) scan(0, n);
    map.near = best;
    return best;
  }

  // Zoomed map: the road around the car, drawn heading-up with the car low in the frame so most of it is road
  // still to come. It looks further ahead as the speed rises (about four and a half seconds of road, 180 to 420 m)
  // and fades out at its rim.
  function drawZoom(mm, st, speed, now) {
    if (!mm || !mm.cars || !mapLayout()) return;
    const cars = mm.cars, me = mm.playerIndex, nc = cars.length >> 1;
    if (!(me >= 0 && me < nc)) return;
    const c = map.ctx, px = map.px, P = T.points, n = T.n;
    const x0 = cars[2 * me], z0 = cars[2 * me + 1], i0 = nearIdx(x0, z0);
    const dt = map.tPrev ? Math.min(0.25, (now - map.tPrev) / 1000) : 0;
    map.tPrev = now;
    // heading: the road's own direction here (steadier than the car's), eased so the map turns smoothly
    const ia = ((i0 - 2) % n + n) % n, ib = (i0 + 3) % n;
    const target = -Math.PI / 2 - Math.atan2(P[2 * ib + 1] - P[2 * ia + 1], P[2 * ib] - P[2 * ia]);
    if (map.ang == null || !dt) map.ang = target;
    else { let d = (target - map.ang) % 6.283185; if (d > Math.PI) d -= 6.283185; else if (d < -Math.PI) d += 6.283185; map.ang += d * (1 - Math.exp(-dt / 0.14)); }
    const want = clamp((speed || 0) * 4.5, 180, 420);
    map.look += (want - map.look) * (dt ? 1 - Math.exp(-dt / 0.9) : 1);
    const cx = px / 2, cy = px * 0.72, sc = (cy - px * 0.08) / map.look, co = Math.cos(map.ang) * sc, si = Math.sin(map.ang) * sc;
    const X = (x, z) => cx + (x - x0) * co - (z - z0) * si, Y = (x, z) => cy + (x - x0) * si + (z - z0) * co;
    c.clearRect(0, 0, px, px);
    // the road: from a little behind the car to well past the top of the frame
    const perM = n / T.length, from = i0 - Math.ceil(map.look * 0.45 * perM), count = Math.min(n, Math.ceil(map.look * 2.1 * perM));
    c.beginPath();
    for (let k = 0; k <= count; k++) { const i = ((from + k) % n + n) % n, x = X(P[2 * i], P[2 * i + 1]), y = Y(P[2 * i], P[2 * i + 1]); if (k) c.lineTo(x, y); else c.moveTo(x, y); }
    const road = Math.max(px * 0.068, 12 * sc);
    c.lineJoin = c.lineCap = 'round';
    c.strokeStyle = 'rgba(7,10,18,.8)'; c.lineWidth = road + px * 0.034; c.stroke();
    c.strokeStyle = 'rgba(243,239,232,.94)'; c.lineWidth = road; c.stroke();
    // the line and the sector marks, where they are in view
    const tick = (idx, color) => {
      const i = ((idx % n) + n) % n, d = ((i - from) % n + n) % n;
      if (d > count) return;
      const j = (i + 1) % n, x = X(P[2 * i], P[2 * i + 1]), y = Y(P[2 * i], P[2 * i + 1]);
      let dx = X(P[2 * j], P[2 * j + 1]) - x, dy = Y(P[2 * j], P[2 * j + 1]) - y;
      const len = Math.hypot(dx, dy) || 1, h = road * 0.5 + px * 0.03; dx /= len; dy /= len;
      c.beginPath(); c.moveTo(x - dy * h, y + dx * h); c.lineTo(x + dy * h, y - dx * h);
      c.strokeStyle = color; c.lineWidth = Math.max(2, px * 0.016); c.lineCap = 'butt'; c.stroke();
    };
    for (const sm of T.sectorMarks) if (sm % n !== 0) tick(sm, 'rgba(159,216,255,.95)');
    tick(0, '#ff8a5b');
    // the other cars in their team colours, last place first so the leaders sit on top
    const r = Math.max(3, px * 0.03);
    for (let i = nc - 1; i >= 0; i--) {
      if (i === me) continue;
      const x = X(cars[2 * i], cars[2 * i + 1]), y = Y(cars[2 * i], cars[2 * i + 1]);
      if (x < -r || y < -r || x > px + r || y > px + r) continue;
      disc(c, x, y, r * 1.38, 'rgba(11,13,20,.9)');
      disc(c, x, y, r, (st && st[i] && st[i].color) || '#c9cedb');
    }
    // fade the rim, so the road dissolves instead of being cut off
    c.globalCompositeOperation = 'destination-in'; c.fillStyle = map.fade; c.fillRect(0, 0, px, px);
    c.globalCompositeOperation = 'source-over';
    // the player: an arrowhead pointing up the road
    const a = px * 0.062;
    c.beginPath(); c.moveTo(cx, cy - a * 1.25); c.lineTo(cx + a * 0.88, cy + a * 0.85); c.lineTo(cx, cy + a * 0.38); c.lineTo(cx - a * 0.88, cy + a * 0.85); c.closePath();
    c.lineJoin = 'round'; c.strokeStyle = '#0b0d14'; c.lineWidth = Math.max(3, px * 0.03); c.stroke();
    c.fillStyle = '#ff8a5b'; c.fill();
  }

  // Corner call-out: the name of the corner the player is approaching or in.
  function cornerAt(x, z) {
    if (!T.points || !T.corners.length) return '';
    const n = T.n, best = nearIdx(x, z);
    const perM = n / T.length, ahead = 170 * perM, behind = 55 * perM;
    for (const c of T.corners) {
      const d = ((c.index - best) % n + n) % n;
      if (d <= ahead || n - d <= behind) return c.name;
    }
    return '';
  }

  function trackSvg() {
    // the loop sits between two margins wide enough for the corner names
    const P = T.points, n = T.n, W = 470, padX = 120, pad = 14;
    const sc = (W - 2 * padX) / Math.max(T.maxX - T.minX, 1), H = Math.round((T.maxZ - T.minZ) * sc + 2 * pad);
    const X = (i) => (P[2 * i] - T.minX) * sc + padX, Y = (i) => (P[2 * i + 1] - T.minZ) * sc + pad;
    const step = Math.max(1, Math.floor(n / 420));
    let d = '';
    for (let i = 0; i < n; i += step) d += (i ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(i).toFixed(1);
    d += 'Z';
    let cx = 0, cy = 0;
    for (let i = 0; i < n; i += step) { cx += X(i); cy += Y(i); }
    const cnt = Math.ceil(n / step); cx /= cnt; cy /= cnt;
    let s = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Circuit map"><path d="' + d + '" fill="none" stroke="rgba(7,10,18,.6)" stroke-width="7" stroke-linejoin="round"/>'
      + '<path d="' + d + '" fill="none" stroke="rgba(243,239,232,.92)" stroke-width="2" stroke-linejoin="round"/>'
      + '<circle cx="' + X(0).toFixed(1) + '" cy="' + Y(0).toFixed(1) + '" r="3.6" fill="#ff8a5b"/>';
    // corner names sit outside the loop on the side of their corner, nudged apart so they never stack
    const seen = {}, sides = [[], []], ends = [], boxes = [];
    const dot = (x, y) => '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="1.7" fill="#ffc39a"/>';
    const label = (x, y, anchor, name) => {
      const w = name.length * 5.4 + 4, x0 = anchor === 'start' ? x : anchor === 'end' ? x - w : x - w / 2;
      boxes.push([x0, y - 9, x0 + w, y + 2]);
      return '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" text-anchor="' + anchor + '">' + name + '</text>';
    };
    for (const c of T.corners) {
      if (seen[c.name]) continue;
      seen[c.name] = 1;
      const i = ((c.index % n) + n) % n, x = X(i), y = Y(i), name = String(c.name).replace(/[<>&]/g, '');
      if (Math.abs(y - cy) > Math.abs(x - cx) * 1.6) ends.push({ x, y, name, up: y < cy });   // top or bottom of the loop
      else sides[x > cx ? 1 : 0].push({ x, y, ty: y + 3, east: x > cx, name });
    }
    for (const side of sides) {
      side.sort((a, b) => a.ty - b.ty);
      for (let k = 1; k < side.length; k++) if (side[k].ty - side[k - 1].ty < 12) side[k].ty = side[k - 1].ty + 12;
      for (const c of side) s += dot(c.x, c.y) + label(c.x + (c.east ? 9 : -9), c.ty, c.east ? 'start' : 'end', c.name);
    }
    // names at the loop's ends go beyond it, stepping further out while they would touch another name
    for (const c of ends) {
      const w = c.name.length * 5.4 + 4;
      let ty = c.up ? c.y - 7 : c.y + 14;
      for (let tries = 0; tries < 4; tries++) {
        const hit = boxes.some((b) => c.x - w / 2 < b[2] && c.x + w / 2 > b[0] && ty - 9 < b[3] && ty + 2 > b[1]);
        if (!hit) break;
        ty += c.up ? -12 : 12;
      }
      s += dot(c.x, c.y) + label(c.x, ty, 'middle', c.name);
    }
    return s + '</svg>';
  }

  function setTrack(track) {
    const P = track.points;
    T.points = P; T.n = P.length >> 1;
    T.name = track.name || T.name; T.length = track.length || T.length;
    T.corners = (track.corners || []).slice().sort((a, b) => a.index - b.index);
    T.sectorMarks = track.sectorMarks || [];
    T.minX = T.minZ = Infinity; T.maxX = T.maxZ = -Infinity;
    for (let i = 0; i < T.n; i++) {
      const x = P[2 * i], z = P[2 * i + 1];
      if (x < T.minX) T.minX = x; if (x > T.maxX) T.maxX = x; if (z < T.minZ) T.minZ = z; if (z > T.maxZ) T.maxZ = z;
    }
    map.px = 0; map.near = -1; map.ang = null;
  }

  function draw(mode, s, now) {
    if (mode === 'full') drawMap(s.minimap, s.standings);
    else drawZoom(s.minimap, s.standings, s.speed, now);
  }
  function reset() { map.near = -1; map.ang = null; }
  function invalidate() { map.px = 0; }

  return { track: T, setTrack, draw, cornerAt, trackSvg, reset, invalidate };
}

export { createMinimap };
