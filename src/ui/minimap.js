// The HUD's map: the whole circuit or the road ahead (the Track map setting), and the name of the corner the car is at.
import { clamp, mod, wrapAngle } from '../core/math.js';

const INK = 'rgba(245,242,236,.94)', NIGHT = 'rgba(7,10,18,.8)', CORAL = '#ff8655', ICE = '#9fd8ff';

// A canvas with as many pixels as the screen gives its box: fit() returns how many to a CSS pixel. The box is observed, for
// reading it would lay the page out; it is 0 wide until the page has been.
function sharpCanvas(canvas) {
  let box = { width: 0, height: 0 };
  new ResizeObserver(([e]) => { box = e.contentRect; }).observe(canvas);
  return {
    ctx: canvas.getContext('2d'),
    fit() {
      const k = Math.min(devicePixelRatio || 1, 3), w = Math.round(box.width * k), h = Math.round(box.height * k);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      return k;
    },
  };
}

function createMinimap(canvas) {
  const { ctx: c, fit } = sharpCanvas(canvas);
  let T = null, n = 0;                         // the circuit (main.js courseMap): n points at equal distances from the line
  let turn = 0, look = 300, last = 0;          // the road ahead: how far the map is turned, and how many metres it shows

  function draw(whole, s, now) {
    fit();
    const px = canvas.width;
    if (!px) return;
    const P = T.points, { cars, playerIndex: me } = s.minimap, dt = (now - last) / 1000, ease = (tau) => (dt > 0.5 ? 1 : 1 - Math.exp(-dt / tau));
    const x = (i) => P[2 * mod(i, n)], z = (i) => P[2 * mod(i, n) + 1], here = Math.round(s.distance / T.length * n);
    last = now;
    // the direction of the road at the car: steadier than the car's own
    const heading = Math.atan2(z(here + 3) - z(here - 2), x(here + 3) - x(here - 2));
    // The view: the point (x0, z0) stands at (cx, cy), at sc pixels a metre. The road ahead points up, with the car low in
    // the frame, and more of it is shown at speed: about four and a half seconds.
    let x0, z0, cy, sc, from, count, road;
    if (whole) {
      const [l, t, r, b] = T.box;
      x0 = (l + r) / 2; z0 = (t + b) / 2; cy = px / 2; sc = px * 0.8 / Math.max(r - l, b - t);
      turn = 0; from = 0; count = n; road = px * 0.018;
    } else {
      x0 = cars[2 * me]; z0 = cars[2 * me + 1]; cy = px * 0.72;
      turn += wrapAngle(-Math.PI / 2 - heading - turn) * ease(0.14);
      look += (clamp(s.speed * 4.5, 180, 420) - look) * ease(0.9);
      sc = px * 0.64 / look; from = here - Math.ceil(look * 0.45 * n / T.length); count = Math.min(n, Math.ceil(look * 2.1 * n / T.length));
      road = Math.max(px * 0.068, 12 * sc);
    }
    const cx = px / 2, co = Math.cos(turn) * sc, si = Math.sin(turn) * sc;
    const X = (wx, wz) => cx + (wx - x0) * co - (wz - z0) * si, Y = (wx, wz) => cy + (wx - x0) * si + (wz - z0) * co;
    const line = (width, color) => { c.lineWidth = width; c.strokeStyle = color; c.stroke(); };
    const disc = (dx, dy, r, color) => { c.beginPath(); c.arc(dx, dy, r, 0, 6.2832); c.fillStyle = color; c.fill(); };

    c.clearRect(0, 0, px, px);
    c.lineJoin = 'round'; c.lineCap = 'butt';
    c.beginPath();
    for (let k = 0, step = Math.ceil(count / 600); k <= count; k += step) c.lineTo(X(x(from + k), z(from + k)), Y(x(from + k), z(from + k)));
    if (whole) c.closePath();
    line(road + px * 0.034, NIGHT); line(road, INK);
    // the sector marks and the line, across the road
    for (const i of [...T.sectorMarks, 0]) {
      if (mod(i - from, n) > count) continue;
      const a = Math.atan2(z(i + 1) - z(i), x(i + 1) - x(i)) + turn, h = road / 2 + px * 0.03, dx = -Math.sin(a) * h, dy = Math.cos(a) * h, mx = X(x(i), z(i)), my = Y(x(i), z(i));
      c.beginPath(); c.moveTo(mx - dx, my - dy); c.lineTo(mx + dx, my + dy);
      line(Math.max(2, px * 0.016), i ? ICE : CORAL);
    }
    // the other cars in their teams' colours, the last first so that the leaders lie on top
    const r = px * (whole ? 0.02 : 0.03);
    for (let i = cars.length / 2 - 1; i >= 0; i--) {
      const dx = X(cars[2 * i], cars[2 * i + 1]), dy = Y(cars[2 * i], cars[2 * i + 1]);
      if (i === me || dx < -r || dy < -r || dx > px + r || dy > px + r) continue;
      disc(dx, dy, r * 1.4, NIGHT);
      disc(dx, dy, r, s.standings[i].color);
    }
    if (!whole) {                              // (the road dissolves at the rim)
      const rim = c.createRadialGradient(cx, cx, px * 0.36, cx, cx, px * 0.49);
      rim.addColorStop(0, '#000'); rim.addColorStop(1, '#0000');
      c.globalCompositeOperation = 'destination-in'; c.fillStyle = rim; c.fillRect(0, 0, px, px);
      c.globalCompositeOperation = 'source-over';
    }
    // the player: an arrowhead up the road
    const a = px * (whole ? 0.045 : 0.062);
    c.save();
    c.translate(X(cars[2 * me], cars[2 * me + 1]), Y(cars[2 * me], cars[2 * me + 1])); c.rotate(heading + turn + Math.PI / 2);
    c.beginPath(); c.moveTo(0, -a * 1.25); c.lineTo(a * 0.88, a * 0.85); c.lineTo(0, a * 0.38); c.lineTo(-a * 0.88, a * 0.85); c.closePath();
    line(a / 2, '#0b0d14'); c.fillStyle = CORAL; c.fill();
    c.restore();
  }

  // the corner at this distance round the lap: from 170 m before its middle to 55 m past it, or ''
  function cornerAt(distance) {
    const at = distance / T.length * n;
    return T.corners.find((k) => { const ahead = mod(k.index - at, n) / n * T.length; return ahead < 170 || T.length - ahead < 55; })?.name ?? '';
  }

  return { setTrack(track) { T = { ...track, corners: track.corners.toSorted((a, b) => a.index - b.index) }; n = track.points.length / 2; }, draw, cornerAt };
}

export { sharpCanvas, createMinimap };
