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
  let T, n, headings, marks, outline, rim, size;    // circuit samples at equal arc lengths
  let turn = 0, look = 300, last = 0;          // the road ahead: how far the map is turned, and how many metres it shows

  function draw(whole, s, now) {
    fit();
    const px = canvas.width;
    if (!px) return;
    const P = T.points, cars = s.standings, me = s.place - 1, car = cars[me];
    if (!car) return;
    const dt = (now - last) / 1000, ease = tau => last && dt >= 0 && dt < 0.5 ? 1 - Math.exp(-dt / tau) : 1;
    const at = mod(s.distance / T.length * n, n), here = Math.floor(at);
    if (size !== px) { size = px; outline = rim = null; }
    // The view: the point (x0, z0) stands at (cx, cy), at sc pixels a metre. The road ahead points up, with the car low in
    // the frame, and more of it is shown at speed: about four and a half seconds.
    let x0, z0, cy, sc, from, count, road;
    if (whole) {
      const [l, t, r, b] = T.box;
      x0 = (l + r) / 2; z0 = (t + b) / 2; cy = px / 2; sc = px * 0.8 / Math.max(r - l, b - t);
      turn = last = 0; from = 0; count = n; road = px * 0.018;
    } else {
      // Follow the tangent continuously, including across the lap seam.
      const a = headings[here], heading = a + wrapAngle(headings[(here + 1) % n] - a) * (at - here);
      x0 = car.x; z0 = car.z; cy = px * 0.72;
      turn += wrapAngle(-Math.PI / 2 - heading - turn) * ease(0.14);
      look += (clamp(s.speed * 4.5, 180, 420) - look) * ease(0.9);
      sc = px * 0.64 / look; from = here - Math.ceil(look * 0.45 * n / T.length); count = Math.min(n, Math.ceil(look * 2.1 * n / T.length));
      road = Math.max(px * 0.068, 12 * sc); last = now;
    }
    const cx = px / 2, co = Math.cos(turn) * sc, si = Math.sin(turn) * sc;
    const X = (wx, wz) => cx + (wx - x0) * co - (wz - z0) * si, Y = (wx, wz) => cy + (wx - x0) * si + (wz - z0) * co;
    const line = (width, color) => { c.lineWidth = width; c.strokeStyle = color; c.stroke(); };
    const disc = (dx, dy, r, color) => { c.beginPath(); c.arc(dx, dy, r, 0, 6.2832); c.fillStyle = color; c.fill(); };

    c.clearRect(0, 0, px, px);
    c.lineJoin = 'round';
    if (whole && outline) c.drawImage(outline, 0, 0);
    else {
      c.beginPath();
      for (let k = 0, step = Math.ceil(count / 600); k <= count; k += step) {
        const j = 2 * mod(from + k, n), x = P[j], z = P[j + 1];
        c.lineTo(X(x, z), Y(x, z));
      }
      if (whole) c.closePath();
      line(road + px * 0.034, NIGHT); line(road, INK);
      for (const i of marks) {
        if (mod(i - from, n) > count) continue;
        const a = headings[i] + turn, h = road / 2 + px * 0.03, dx = -Math.sin(a) * h, dy = Math.cos(a) * h;
        const x = P[2 * i], z = P[2 * i + 1], mx = X(x, z), my = Y(x, z);
        c.beginPath(); c.moveTo(mx - dx, my - dy); c.lineTo(mx + dx, my + dy);
        line(Math.max(2, px * 0.016), i ? ICE : CORAL);
      }
      if (whole) {
        outline = new OffscreenCanvas(px, px);
        outline.getContext('2d').drawImage(canvas, 0, 0);
      }
    }
    // the other cars in their teams' colours, the last first so that the leaders lie on top
    const r = px * (whole ? 0.02 : 0.03);
    for (let i = cars.length - 1; i >= 0; i--) {
      const { x, z } = cars[i], dx = X(x, z), dy = Y(x, z);
      if (i === me || dx < -r || dy < -r || dx > px + r || dy > px + r) continue;
      disc(dx, dy, r * 1.4, NIGHT);
      disc(dx, dy, r, cars[i].color);
    }
    if (!whole) {                              // (the road dissolves at the rim)
      if (!rim) {
        rim = c.createRadialGradient(cx, cx, px * 0.36, cx, cx, px * 0.49);
        rim.addColorStop(0, '#000'); rim.addColorStop(1, '#0000');
      }
      c.globalCompositeOperation = 'destination-in'; c.fillStyle = rim; c.fillRect(0, 0, px, px);
      c.globalCompositeOperation = 'source-over';
    }
    // the player: an arrowhead up the road
    const a = px * (whole ? 0.045 : 0.062);
    c.save();
    c.translate(X(car.x, car.z), Y(car.x, car.z)); c.rotate(s.heading + turn + Math.PI / 2);
    c.beginPath(); c.moveTo(0, -a * 1.25); c.lineTo(a * 0.88, a * 0.85); c.lineTo(0, a * 0.38); c.lineTo(-a * 0.88, a * 0.85); c.closePath();
    line(a / 2, '#0b0d14'); c.fillStyle = CORAL; c.fill();
    c.restore();
  }

  // the corner at this distance round the lap: from 170 m before its middle to 55 m past it, or ''
  function cornerAt(distance) {
    const at = distance / T.length * n;
    return T.corners.find((k) => { const ahead = mod(k.index - at, n) / n * T.length; return ahead < 170 || T.length - ahead < 55; })?.name ?? '';
  }

  function setTrack(track) {
    T = { ...track, corners: track.corners.toSorted((a, b) => a.index - b.index) };
    const p = T.points;
    n = p.length / 2; marks = [...T.sectorMarks, 0];
    headings = Float32Array.from({ length: n }, (_, i) => {
      const a = 2 * mod(i - 2, n), b = 2 * mod(i + 2, n);
      return Math.atan2(p[b + 1] - p[a + 1], p[b] - p[a]);
    });
    outline = null; last = 0;
  }
  return { setTrack, draw, cornerAt };
}

export { sharpCanvas, createMinimap };
