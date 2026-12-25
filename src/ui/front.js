// The title, the loading screen and the drawings they share: the wordmark, a circuit's plan, the dusk over the Alps.
const wordmark = '<div class="ap-brand"><svg viewBox="0 0 67 38" aria-hidden="true"><use href="#ap-summit"/></svg>Alpenglow</div>';
const icon = (paths) => '<svg viewBox="0 0 24 24" aria-hidden="true">' + paths + '</svg>';
const ICONS = {
  circuits: icon('<path d="M6 20c-3 0-4-2-4-4 0-5 5-3 6-7 1-5 3-6 7-6s7 2 7 5-3 4-6 4-4 2-3 4 0 4-3 4Z"/><path d="M13 2v4"/>'),
  garage: icon('<path d="M3 21V9l9-6 9 6v12M7 21v-9h10v9M7 15h10M7 18h10"/>'),
  driver: icon('<path d="M2 17v-5a9 9 0 0 1 9-9h1c5.7 0 9 4 9 10l1 5-9 3-11-4Z M20 9H9l4 6 8-1M5 12h1"/>'),
  settings: icon('<path d="M3 6h4m4 0h10M3 12h10m4 0h4M3 18h4m4 0h10"/><circle cx="9" cy="6" r="2"/><circle cx="15" cy="12" r="2"/><circle cx="9" cy="18" r="2"/>'),
};

const titleHtml = `<section class="ag-sec ag-title" aria-label="Alpenglow">
  ${wordmark}
  <div class="ap-content">
    <div class="ag-menu" data-r="titleMenu"></div>
    <p class="ag-hint" data-r="titleHint"></p>
  </div>
  <div class="ag-help ag-prompt" aria-hidden="true">
    <span><kbd>↑</kbd><kbd>↓</kbd>Move</span>
    <span class="ap-adjust"><kbd>←</kbd><kbd>→</kbd>Adjust</span>
    <span><kbd>Enter</kbd><kbd class="pad">A</kbd>Select</span>
    <span class="ap-back"><kbd>Esc</kbd><kbd class="pad">B</kbd>Back</span>
  </div>
  <div class="ap-course"><div data-r="tag"></div><div class="ap-plan" data-r="titlePlan"></div></div>
</section>`;

const bootHtml = `<section class="ag-sec ag-boot" aria-label="Loading">
  <div class="bt-sky" aria-hidden="true"><canvas></canvas></div>
  ${wordmark}
  <div class="bt-course">
    <div class="bt-copy"><p class="ag-kick" data-r="bootKind">Loading</p><h1 class="ag-name" data-r="bootSub"></h1><p class="bt-stats" data-r="bootStats"></p></div>
    <div class="ap-plan" data-r="bootPlan"></div>
  </div>
  <div data-r="bootProgress" role="progressbar" aria-label="Loading">
    <div class="bt-row"><span data-r="bootLab">Starting</span><b data-r="bootPct">0%</b></div>
    <div class="bt-bar"><i data-r="bootBar"></i></div>
  </div>
</section>`;

// A circuit's plan (world/circuits/shape.js, or main.js courseMap), in its true aspect and orientation, 600 units at its
// longest. more: 'progress', finer, with the trace that follows the loading and the sector marks; 'corners', their names.
function courseSvg({ points, box: [x0, y0, x1, y1], sectorMarks, corners, name }, more) {
  const n = points.length / 2, scale = 600 / Math.max(x1 - x0, y1 - y0, 1), w = (x1 - x0) * scale, h = (y1 - y0) * scale;
  const x = (i) => (points[(i + n) % n * 2] - x0) * scale, y = (i) => (points[(i + n) % n * 2 + 1] - y0) * scale;
  let d = 'M';
  for (let i = 0, step = Math.max(1, Math.floor(n / (more ? 1800 : 480))); i < n; i += step) d += x(i).toFixed(1) + ' ' + y(i).toFixed(1) + ' ';
  const path = (cls) => '<path class="' + cls + '" pathLength="1" d="' + d + 'Z"/>';
  const dot = (i, r, cls) => '<circle class="' + cls + '" cx="' + x(i).toFixed(1) + '" cy="' + y(i).toFixed(1) + '" r="' + r + '"/>';
  const names = more === 'corners' ? cornerNames(corners, n, x, y) : [];
  const xs = [-30, w + 30, ...names.flatMap((c) => [c.x - c.w, c.x + c.w])], ys = [-30, h + 30, ...names.flatMap((c) => [c.y - c.h, c.y + c.h])], left = Math.min(...xs), top = Math.min(...ys);
  return '<svg ' + (names.length ? 'role="img" aria-label="Map of ' + name + '"' : 'aria-hidden="true"') + ' viewBox="' + [left, top, Math.max(...xs) - left, Math.max(...ys) - top].join(' ') + '" stroke-linejoin="round" fill="none">' + path('ap-outline')
    + (more === 'progress' ? path('ap-trace') + sectorMarks.map((i) => dot(i, 6, 'ap-split')).join('') : '')
    + names.map((c) => dot(c.i, 5, 'ap-split') + '<text x="' + c.x.toFixed(1) + '" y="' + (c.y + 7).toFixed(1) + '">' + c.name + '</text>').join('')
    + dot(0, more ? 10 : 23, 'ap-start') + '</svg>';
}

// Where each corner's name goes: as near its bend as it finds room, best on the outside of it, or else beside it or inside.
// One that finds none is left out: a long circuit has more names than its plan has room for. x, y: its middle; w, h: half its size.
const LETTER = [12.4, 20];                     // a letter as .in-map text is set, with its spacing
function cornerNames(corners, n, x, y) {
  const names = [], reach = Math.max(3, Math.round(n / 90));
  for (const { name, index: i } of corners.filter((c, k) => corners.findIndex((o) => o.name === c.name) === k)) {      // (a name given to several bends: at the first)
    const w = name.length * LETTER[0] / 2, h = LETTER[1] / 2;
    // outwards: from the middle of the chord across the bend to the bend
    const ox = x(i) - (x(i - reach) + x(i + reach)) / 2, oy = y(i) - (y(i - reach) + y(i + reach)) / 2, l = Math.hypot(ox, oy) || 1, out = [ox / l, oy / l];
    const spots = [14, 30, 50].flatMap((far) => [out, [1, 0], [-1, 0], [-out[0], -out[1]]].map(([dx, dy]) => {
      const away = far + Math.abs(dx) * w + Math.abs(dy) * h;
      return { name, i, x: x(i) + dx * away, y: y(i) + dy * away, w, h };
    }));
    const clear = (s) => {
      for (let k = 0; k < n; k++) if (Math.abs(x(k) - s.x) < w + 7 && Math.abs(y(k) - s.y) < h + 7) return false;
      return !names.some((c) => Math.abs(c.x - s.x) < w + c.w + 6 && Math.abs(c.y - s.y) < 2 * h + 2);
    };
    const spot = spots.find(clear);
    if (spot) names.push(spot);
  }
  return names;
}

// A one-off dusk panorama, available while WebGPU is still starting. Each
// silhouette is a displaced ridgeline. A valley between the layers frames
// the sun, with more light scattered into the distant ridges.
function drawAlps(canvas) {
  const dpr = Math.min(devicePixelRatio || 1, 2, 2400 / Math.max(canvas.clientWidth, canvas.clientHeight));
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (!w || !h || (canvas.width === w && canvas.height === h)) return;
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d');
  let seed = 1861;
  const rand = () => (seed = Math.imul(1664525, seed) + 1013904223 >>> 0) / 4294967296;
  const sx = w * .55, sy = h * .501;
  const sky = ctx.createRadialGradient(sx, sy, 0, sx, sy, h * .46);
  sky.addColorStop(0, '#fff3bb'); sky.addColorStop(.1, '#ffb263de');
  sky.addColorStop(.45, '#fe685037'); sky.addColorStop(1, '#cf547000');
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = '#fffae0';
  ctx.beginPath(); ctx.arc(sx, sy, Math.min(w, h) * .026, 0, 2 * Math.PI); ctx.fill();
  function ridge(heights, dark, haze, rough) {
    const line = new Path2D();
    line.moveTo(0, h);
    function segment(x0, y0, x1, y1, amp) {
      if (x1 - x0 < 2) { line.lineTo(x1, y1); return; }
      const x = (x0 + x1) * .5, y = (y0 + y1) * .5 + amp * (rand() - .5);
      segment(x0, y0, x, y, amp * .58); segment(x, y, x1, y1, amp * .58);
    }
    const dx = w / (heights.length - 1);
    const span = Math.min(h, w * .93);
    const level = (i) => h * .54 + (heights[i] - .54) * span;
    line.lineTo(0, level(0));
    for (let i = 1; i < heights.length; i++) {
      segment((i - 1) * dx, level(i - 1), i * dx, level(i), rough * span);
    }
    line.lineTo(w, h); line.closePath();
    const mist = ctx.createRadialGradient(sx, sy, 0, sx, sy, w * .42);
    mist.addColorStop(0, haze); mist.addColorStop(1, dark);
    ctx.fillStyle = mist; ctx.fill(line);
  }
  ridge([.42,.35,.46,.38,.45,.54,.53,.48,.40,.46,.34], '#4d3649', '#ffa66d', .09);
  ridge([.32,.39,.44,.46,.49,.57,.55,.53,.47,.35,.41], '#27253c', '#db6c52', .062);
  ridge([.41,.48,.43,.55,.58,.63,.58,.54,.53,.48,.35], '#18223b', '#994b51', .058);
  ridge([.47,.49,.58,.60,.65,.67,.63,.61,.59,.52,.51], '#121c33', '#5f364a', .038);
  ridge([.48,.55,.54,.61,.68,.70,.72,.68,.63,.61,.54], '#0b1326', '#34263c', .026);
  ridge([.54,.60,.65,.66,.73,.76,.78,.74,.70,.64,.63], '#070e1c', '#17172a', .016);
}

export { ICONS, wordmark, titleHtml, bootHtml, courseSvg, drawAlps };
