// Main menu and loading. The driver's car stands behind the menu, and the
// circuit's plan is the same drawing on both screens.
const wordmark = '<div class="ap-brand"><svg viewBox="0 0 67 38" aria-hidden="true"><use href="#ap-summit"/></svg>Alpenglow</div>';
const tools = {
  circuits: '<path d="M6 20c-3 0-4-2-4-4 0-5 5-3 6-7 1-5 3-6 7-6s7 2 7 5-3 4-6 4-4 2-3 4 0 4-3 4Z"/><path d="M13 2v4"/>',
  garage: '<path d="M3 21V9l9-6 9 6v12M7 21v-9h10v9M7 15h10M7 18h10"/>',
  driver: '<path d="M2 17v-5a9 9 0 0 1 9-9h1c5.7 0 9 4 9 10l1 5-9 3-11-4Z M20 9H9l4 6 8-1M5 12h1"/>',
  settings: '<path d="M3 6h4m4 0h10M3 12h10m4 0h4M3 18h4m4 0h10"/><circle cx="9" cy="6" r="2"/><circle cx="15" cy="12" r="2"/><circle cx="9" cy="18" r="2"/>',
};

const titleHtml = `<section class="ag-sec ag-title" aria-label="Alpenglow">
  ${wordmark}
  <div class="ap-content">
    <div class="ag-menu" data-r="titleMenu"></div>
    <p class="ag-hint" data-r="titleHint"></p>
  </div>
  <div class="ap-help" aria-hidden="true">
    <span><kbd>↑</kbd><kbd>↓</kbd> Move</span>
    <span class="ap-adjust"><kbd>←</kbd><kbd>→</kbd> Adjust</span>
    <span><kbd>Enter</kbd><kbd class="pad">A</kbd> Select</span>
    <span class="ap-back"><kbd>Esc</kbd><kbd class="pad">B</kbd> Back</span>
  </div>
  <div class="ap-course"><div data-r="tag"></div><div class="ap-plan" data-r="titlePlan"></div></div>
</section>`;

function titlePage(menu, name) {
  if (name !== 'main') return;
  for (const { node, item } of menu.rows) {
    const icon = tools[item.page];
    if (icon) node.insertAdjacentHTML('afterbegin', '<svg viewBox="0 0 24 24" aria-hidden="true">' + icon + '</svg>');
  }
}

const bootHtml = `<section class="ag-sec ag-boot" aria-label="Loading">
  <div class="bt-sky" aria-hidden="true"><canvas></canvas></div>
  ${wordmark}
  <div class="bt-course">
    <div class="bt-copy"><div class="bt-label" data-r="bootKind">Loading</div>
      <h1 data-r="bootSub"></h1><div class="bt-stats" data-r="bootStats"></div>
    </div>
    <div class="bt-plan" data-r="bootPlan"></div>
  </div>
  <div class="bt-progress" data-r="bootProgress" role="progressbar" aria-label="Loading">
    <div class="bt-row"><span data-r="bootLab">Starting</span><b data-r="bootPct">0%</b></div>
    <div class="bt-bar"><i data-r="bootBar"></i></div>
  </div>
</section>`;

// A circuit's closed outline as SVG path data in at least `samples` points: scale, then the margins at the left and top.
// Track positions are sampled at fixed distances from the start line; x(i) and y(i) give where point i is drawn.
function outline({ points, box }, scale, left, top, samples) {
  const n = points.length / 2, step = Math.max(1, Math.floor(n / samples));
  const x = (i) => (points[i * 2] - box[0]) * scale + left, y = (i) => (points[i * 2 + 1] - box[1]) * scale + top;
  let d = '';
  for (let i = 0; i < n; i += step) d += (i ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(i).toFixed(1);
  return { d: d + 'Z', x, y, step };
}

// Preserve the real aspect and orientation, including on very long circuits.
function courseSvg(track, large) {
  const [x0, y0, x1, y1] = track.box, scale = 600 / Math.max(x1 - x0, y1 - y0, 1);
  const w = (x1 - x0) * scale, h = (y1 - y0) * scale, { d, x, y } = outline(track, scale, 0, 0, large ? 1800 : 480);
  const dot = (i, r, cls) => '<circle class="' + cls + '" cx="' + x(i).toFixed(1) + '" cy="' + y(i).toFixed(1) + '" r="' + r + '"/>';
  const path = (cls) => '<path class="' + cls + '" pathLength="1" d="' + d + '"/>';
  return '<svg aria-hidden="true" viewBox="-30 -30 ' + (w + 60) + ' ' + (h + 60) + '" stroke-linejoin="round" fill="none">'
    + path('ap-outline') + (large ? path('bt-trace') + track.sectorMarks.map((i) => dot(i, 6, 'bt-split')).join('') : '')
    + dot(0, large ? 10 : 23, 'ap-start') + '</svg>';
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

export { wordmark, titleHtml, bootHtml, titlePage, outline, courseSvg, drawAlps };
