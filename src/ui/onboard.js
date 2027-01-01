// One cockpit atlas for the main cluster, lap timer and marshalling panel.
import { clamp } from '../core/math.js';
import { DISPLAY_SIZE, ATLAS_HEIGHT, MARSHAL, TIMING, SIGNAL, DIODES, PANELS } from '../world/instruments.js';
import { DASH, gearText, fmtClock, fmtGap, fmtLap, fmtRun, heldLamp, lapHeld } from './settings.js';

const INK = '#f5f2ec', DIM = '#8d93a3', HOT = '#ffc39a', ICE = '#9fd8ff', GREEN = '#62e6a0', AMBER = '#ffc45c';
const PANEL = '#04060b', DARK = '#12181e', COLD = '#064685', RED = '#9d130b';
const FLAGS = { BLUE: '#1282ff', GREEN: '#10d049', YELLOW: '#ffcf00', 'DOUBLE YELLOW': '#ffcf00' };
const AERO = { high: 'HIGH DF', low: 'LOW DRAG', brake: 'AIR BRAKE' };
const [W, H] = DISPLAY_SIZE, MID = W / 2, SIDE = 134, LEFT = SIDE / 2, RIGHT = W - LEFT;
const brakeHeat = t => t < 200 ? -1 : t > 700 ? 1 : 0;

// Archivo at normal width has tabular digits. A single width-limited draw per
// field keeps the digits aligned without measuring and placing each glyph.
function painter(ctx) {
  ctx.textAlign = 'center'; ctx.fontKerning = 'none';
  const fill = (x, y, w, h, color) => { ctx.fillStyle = color; ctx.fillRect(x, y, w, h); };
  const text = (value, x, y, size, width, color = INK, weight = 800) => {
    ctx.fillStyle = color; ctx.font = weight + ' ' + size + 'px Archivo, "Helvetica Neue", Arial, sans-serif';
    ctx.fillText(String(value), x, y, width);
  };
  const flag = (name, x, y, w, h, size) => {
    const double = name === 'DOUBLE YELLOW';
    fill(x, y, w, h, FLAGS[name] || INK);
    ctx.textBaseline = 'middle';
    if (double) text('DOUBLE', x + w / 2, y + h / 4, size, w - 10, PANEL);
    text(double ? 'YELLOW' : name, x + w / 2, y + h * (double ? .75 : .5), size, w - 10, PANEL);
    ctx.textBaseline = 'alphabetic';
  };
  return { ctx, fill, text, flag };
}

function drawWheel({ fill, text, flag }, s, speed, unit, h) {
  const { shift, marshal, dash: d, brakePage: alt } = s;
  const cap = (t, x, y, color = DIM) => text(t, x, y, 21, x === MID ? 226 : 120, color, 700);
  const racing = s.phase === 'racing', waiting = s.phase === 'formation' || s.phase === 'grid';
  const line = 'rgba(245,242,236,.24)';
  if (shift) fill(SIDE, 96, W - 2 * SIDE, 140, 'rgba(255,195,154,.18)');
  fill(0, 96, W, 2, line); fill(0, 236, W, 2, line);
  fill(SIDE - 1, 0, 2, 236, line); fill(W - SIDE - 1, 0, 2, 236, line);
  fill(0, 160, SIDE, 2, line); fill(W - SIDE, 160, SIDE, 2, line);

  if (marshal === 'BLUE' || marshal?.endsWith('YELLOW')) {
    flag(marshal, SIDE, 0, W - 2 * SIDE, 96, 48);
  } else if (alt) {
    text(Math.round(s.rpm), MID, 52, 55, 226, shift ? HOT : INK);
    cap('RPM  /  BRK °C', MID, 82);
  } else {
    const held = lapHeld(s);
    text(held ? fmtLap(s.lastLap) : fmtRun(racing ? s.lapTime : 0).slice(0, -2), MID, 48, 48, 226, held && s.lastLap <= s.bestLap ? GREEN : INK);
    if (racing && Number.isFinite(h.delta)) text(fmtGap(h.delta, 2), MID, 84, 31, 200, h.delta < 0 ? GREEN : AMBER);
    else cap(held ? 'LAST LAP' : 'LAP TIME', MID, 80);
  }
  text(gearText(s.gear), MID, 203, 142, 168, shift ? HOT : INK);
  const mode = s.isF1 ? (s.straightMode ? 'STRAIGHT' : 'CORNER') : AERO[s.aeroMode];
  if (s.isF1 && s.overtake) cap('OVERTAKE', MID, 227, s.overtake === 2 ? GREEN : ICE);
  else if (mode) cap(mode, MID, 227, s.straightMode || s.aeroMode === 'low' ? ICE : s.aeroMode === 'brake' ? AMBER : DIM);
  else if (alt) cap('BRAKES', MID, 227);
  if (h.tc) cap('TC', SIDE + 30, 124, AMBER);
  if (h.abs) cap('ABS', W - SIDE - 34, 124, AMBER);

  text(speed, LEFT, 58, 62, 118); cap(unit, LEFT, 84);
  if (alt) {
    text(d.bias.toFixed(1), RIGHT, 58, 57, 118); cap('BB %', RIGHT, 84);
    text('TC ' + (d.tc || 'OFF'), LEFT, 142, 36, 116, h.tc ? AMBER : ICE);
    text('ABS ' + (d.abs || 'OFF'), RIGHT, 142, 36, 116, h.abs ? AMBER : ICE);
  } else {
    const gap = racing && Number.isFinite(h.gap) ? Math.abs(h.gap) : -1;
    text(gap < 0 ? DASH : gap.toFixed(gap < 100 ? 1 : 0), RIGHT, 58, 62, 118, gap < 0 ? DIM : INK);
    cap(gap < 0 ? 'GAP' : (h.ahead ? '▲ ' : '▼ ') + h.code, RIGHT, 84);
    text(waiting ? DASH : s.timeLeft >= 0 ? fmtClock(Math.ceil(s.timeLeft)) : 'L' + s.lap + '/' + s.laps, LEFT, 143, 42, 116, ICE);
    text('P' + (s.place || DASH), RIGHT, 143, 42, 116, ICE);
  }
  for (let i = 0; i < 4; i++) {
    const t = alt ? d.brakes[i] : d.tread[i], heat = alt ? brakeHeat(t) : d.heat[i];
    text(Math.round(t) + '°C', i % 2 ? RIGHT : LEFT, i < 2 ? 192 : 226, 31, 116, heat < 0 ? ICE : heat > 0 ? AMBER : GREEN);
  }

  if (!s.energyName) {
    if (alt) text('LAP  ' + fmtRun(s.lapTime).slice(0, -1), MID, 285, 37, 480);
    else { text(Math.round(s.rpm), MID, 285, 38, 124, shift ? HOT : INK); cap('RPM', LEFT, 280); }
    return;
  }
  const charge = clamp(s.boostEnergy, 0, 1), power = Math.round(d.motorKW);
  fill(10, 246, 492, 48, 'rgba(159,216,255,.12)');
  fill(10, 246, 492 * charge, 48, s.boostActive ? '#8f5606' : s.regen ? '#166f3f' : charge < .15 ? '#b3261e' : '#245c83');
  text('SOC ' + Math.round(charge * 100) + '%', 122, 282, 36, 208);
  text((power < 0 ? 'REC ' + -power : power > 0 ? 'DEP ' + power : '0') + ' kW', 376, 282, 36, 228);
}

// The two Ferraris share the same four-corner measurements. Place the fields
// around the central gear according to each instrument's function.
function drawGT({ fill, text }, s, speed, unit, h) {
  const { dash: d, brakePage: alt, qualifying, shift } = s, lmh = s.carId === 'ferrari_499p';
  const valid = Number.isFinite(h.delta) && s.referenceLap > 0;
  const predicted = valid ? fmtLap(s.referenceLap + h.delta) : DASH;
  const diff = valid ? fmtGap(h.delta, 2) : DASH;
  const field = (x, y, w, label, value, color = INK, bg = DARK) => {
    fill(x + 1, y, w - 3, 52, bg);
    text(label, x + w / 2, y + 16, 17, w - 8, '#b2bccb');
    text(value, x + w / 2, y + 47, 33, w - 10, color);
  };
  const rpm = Math.round(s.rpm), gear = gearText(s.gear), bias = d.bias.toFixed(1), done = lapHeld(s);
  if (lmh) {
    const over = d.remaining < 0;
    field(2, 3, 175, done ? 'LAST' : 'LAP', done ? fmtLap(s.lastLap) : fmtRun(s.lapTime).slice(0, -1));
    field(177, 3, 158, 'Δ BEST', diff, !valid ? DIM : h.delta <= 0 ? GREEN : HOT);
    field(335, 3, 175, 'PREDICTED', predicted);
    fill(178, 58, 155, 179, shift ? RED : DARK);
    text('SOC ' + Math.round(100 * s.boostEnergy) + '%', MID, 89, 29, 144, s.regen ? GREEN : s.boostActive ? AMBER : INK);
    text(gear, MID, 218, 149, 144);
    text(unit, 88, 79, 19, 154, DIM); text('RPM', 423, 79, 19, 154, DIM);
    text(speed, 88, 130, 56, 151); text(rpm, 423, 130, 56, 156, shift ? HOT : INK);
    field(2, 241, 72, 'TC', d.tc || 'OFF', INK, h.tc ? RED : DARK);
    field(74, 241, 110, 'BB %', bias);
    field(184, 241, 158, over ? 'MJ OVER REF' : 'REF MJ LEFT', Math.abs(d.remaining).toFixed(1), d.remaining <= d.prediction ? HOT : INK);
    if (alt) field(342, 241, 168, 'MJ LAST LAP', d.laps ? d.last.toFixed(1) : DASH);
    else field(342, 241, 168, 'SHAFT kW', Math.round(d.shaftKW), d.shaftKW < 0 && s.regen ? GREEN : INK);
    fill(4, 295, 504 * s.boostEnergy, 6, s.regen ? GREEN : s.boostActive ? AMBER : ICE);
  } else {
    const lap = alt ? s.referenceLap : s.lastLap;
    fill(4, 4, qualifying ? 166 : 84, 46, DARK);
    text(qualifying ? 'QUALI' : 'RACE 1', qualifying ? 87 : 46, 36, 24, 78);
    if (!qualifying) field(90, 2, 81, unit, speed);
    field(341, 2, 88, 'BBAL', bias); field(429, 2, 81, 'LAPS', d.laps);
    text(rpm, MID, 32, 35, 116, shift ? HOT : INK);
    for (let i = 0; i < 12; i++) {
      const lit = s.rpm >= s.rpmShift * (i + .5) / 12;
      fill(173 + i * 14, 39, 11, 15, !lit ? DARK : shift ? '#ff2518' : INK);
    }
    fill(184, 62, 144, 124, shift ? '#ed2114' : INK);
    text(gear, MID, 173, 137, 126, shift ? INK : PANEL);
    field(2, 191, 90, 'ABS', d.abs || 'OFF', INK, h.abs ? RED : DARK);
    field(420, 191, 90, 'TC', d.tc || 'OFF', INK, h.tc ? RED : DARK);
    if (qualifying) field(92, 191, 328, done ? 'LAST LAP' : 'LAP TIME', done ? fmtLap(s.lastLap) : fmtRun(s.lapTime));
    else {
      field(92, 191, 108, 'EST L', d.fuel.toFixed(1), AMBER);
      field(200, 191, 112, 'LAP', d.laps ? d.last.toFixed(2) : DASH);
      field(312, 191, 108, 'PRED', d.laps ? d.prediction.toFixed(2) : DASH, GREEN);
    }
    field(2, 249, 172, alt ? 'BEST LAP' : 'PREV LAP', lap > 0 ? fmtLap(lap) : DASH, alt ? '#d2a7ff' : INK);
    fill(175, 249, 162, 52, !valid ? DARK : h.delta <= 0 ? '#005b25' : RED);
    text(valid ? diff : 'DIFF', MID, 289, 37, 150, valid ? INK : DIM);
    field(338, 249, 172, 'PRED LAP', predicted);
  }
  const top = lmh ? 151 : 73, height = lmh ? 37 : 51;
  text('P   BAR', 84, top, 19, 156, DIM);
  text(alt ? 'BRK °C' : 'T °C', 424, top, 18, 150, DIM);
  for (let i = 0; i < 4; i++) {
    const x = 4 + (i % 2) * 85, y = top + 8 + (i >> 1) * (height + 4), p = d.pressure[i];
    const t = alt ? d.brakes[i] : d.tread[i], heat = alt ? brakeHeat(t) : d.heat[i];
    fill(x, y, 81, height, p < 1.65 ? COLD : p > 1.9 ? RED : DARK);
    text(p.toFixed(2), x + 40, y + height / 2 + 11, 33, 75);
    fill(x + 338, y, 81, height, heat < 0 ? COLD : heat > 0 ? RED : DARK);
    text(Math.round(t), x + 378, y + height / 2 + 12, 35, 74);
  }
}

function drawPanels({ ctx, fill, text, flag }, s) {
  const marshal = s.carId === 'ferrari_499p', [x, y, w, h] = marshal ? MARSHAL : TIMING;
  const mid = x + w / 2;
  if (marshal) {
    const name = s.marshal || (s.phase === 'formation' ? 'FORMATION' : s.phase === 'grid' ? 'GRID' : '');
    if (name) flag(name, x, y, w, h, 68);
    if (FLAGS[name]) fill(...SIGNAL, FLAGS[name]);
    return;
  }
  // VBOX v1. Both LEDs indicate Δv at this station. The second takes over
  // above half range. Select ±5 km/h and hold dark within 0.1 km/h.
  const running = s.phase === 'racing' && s.lapTime > 0;
  if (running && Number.isFinite(s.speedDelta)) {
    const v = s.speedDelta * 3.6, strength = Math.abs(v) / 2.5;
    for (let i = 0; i < 2; i++) if (strength > i + .04) {
      ctx.globalAlpha = Math.min(1, strength - i);
      fill(...DIODES[i], v < 0 ? '#ff2610' : '#1aff59');
    }
    ctx.globalAlpha = 1;
  }
  ctx.textBaseline = 'middle';
  if (s.phase === 'finished' || (running && Number.isFinite(s.delta))) {
    text(running ? fmtGap(s.delta, 2) : fmtLap(s.lastLap), mid, y + h / 2, 68, w, INK, 700);
  } else {
    text(running ? 'REF LAP' : 'START LINE', mid, y + 14, 26, w, INK, 700);
    text(running ? fmtRun(s.lapTime).slice(0, -1) : Math.ceil(s.startDistance) + ' m', mid, y + 47, 37, w, INK, 700);
  }
}

function createOnboard(units) {
  const levels = [0, 1, 2].map(m => { const c = document.createElement('canvas'); c.width = W >> m; c.height = ATLAS_HEIGHT >> m; return c; });
  const contexts = levels.map(c => c.getContext('2d')), board = painter(contexts[0]);
  const display = { size: DISPLAY_SIZE, levels, dirty: false, rows: H };
  const held = {}, tcLamp = heldLamp(), absLamp = heldLamp();
  let last = -Infinity, figuresAt = -Infinity, gear, shift, signal, carId, brakePage, phase, lap, visible;
  document.fonts.ready.then(() => { last = -Infinity; visible = false; });

  function update(s, now) {
    held.tc = tcLamp(s.tc, now); held.abs = absLamp(s.abs, now);
    const cockpit = s.view === 'cockpit' && !s.rearView, gt = PANELS[s.carId];
    const changed = phase !== s.phase || lap !== s.lap || brakePage !== s.brakePage || carId !== s.carId;
    const refresh = changed || s.marshal !== signal || !visible;
    const prompt = cockpit && (refresh || s.gear !== gear || (s.shift && !shift));
    visible = cockpit && s.wheelDisplay;
    if (!s.wheelDisplay || (!prompt && now - last < (cockpit ? 50 : 500))) return;
    // The 499P can keep its previous signal in the lower atlas rows. Include
    // a pending change if two updates arrive before the renderer uploads.
    const aux = cockpit && gt && (refresh || s.carId === 'ferrari_296gt3' || (display.dirty && display.rows > H));
    last = now; gear = s.gear; shift = s.shift; signal = s.marshal;
    // Hold the gaps for 200 ms so their last digit stays legible.
    if (now - figuresAt >= 200 || changed) {
      carId = s.carId; phase = s.phase; lap = s.lap; brakePage = s.brakePage;
      const rival = s.gapAhead || s.gapBehind;
      figuresAt = now; held.delta = s.delta; held.gap = rival?.gap; held.code = rival?.code; held.ahead = !!s.gapAhead;
    }
    const [scale, unit] = units(), rows = display.rows = aux ? ATLAS_HEIGHT : H;
    board.ctx.textBaseline = 'alphabetic';
    board.fill(0, 0, W, rows, PANEL);
    (gt ? drawGT : drawWheel)(board, s, Math.round(s.speed * scale), unit.toUpperCase(), held);
    if (aux) drawPanels(board, s);
    for (let m = 1; m < levels.length; m++) {
      const w = W >> m, h = rows >> m;
      contexts[m].drawImage(levels[m - 1], 0, 0, 2 * w, 2 * h, 0, 0, w, h);
    }
    display.dirty = true;
  }
  return { update, display };
}

export { createOnboard };
