// Onboard graphics: the steering wheel's screen.
//
// Draw the steering wheel's display into a canvas that Cars.updateDisplay maps onto the wheel. It carries the F1
// drive readouts in cockpit view. In Le Mans the HUD also keeps its drive cluster if the wheel screen is too small.
//
// createOnboard(units) -> { update(snap, now), display }
//   units(): the speed units in force (settings.js UNITS)
//   display: { size: [w, h], levels: [canvas x3] (mip 0..2), dirty: bool }   the wheel's screen, redrawn by update()
// Snapshot fields used beyond the HUD's own (see Game.snapshot):
//   view 'cockpit' | ..., shift (the shift light), regen, aeroMode 'high' | 'low' | 'brake', wheelDisplay (bool),
//   isF1, straightMode, overtake, energyName, tyres { temp, state }
import { clamp } from '../core/math.js';
import { DISPLAY_SIZE } from '../render/cars.js';
import { DASH, gearText, fmtClock, fmtGap, fmtLap, fmtRun } from './settings.js';

const AERO_SHORT = { high: 'HIGH DF', low: 'LOW DRAG', brake: 'AIR BRAKE' };
const INK = '#f3efe8', DIM = '#8d93a3', HOT = '#ffc39a', ICE = '#9fd8ff', GREEN = '#62e6a0', AMBER = '#ffc45c', PANEL = '#04060b';
const FACE = 'Archivo, "Helvetica Neue", Arial, sans-serif';
// The grid: a narrow column on each side of the gear, over the battery's bar.
const SIDE = 134, ROW = [96, 160, 236], BAR = [10, 246, 492, 48];
const LAP_SHOWN = 4;      // s: how long the lap just finished stays up before the new one's clock
const FIGURES = 200;      // ms: how often the gap and the delta change, slow enough to read their last digit
const LAMP = 250;         // ms: how long an aid's lamp stays lit after it last cut in, so that it does not flicker

// The steering wheel's screen, one page laid out as a racing car's is: the lap time over a big gear in the middle, speed,
// lap and the left tyres down one side, the gap, the place and the right tyres down the other, and the battery along the
// foot. Drawn in the game's own type and colours, on a black panel. h: what update() holds between its ticks.
function drawDisplay(ctx, s, v, unit, h) {
  const W = DISPLAY_SIZE[0], H = DISPLAY_SIZE[1], MID = W / 2, LEFT = SIDE / 2, RIGHT = W - SIDE / 2;
  const type = (weight, px, color, stretch) => {
    ctx.font = weight + ' ' + px + 'px ' + FACE; ctx.fontStretch = stretch || 'condensed'; ctx.fillStyle = color; ctx.textAlign = 'center';
  };
  const cap = (text, x, y, color) => {
    type(700, 21, color || DIM, 'semi-condensed'); ctx.letterSpacing = '2px'; ctx.fillText(text, x + 1, y); ctx.letterSpacing = '0px';
  };
  // Figures in cells of one width, so that a number does not shift about as it counts.
  const num = (text, x, y, px, color, room) => {
    type(750, px, color);
    const cell = ctx.measureText('0').width, wide = (c) => (c >= '0' && c <= '9' ? cell : ctx.measureText(c).width);
    let w = 0; for (const c of text) w += wide(c);
    const k = Math.min(1, room / w); let at = x - w * k / 2;
    for (const c of text) { const a = wide(c) * k; ctx.fillText(c, at + a / 2, y, a * 1.02); at += a; }
  };
  const racing = s.phase === 'racing', waiting = s.phase === 'formation' || s.phase === 'grid', shift = s.shift;
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.textBaseline = 'alphabetic';
  ctx.fillStyle = PANEL; ctx.fillRect(0, 0, W, H);
  if (shift) { ctx.fillStyle = 'rgba(255,195,154,.18)'; ctx.fillRect(SIDE, ROW[0], W - 2 * SIDE, ROW[2] - ROW[0]); }
  ctx.fillStyle = 'rgba(243,239,232,.24)';
  ctx.fillRect(0, ROW[0], W, 2); ctx.fillRect(0, ROW[2], W, 2); ctx.fillRect(SIDE - 1, 0, 2, ROW[2]); ctx.fillRect(W - SIDE - 1, 0, 2, ROW[2]);
  ctx.fillRect(0, ROW[1], SIDE, 2); ctx.fillRect(W - SIDE, ROW[1], SIDE, 2);

  // the middle: the lap time, the difference to the best lap, the gear
  const held = s.lastLap > 0 && (s.phase === 'finished' || (racing && s.lapTime < LAP_SHOWN)), clock = held ? fmtLap(s.lastLap) : fmtRun(racing ? s.lapTime : 0);
  num(held ? clock : clock.slice(0, -2), MID, 48, 48, held && s.lastLap <= s.bestLap ? GREEN : INK, 226);
  if (racing && Number.isFinite(h.delta)) num(fmtGap(h.delta, 2), MID, 84, 31, h.delta < 0 ? GREEN : AMBER, 200);
  else cap('LAP TIME', MID, 80);
  type(800, 142, shift ? HOT : INK); ctx.fillText(gearText(s.gear), MID, 203);
  const mode = s.isF1 ? (s.straightMode ? 'STRAIGHT' : 'CORNER') : AERO_SHORT[s.aeroMode], low = s.aeroMode === 'low' || (s.isF1 && s.straightMode);
  if (mode) cap(s.isF1 && s.overtake ? 'OVERTAKE' : mode, MID, 227, s.isF1 && s.overtake ? (s.overtake === 2 ? GREEN : ICE) : low ? ICE : s.aeroMode === 'brake' ? AMBER : DIM);
  // driver aids at work
  if (h.tc) cap('TC', SIDE + 30, 124, AMBER);
  if (h.abs) cap('ABS', W - SIDE - 34, 124, AMBER);

  // the sides: speed and the gap to the car ahead (for the leader, to the one behind)
  num(String(v), LEFT, 58, 62, INK, 118); cap(unit.toUpperCase(), LEFT, 84);
  const gap = racing && Number.isFinite(h.gap) ? Math.abs(h.gap) : -1;
  num(gap < 0 ? DASH : gap < 100 ? gap.toFixed(1) : String(Math.round(gap)), RIGHT, 58, 62, gap < 0 ? DIM : INK, 118);
  if (gap < 0) cap('GAP', RIGHT, 84);
  else {
    cap(h.code, RIGHT + 9, 84);
    const x = RIGHT - 34, up = h.ahead ? 1 : -1;      // (an arrow up the road, or back down it)
    ctx.beginPath(); ctx.moveTo(x - 7, 77 + 6 * up); ctx.lineTo(x + 7, 77 + 6 * up); ctx.lineTo(x, 77 - 7 * up); ctx.fill();
  }
  // lap (a timed race counts down its time: 0:00 from when it is up) and place
  num(waiting ? DASH : s.timeLeft >= 0 ? fmtClock(Math.ceil(s.timeLeft)) : 'L' + s.lap + '/' + s.laps, LEFT, 143, 42, ICE, 116);
  num('P' + (s.place || DASH), RIGHT, 143, 42, ICE, 116);
  // tyre temperatures, front over rear: blue below the compound's window, amber above it
  for (let i = 0; i < 4; i++) {
    const t = s.tyres, hot = t ? t.state[i] : 0;
    num(t ? Math.round(t.temp[i]) + '\u00b0C' : DASH, i % 2 ? RIGHT : LEFT, i < 2 ? 192 : 226, 31, !t ? DIM : hot < 0 ? ICE : hot > 0 ? AMBER : GREEN, 116);
  }

  if (!s.energyName) return;
  // the battery, in deep colours that its white label reads against: amber spending, green charging, red nearly empty
  const charge = clamp(s.boostEnergy, 0, 1), [bx, by, bw, bh] = BAR;
  ctx.fillStyle = 'rgba(159,216,255,.12)'; ctx.fillRect(bx, by, bw, bh);
  ctx.fillStyle = s.boostActive ? '#8f5606' : s.regen ? '#166f3f' : charge < 0.15 ? '#b3261e' : '#245c83'; ctx.fillRect(bx, by, bw * charge, bh);
  num(s.energyName.toUpperCase() + ' ' + Math.round(charge * 100) + '%', MID, by + 36, 36, INK, bw - 20);
}

function createOnboard(units) {
  // the wheel's screen and its two smaller copies (mip levels)
  const levels = [0, 1, 2].map((m) => { const c = document.createElement('canvas'); c.width = DISPLAY_SIZE[0] >> m; c.height = DISPLAY_SIZE[1] >> m; return c; });
  const mctxs = levels.map((c, m) => { const x = c.getContext('2d'); if (m) x.imageSmoothingQuality = 'high'; return x; });
  const dctx = mctxs[0];
  const display = { size: DISPLAY_SIZE, levels, dirty: false };
  const held = { delta: null, gap: null, code: '', ahead: false, tc: false, abs: false };
  let last = 0, figuresAt = -Infinity, tcAt = -Infinity, absAt = -Infinity, gear = null, shift = false;

  function update(s, now) {
    // (the aids are watched every frame: they cut in for less than a tick)
    if (s.tc) tcAt = now;
    if (s.abs) absAt = now;
    // quick in the cockpit (a new gear and the shift light do not wait for the tick), a slow tick otherwise (it is
    // still on the wheel, far away)
    const cockpit = s.view === 'cockpit', prompt = cockpit && (s.gear !== gear || (s.shift && !shift));
    if (!s.wheelDisplay || (!prompt && now - last < (cockpit ? 50 : 500))) return;
    last = now; gear = s.gear; shift = s.shift;
    held.tc = now - tcAt < LAMP; held.abs = now - absAt < LAMP;
    if (now - figuresAt >= FIGURES) {
      const rival = s.gapAhead || s.gapBehind;
      figuresAt = now; held.delta = s.delta; held.gap = rival ? rival.gap : null; held.code = rival ? rival.code : ''; held.ahead = !!s.gapAhead;
    }
    const [scale, unit] = units();
    drawDisplay(dctx, s, Math.round(s.speed * scale), unit, held);
    for (let m = 1; m < 3; m++) mctxs[m].drawImage(levels[m - 1], 0, 0, levels[m].width, levels[m].height);
    display.dirty = true;
  }

  // the web font arrives after boot: redraw the wheel's screen with it
  document.fonts.ready.then(() => { last = 0; });
  return { update, display };
}

export { createOnboard };
