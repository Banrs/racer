// Onboard graphics: the steering wheel's screen.
//
// Draw the steering wheel's display into a canvas that Cars.updateDisplay maps onto the wheel. It carries the F1
// drive readouts in cockpit view. In Le Mans the HUD also keeps its drive cluster if the wheel screen is too small.
//
// createOnboard(opts) -> { update(snap, now), display }
//   opts: { unitK(): speed scale m/s -> shown unit, unitName(): 'km/h' | 'mph' }
//   display: { size: [w, h], levels: [canvas x3] (mip 0..2), dirty: bool }   the wheel's screen, redrawn by update()
// Snapshot fields used beyond the standard HUD contract (all optional, see Game.snapshot):
//   view 'cockpit' | ..., shift (the shift light), regen, aeroMode 'high' | 'low' | 'brake', wheelDisplay (bool),
//   isF1, straightMode, overtake, energyName
import { clamp } from '../core/math.js';
import { DISPLAY_SIZE } from '../render/cars.js';
import { MINUS, DASH, gearText, fmtClock } from './settings.js';

const AERO_SHORT = { high: 'HIGH DF', low: 'LOW DRAG', brake: 'AIR BRAKE' };

const deltaText = (d) => (d < 0 ? MINUS : '+') + Math.abs(d).toFixed(2);
// 1:42.3
function runText(t) {
  if (!(t > 0) || !isFinite(t)) return '0:00.0';
  const ds = Math.floor(t * 10), s = ((ds % 600) / 10) | 0;
  return ((ds / 600) | 0) + ':' + (s < 10 ? '0' : '') + s + '.' + (ds % 10);
}

// The steering wheel's screen: gear in the middle, speed and the lap on the left, delta and energy on the right.
// Drawn in the game's own type and colours, on a black panel.
function drawDisplay(ctx, s, v, unit) {
  const W = DISPLAY_SIZE[0], H = DISPLAY_SIZE[1];
  const INK = '#f3efe8', DIM = '#8d93a3', HOT = '#ffc39a', ICE = '#9fd8ff', GREEN = '#62e6a0', AMBER = '#ffc45c';
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#04060b'; ctx.fillRect(0, 0, W, H);
  const font = (weight, px, stretch) => {
    ctx.font = weight + ' ' + px + 'px Archivo, "Helvetica Neue", Arial, sans-serif';
    if ('fontStretch' in ctx) ctx.fontStretch = stretch || 'condensed';
  };
  const cap = (text, x, y, align, color) => {
    font(700, 22, 'semi-condensed'); if ('letterSpacing' in ctx) ctx.letterSpacing = '2.5px';
    ctx.fillStyle = color || DIM; ctx.textAlign = align; ctx.textBaseline = 'alphabetic'; ctx.fillText(text, x, y);
    if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';
  };
  const racing = s.phase === 'racing';
  const rshift = s.rpmShift || (s.rpmMax || 15000) * 0.97;
  const shift = !!s.shift;
  const e = Math.round(clamp(s.boostEnergy || 0, 0, 1) * 100), enCol = s.boostActive ? INK : s.regen ? GREEN : e < 15 ? AMBER : ICE;
  const dl = s.delta, hasDelta = typeof dl === 'number' && isFinite(dl) && racing;
  if (s.isF1) {
    // Keep the readouts on either side of the centreline, which can be occluded by the wheel mount.
    cap(s.straightMode ? 'STRAIGHT' : 'CORNER', 22, 31, 'left', s.straightMode ? ICE : DIM);
    cap('OVERTAKE', W - 22, 31, 'right', s.overtake === 2 ? GREEN : s.overtake === 1 ? ICE : DIM);
    const lit = Math.round(clamp((s.rpm / rshift - 0.6) / 0.4, 0, 1) * 15);
    for (let i = 0; i < 15; i++) {
      ctx.fillStyle = shift ? ICE : i >= lit ? '#262b36' : i < 5 ? GREEN : i < 10 ? '#ff5148' : '#6ab8ff';
      const x = i < 8 ? 22 + i * 25 : 292 + (i - 8) * 30;
      ctx.fillRect(x, 43, 20, 12);
    }
    ctx.fillStyle = shift ? 'rgba(255,195,154,.16)' : 'rgba(243,239,232,.06)';
    ctx.fillRect(22, 72, 196, 158);
    ctx.strokeStyle = shift ? HOT : 'rgba(243,239,232,.4)'; ctx.lineWidth = 3; ctx.strokeRect(22, 72, 196, 158);
    font(800, 158); ctx.fillStyle = shift ? HOT : INK; ctx.textAlign = 'center'; ctx.fillText(gearText(s.gear), 120, 205);
    font(750, 86); ctx.fillStyle = INK; ctx.fillText(String(v), 391, 144, 198);
    cap(unit.toUpperCase(), 391, 169, 'center');
    const gap = s.gapAhead && racing && Number.isFinite(s.gapAhead.gap);
    cap(hasDelta ? 'DELTA' : gap ? 'GAP' : 'POS', 292, 217, 'left');
    font(750, 45); ctx.textAlign = 'right'; ctx.fillStyle = hasDelta ? (dl < 0 ? GREEN : AMBER) : INK;
    ctx.fillText(hasDelta ? deltaText(dl) : gap ? Math.abs(s.gapAhead.gap).toFixed(2) : String(s.place || DASH), W - 22, 219, 108);
    ctx.fillStyle = 'rgba(243,239,232,.16)'; ctx.fillRect(22, 246, 196, 2); ctx.fillRect(292, 246, 198, 2);
    cap('RPM', 22, 282, 'left');
    cap('ERS', 292, 282, 'left');
    font(800, 38); ctx.textAlign = 'right'; ctx.fillStyle = INK; ctx.fillText(String(Math.round(s.rpm / 50) * 50), 218, 284, 123);
    ctx.fillStyle = enCol; ctx.fillText(e + '%', W - 22, 284);
    ctx.fillStyle = 'rgba(159,216,255,.2)'; ctx.fillRect(292, 293, 198, 6);
    ctx.fillStyle = enCol; ctx.fillRect(292, 293, 198 * e / 100, 6);
    return;
  }
  // frame lines
  ctx.fillStyle = 'rgba(243,239,232,.16)';
  ctx.fillRect(18, 52, W - 36, 2); ctx.fillRect(18, H - 60, W - 36, 2);
  // top row: position, lap, energy
  cap('P', 22, 38, 'left'); font(800, 34); ctx.fillStyle = INK; ctx.textAlign = 'left'; ctx.fillText(String(s.place || DASH), 40, 40);
  // (a timed race counts down its time: 0:00 from when it is up)
  const timed = s.timeLeft >= 0;
  cap(timed ? 'TIME' : 'LAP', 118, 38, 'left'); font(800, 34); ctx.fillStyle = INK; ctx.textAlign = 'left';
  ctx.fillText(s.phase === 'formation' || s.phase === 'grid' ? DASH : timed ? fmtClock(Math.ceil(s.timeLeft)) : (s.lap || 1) + '/' + (s.laps || 1), timed ? 186 : 172, 40);
  const charge = e + '%', energyName = String(s.energyName || 'Hybrid').toUpperCase();
  font(800, 34); ctx.fillStyle = enCol; ctx.textAlign = 'right'; ctx.fillText(charge, W - 22, 40);
  cap(energyName, W - 22 - ctx.measureText(charge).width - 14, 38, 'right');
  // gear
  ctx.fillStyle = shift ? 'rgba(255,195,154,.16)' : 'rgba(243,239,232,.06)';
  ctx.fillRect(W / 2 - 74, 66, 148, 166);
  ctx.strokeStyle = shift ? HOT : 'rgba(243,239,232,.4)'; ctx.lineWidth = 3; ctx.strokeRect(W / 2 - 74, 66, 148, 166);
  font(800, 170); ctx.fillStyle = shift ? HOT : INK; ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
  ctx.fillText(gearText(s.gear), W / 2, 211);
  // left: speed
  font(750, 92); ctx.fillStyle = INK; ctx.textAlign = 'right'; ctx.fillText(String(v), 168, 156);
  cap(unit.toUpperCase(), 168, 186, 'right');
  // right: delta to the best lap, or the gap ahead until there is one
  if (hasDelta) {
    font(750, 62); ctx.fillStyle = dl < 0 ? GREEN : AMBER; ctx.textAlign = 'right'; ctx.fillText(deltaText(dl), W - 22, 148);
    cap('DELTA', W - 22, 186, 'right');
  } else if (s.gapAhead && racing) {
    font(750, 62); ctx.fillStyle = INK; ctx.textAlign = 'right'; ctx.fillText(Math.abs(s.gapAhead.gap).toFixed(1), W - 22, 148);
    cap('TO ' + (s.gapAhead.code || 'CAR'), W - 22, 186, 'right');
  } else { font(750, 62); ctx.fillStyle = DIM; ctx.textAlign = 'right'; ctx.fillText(DASH + '.' + DASH + DASH, W - 22, 148); cap('DELTA', W - 22, 186, 'right'); }
  // bottom row: lap clock, aero mode, energy bar
  font(750, 36); ctx.fillStyle = INK; ctx.textAlign = 'left'; ctx.fillText(racing ? runText(s.lapTime) : '0:00.0', 22, H - 18);
  const m = s.aeroMode || 'high';
  cap(String(AERO_SHORT[m] || m).toUpperCase(), W / 2, H - 22, 'center', m === 'low' ? ICE : m === 'brake' ? AMBER : DIM);
  const bx = W - 22 - 150, by = H - 40, bw = 150, bh = 16;
  ctx.fillStyle = 'rgba(159,216,255,.2)'; ctx.fillRect(bx, by, bw, bh);
  ctx.fillStyle = enCol; ctx.fillRect(bx, by, bw * e / 100, bh);
  ctx.fillStyle = '#04060b'; for (let k = 1; k < 10; k++) ctx.fillRect(bx + bw * k / 10 - 1, by, 2, bh);
  // driver aids at work
  if (s.tc || s.abs) cap((s.tc ? 'TC ' : '') + (s.abs ? 'ABS' : ''), 22, 84, 'left', AMBER);
}

function createOnboard({ unitK, unitName }) {
  // the wheel's screen and its two smaller copies (mip levels)
  const levels = [0, 1, 2].map((m) => { const c = document.createElement('canvas'); c.width = DISPLAY_SIZE[0] >> m; c.height = DISPLAY_SIZE[1] >> m; return c; });
  const mctxs = levels.map((c, m) => { const x = c.getContext('2d'); if (m) x.imageSmoothingQuality = 'high'; return x; });
  const dctx = mctxs[0];
  const display = { size: DISPLAY_SIZE, levels, dirty: false };
  let last = 0;

  function update(s, now) {
    // quick in the cockpit, a slow tick otherwise (it is still on the wheel, far away)
    if (!s.wheelDisplay || now - last < (s.view === 'cockpit' ? 50 : 500)) return;
    last = now;
    drawDisplay(dctx, s, Math.round(s.speed * unitK()), unitName());
    for (let m = 1; m < 3; m++) mctxs[m].drawImage(levels[m - 1], 0, 0, levels[m].width, levels[m].height);
    display.dirty = true;
  }

  // the web font arrives after boot: redraw the wheel's screen with it
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { last = 0; });
  return { update, display };
}

export { createOnboard };
