// The steering wheel's screen: in every state of a race it draws whole words and figures, inside its panel and its columns.
import test from 'node:test';
import assert from 'node:assert/strict';
import { DISPLAY_SIZE } from '../src/render/cars.js';

const drawn = [];
class Ctx {
  constructor() { this.px = 10; this.align = 'center'; }
  set font(f) { this.px = +/(\d+)px/.exec(f)[1]; }
  measureText(t) { return { width: t.length * this.px * 0.5 }; }
  fillText(t, x, y) { assert.ok(Number.isFinite(x) && Number.isFinite(y), `${t} at ${x}, ${y}`); drawn.push({ t, x, y, w: t.length * this.px * 0.5 }); }
  fillRect(...r) { assert.ok(r.every(Number.isFinite), `a box at ${r}`); }
}
for (const f of ['setTransform', 'beginPath', 'moveTo', 'lineTo', 'fill', 'drawImage']) Ctx.prototype[f] = () => {};

test('the wheel screen draws every state of a race inside its panel', async () => {
  globalThis.document = { createElement: () => { const c = new Ctx(); return { getContext: () => c }; }, fonts: { ready: Promise.resolve() } };
  const { createOnboard } = await import('../src/ui/onboard.js');
  const board = createOnboard(() => [3.6, 'km/h']), [W, H] = DISPLAY_SIZE;
  const base = {
    view: 'cockpit', wheelDisplay: true, isF1: true, energyName: 'ERS', phase: 'racing', speed: 91, gear: 7, rpm: 11800, rpmShift: 12200, shift: false,
    boostEnergy: 0.62, boostActive: false, regen: false, straightMode: false, aeroMode: 'high', overtake: 0, tc: false, abs: false, lap: 12, laps: 57, place: 18,
    timeLeft: -1, lapTime: 83.4567, lastLap: 0, bestLap: 0, delta: null, gapAhead: { code: 'MAR', gap: 12.34 }, gapBehind: null, tyres: { temp: [88.6, 91.2, 104, 101], state: [0, 0, 1, -1] },
  };
  const states = [
    {}, { isF1: false, energyName: 'Hybrid' }, { isF1: false, aeroMode: 'brake', abs: true, tc: true }, { phase: 'grid', gear: 0, speed: 0, gapAhead: null, lapTime: 0, place: 0 },
    { phase: 'formation', timeLeft: 86400 }, { timeLeft: 0 }, { lapTime: 1.2, lastLap: 541.987, bestLap: 541.987, delta: -0.004 }, { delta: 75.4, shift: true, overtake: 1 },
    { gapAhead: null, gapBehind: { code: 'SOL', gap: 640 }, overtake: 2, boostActive: true, boostEnergy: 1 }, { gapAhead: { code: 'MAR', gap: NaN }, boostEnergy: 0, regen: true }, { tyres: null, gear: -1, phase: 'finished' },
  ];
  let now = 1000;
  for (const change of states) {
    drawn.length = 0; board.display.dirty = false; board.update({ ...base, ...change }, now += 1000);
    const note = JSON.stringify(change);
    assert.ok(board.display.dirty && drawn.length > 20, note);
    for (const d of drawn) {
      assert.doesNotMatch(d.t, /NaN|undefined|null|Infinity|object/, note);
      assert.ok(d.x - d.w / 2 >= -1 && d.x + d.w / 2 <= W + 1 && d.y > 10 && d.y <= H, `${d.t} at ${d.x.toFixed(0)}, ${d.y} leaves the panel: ${note}`);
    }
    // no text crosses the lines between the columns
    for (const d of drawn) if (d.y < 236) for (const line of [134, W - 134]) assert.ok(d.x + d.w / 2 <= line + 1 || d.x - d.w / 2 >= line - 1, `${d.t} crosses a line: ${note}`);
  }
});
