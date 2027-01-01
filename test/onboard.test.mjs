// The steering wheel's screen: in every state of a race it draws whole words and figures, inside its panel and its columns.
import test from 'node:test';
import assert from 'node:assert/strict';
import { DISPLAY_SIZE, ATLAS_HEIGHT, PANELS } from '../src/world/instruments.js';
import { ZONE } from '../src/world/carslot.js';
import { CAR_CATALOG, decodeCarGeometry } from '../src/world/carassets.js';

const drawn = [];
class Ctx {
  set font(f) { this.px = +/(\d+)px/.exec(f)[1]; }
  fillText(t, x, y, max) { assert.ok([max, x, y].every(Number.isFinite), `${t} at ${x}, ${y}`); drawn.push({ t, x, y, w: Math.min(max, t.length * this.px * .6) }); }
  fillRect(...r) { assert.ok(r.every(Number.isFinite), `a box at ${r}`); }
  drawImage() {}
}

test('the wheel screen draws every state of a race inside its panel', async () => {
  globalThis.document = { createElement: () => { const c = new Ctx(); return { getContext: () => c }; }, fonts: { ready: Promise.resolve() } };
  const { createOnboard } = await import('../src/ui/onboard.js');
  const board = createOnboard(() => [3.6, 'km/h']), [W, H] = DISPLAY_SIZE;
  const base = {
    dash: { motorKW: 145, bias: 60, abs: 1, tc: 2, brakes: [411, 423, 597, 599],
      pressure: [1.69, 1.71, 1.75, 1.79], tread: [88.6, 91.2, 104, 101], heat: [0, 0, 1, -1],
      last: 86, laps: 11, prediction: 91, fuel: 27.8, remaining: 51, shaftKW: -166.2 },
    carId: 'ferrari_sf26', view: 'cockpit', wheelDisplay: true, isF1: true, energyName: 'ERS', phase: 'racing', speed: 91, gear: 7, rpm: 11800, rpmShift: 12200, shift: false,
    boostEnergy: 0.62, boostActive: false, regen: false, straightMode: false, aeroMode: 'high', overtake: 0, tc: false, abs: false, lap: 12, laps: 57, place: 18,
    timeLeft: -1, lapTime: 83.4567, lastLap: 0, bestLap: 0, delta: null, gapAhead: { code: 'MAR', gap: 12.34 }, gapBehind: null, tyres: { temp: [88.6, 91.2, 104, 101], state: [0, 0, 1, -1] },
  };
  const states = [
    {}, { brakePage: true }, { marshal: 'DOUBLE YELLOW' }, { marshal: 'BLUE' },
    { carId: 'alpenglow_arete_gt3', isF1: false, aeroMode: '', energyName: '', brakePage: true },
    { carId: 'redbull_rb17', isF1: false, aeroMode: 'brake', energyName: 'Hybrid', brakePage: true },
    { isF1: false, energyName: 'Hybrid' }, { isF1: false, aeroMode: 'brake', abs: true, tc: true }, { phase: 'grid', gear: 0, speed: 0, gapAhead: null, lapTime: 0, place: 0 },
    { phase: 'formation', timeLeft: 86400 }, { timeLeft: 0 }, { lapTime: 1.2, lastLap: 541.987, bestLap: 541.987, delta: -0.004 }, { delta: 75.4, shift: true, overtake: 1 },
    { gapAhead: null, gapBehind: { code: 'SOL', gap: 640 }, overtake: 2, boostActive: true, boostEnergy: 1 }, { gapAhead: { code: 'MAR', gap: NaN }, boostEnergy: 0, regen: true }, { tyres: null, gear: -1, phase: 'finished' },
  ];
  let now = 1000;
  function draw(change, dt = 1000) {
    const note = JSON.stringify(change);
    drawn.length = 0; board.display.dirty = false;
    board.update({ ...base, ...change }, now += dt);
    assert.ok(board.display.dirty, note);
    for (const { t, x, y, w } of drawn) {
      assert.doesNotMatch(t, /NaN|undefined|null|Infinity|object/, note);
      assert.ok(x - w / 2 >= -1 && x + w / 2 <= W + 1 && y > 10 && y <= board.display.rows, t + ' leaves the panel ' + note);
      if (!PANELS[change.carId] && y < 236) for (const line of [134, W - 134])
        assert.ok(x + w / 2 <= line + 1 || x - w / 2 >= line - 1, t + ' crosses a line ' + note);
    }
    return drawn.map(d => d.t);
  }
  for (const change of states) {
    const words = draw(change);
    assert.ok(words.includes('KM/H'));
    assert.equal(words.filter(t => /^\d+°C$/.test(t)).length, 4);
  }
  for (const carId of ['ferrari_296gt3', 'ferrari_499p']) {
    const gt = { carId, isF1: false, marshal: 'DOUBLE YELLOW', delta: .32, referenceLap: 96.53 };
    for (const brakePage of [false, true]) {
      const labels = draw({ ...gt, brakePage }, 1);
      assert.equal(board.display.rows, ATLAS_HEIGHT);
      assert.ok(labels.includes(brakePage ? '597' : '104'));
      assert.ok((carId.endsWith('499p') ? ['DOUBLE', 'YELLOW', '51.0'] : ['EST L', '27.8']).every(t => labels.includes(t)));
    }
  }
  const lmh = { carId: 'ferrari_499p', brakePage: true, marshal: 'DOUBLE YELLOW', dash: { ...base.dash, remaining: -2.7 } };
  assert.ok(draw(lmh).includes('MJ OVER REF'));
  assert.equal(board.display.rows, H);
  const green = { ...lmh, marshal: 'GREEN' };
  assert.ok(draw(green, 1).includes('GREEN'));
  assert.equal(board.display.rows, ATLAS_HEIGHT);
  board.display.dirty = false;
  board.update({ ...base, ...green, rearView: true }, now += 60);
  assert.equal(board.display.dirty, false);
  assert.ok(draw(green, 1).includes('GREEN'));
  const quali = draw({ carId: 'ferrari_296gt3', qualifying: true });
  assert.ok(quali.includes('QUALI') && quali.includes('LAP TIME') && !quali.includes('EST L') && !quali.includes('KM/H'));
  assert.ok(draw({ dash: { ...base.dash, motorKW: -81.2 }, regen: true }, 1).includes('REC 81 kW'));
  assert.equal(board.display.rows, H);
});

test('each calibrated panel covers its glass without lighting the housing', async () => {
  for (const meta of CAR_CATALOG) {
    const panels = PANELS[meta.id];
    if (!panels) continue;
    const { body: { positions: p, normals, indices, parts, zones } } = await decodeCarGeometry(meta);
    for (const project of panels) {
      const faces = new Uint8Array(zones.length), uv = [];
      for (let i = 0; i < zones.length; i++) if (zones[i] === ZONE.TRIM && !parts[i]) {
        const k = 3 * i;
        faces[i] = project(uv, p[k], p[k + 1], p[k + 2], normals, k);
        if (faces[i]) assert.ok(uv[0] > 0 && uv[0] < 1 && uv[1] > DISPLAY_SIZE[1] / ATLAS_HEIGHT && uv[1] < 1);
      }
      let lit = 0;
      for (let t = 0; t < indices.length; t += 3) if (faces[indices[t]] === 2) {
        assert.ok(faces[indices[t + 1]] && faces[indices[t + 2]], 'off-panel corner');
        lit++;
      }
      assert.ok(lit >= 2, meta.id);
    }
  }
});
