// The track selector: every circuit as its own line in space (relief.js), with what its survey says of it, the player's best
// lap there and the day it is raced on. It is made from the circuit list alone, and nothing is loaded until one is selected.
import { CIRCUITS } from '../world/circuits/index.js';
import { circuitShape } from '../world/circuits/shape.js';
import { MEDALS, bestOf, loadProfile } from '../game/profile.js';
import { DASH, MENU_CARS, fmtLap, lapsText } from './settings.js';
import { fact } from './browse.js';
import { courseSvg } from './front.js';
import { Relief, heightScale } from './relief.js';

// what is known of a circuit, as rows for fact(): best is the player's record there in this car (profile.js bestOf), or null
function trackRows(def, shape, best, car) {
  const lap = Math.min(best?.trial || Infinity, best?.race || Infinity), medal = best?.medal >= 0 ? MEDALS[best.medal][0] + ' medal' : '';
  return [
    ['Length', (shape.length / 1000).toFixed(3), 'km', lapsText(def.laps) + ' as standard'],
    ['Corners', String(shape.corners), '', 'With a name'],
    ['Height', String(shape.rise), 'm', 'Lowest to highest point'],
    ['Steepest climb', shape.climb.toFixed(1), '%', 'Over 100 m'],
    ['Your best lap', lap < Infinity ? fmtLap(lap) : DASH, '', lap < Infinity ? [car, medal].filter(Boolean).join(' · ') : 'None yet in the ' + car],
  ];
}

// canSet() -> whether the player may choose (a lobby's guests may not); fixed(key) -> what a setting is held at here, or '';
// plan() -> where the title draws the circuit's plan (a rect, empty where it does not), for the way back there
function createTracks({ settings, setSetting, canSet, fixed, plan }) {
  const canvas = document.createElement('canvas'), relief = new Relief(canvas), calm = matchMedia('(prefers-reduced-motion: reduce)');
  const defOf = (id) => CIRCUITS.find((c) => c.id === id);
  let last = 0, open = false, pending = false;
  canvas.className = 'br-relief';
  canvas.setAttribute('aria-hidden', 'true');
  function request() {
    if (open && !pending) { pending = true; requestAnimationFrame(tick); }
  }
  function tick(now) {
    pending = false;
    if (!open) return;
    if (!calm.matches || relief.flight) request();
    const dt = Math.min(0.05, Math.max(0, (now - last) / 1000)); last = now;
    relief.still = calm.matches;
    relief.tick(dt, canvas.clientWidth, canvas.clientHeight, Math.min(2, devicePixelRatio || 1));
  }
  calm.addEventListener?.('change', request);
  return {
    name: 'tracks', title: 'Circuits',
    help: [[['←', '→'], 'D-pad', 'Circuit'], [['↑', '↓'], null, 'Conditions'], [['A', 'D'], 'R stick', 'Turn'], [['Enter'], 'A', 'Select'], [['Esc'], 'B', 'Back']],
    groups: () => [{ label: '', items: CIRCUITS.map((c) => ({ id: c.id, name: c.shortName, mark: courseSvg(circuitShape(c.id)) })) }],
    current: () => settings.circuit,
    blocked: () => (canSet() ? '' : 'The host chooses'),
    rows: () => ['timeOfDay', 'weather'].map((key) => ({ key, fixed: fixed(key) })),
    open() { open = true; last = performance.now(); relief.flight = null; relief.release(); request(); },
    show(id, { kicker, name, facts, note, stage }) {
      const def = defOf(id), shape = circuitShape(id), car = MENU_CARS.find((c) => c.id === settings.car)?.name ?? 'car';
      kicker.textContent = def.env.heightfield ? 'Built from survey data' : 'Alpenglow original'; name.textContent = def.name;
      facts.replaceChildren(...trackRows(def, shape, bestOf(loadProfile(), id, settings.car), car).map((row) => fact(...row)));
      note.textContent = 'Heights are drawn ' + heightScale(shape) + ' times as tall.';
      stage.setAttribute('role', 'img'); stage.setAttribute('aria-label', 'The course of ' + def.name);
      if (canvas.parentNode !== stage) stage.append(canvas);
      relief.show(shape); request();
    },
    layout(f) { relief.frame = f; request(); },
    look: { hold: () => relief.hold(), drag(...args) { relief.drag(...args); request(); }, release: (dt) => relief.release(dt), zoom() {} },
    turn(turn, tilt) { if (turn || tilt) { relief.steer(turn, tilt); request(); } },
    // the one selected lies down into the plan at the title's corner
    leaving() { const rect = plan(); return calm.matches || !rect.width ? null : relief.fly(rect); },
    choose(id) { if (id !== settings.circuit) setSetting('circuit', id); },
    close() { open = false; },
  };
}

export { createTracks, trackRows };
