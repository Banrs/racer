// The HUD of a race: the timing tower, the lap times, the map, the car's panel, the drive cluster and what is said in the
// middle. It shares the frame's thread, so the page is written only where a value changed, and only as often as it can be
// read: the gear, the lamps, the pedals and the running lap every frame, the rest on two ticks.
import { DASH, AERO_NAMES, UNITS, el, fmtClock, fmtGap, fmtLap, fmtRun, gearText, heldLamp, lapHeld } from './settings.js';
import { DIAL_SVG, placeSun } from './menu.js';
import { createMinimap, sharpCanvas } from './minimap.js';
import { clamp } from '../core/math.js';

const TOWER_ROWS = 7, LAMPS = 15, PEDAL_SAMPLES = 100;
const FAST = 5000 / PEDAL_SAMPLES, SLOW = 200;          // ms: figures that count, and figures that are read (a last digit needs about 200 ms)

const hudHtml = `<section class="ag-sec ag-hud" aria-hidden="true">
  <div class="hud-pos">
    <div class="tw-ses"><b data-r="session">Race</b>${DIAL_SVG}</div>
    <div class="tw-lap"><span class="ag-cap" data-r="lapLab"></span><b data-r="lap"></b><span class="of" data-r="laps"></span><span class="rt" data-r="raceTime"></span></div>
    <div class="hud-gaps"><p><i>▲</i><span data-r="ga"></span></p><p><i>▼</i><span data-r="gb"></span></p></div>
    <div class="hud-tower" data-r="tower"></div>
  </div>
  <div class="hud-time">
    <div class="tm-card">
      <div class="tm-sectors"><span data-r="s0"></span><span data-r="s1"></span><span data-r="s2"></span></div>
      <div class="tm-main"><b data-r="place"></b><span class="of" data-r="cars"></span><span class="tm-clock" data-r="clock"></span></div>
      <div class="tm-row"><span class="ag-cap">Last</span><b data-r="last"></b></div>
      <div class="tm-row"><span class="ag-cap">Best</span><b data-r="best"></b></div>
      <div class="tm-row tm-delta" data-r="delta"><span class="ag-cap">Delta</span><b data-r="deltaTxt"></b></div>
    </div>
    <div class="tm-rate" data-r="rate" hidden><span><b data-r="fps"></b> FPS<span data-r="gpuTime"></span></span><span data-r="sceneSize"></span><i data-r="card"></i></div>
  </div>
  <div class="hud-map"><div class="hud-corner" data-r="corner"></div><canvas data-r="map"></canvas></div>
  <div class="hud-car">
    <div class="car-row"><span class="car-aero" data-r="aero"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2.5 20h13M8.5 20v-5.2M3 15.8l9-2.4"/><path class="fl" d="M13 12.6h8.2"/></svg><b data-r="aeroTxt"></b></span><span class="car-aids"><i data-r="tc">TC</i><i data-r="abs">ABS</i></span></div>
    <div class="car-row" data-r="tyres" hidden><span class="ty-name"><b data-r="tyC"></b><span data-r="tyName"></span></span><span class="ty-set"><i data-r="ty0"></i><i data-r="ty1"></i><i data-r="ty2"></i><i data-r="ty3"></i></span></div>
    <canvas data-r="trace"></canvas>
  </div>
  <div class="hud-drive" data-r="drive">
    <div class="rev" data-r="rev"></div>
    <div class="dr-band"><span class="dbar br"><i data-r="brk"></i></span><span class="hy" data-r="hyb"><i data-r="hybBar"></i><b data-r="hybTxt"></b></span><span class="dbar th"><i data-r="thr"></i></span></div>
    <div class="dr-main"><div class="rpm"><b data-r="rpm"></b><span class="ag-cap">rpm</span></div><div class="gearbox"><b data-r="gear"></b></div><div class="spd"><b data-r="speed"></b><span class="ag-cap" data-r="unit"></span></div></div>
  </div>
  <div class="hud-start" data-r="startLights"><i></i><i></i><i></i><i></i><i></i></div>
  <div class="hud-mid"><div class="hud-warn" data-r="warn"></div>
    <div class="hud-reset ag-prompt" data-r="reset"><kbd>R</kbd><kbd class="pad">Back</kbd>Reset to track</div>
    <div class="hud-form"><b data-r="formTitle"></b><span class="ag-cap" data-r="formHint"></span><span class="c" data-r="formC"></span><span class="k" data-r="formSkip">Skip to the start</span></div></div>
  <pre class="hud-net" data-r="net" title="Click to copy" hidden></pre>
</section>`;

// Writes to the page, each only where the value changed.
const text = (n, str) => { if (n.vText !== str) n.textContent = n.vText = str; };
const cls = (n, names) => { if (n.className !== names) n.className = names; };
const data = (n, key, v) => { if (n.dataset[key] !== v) n.dataset[key] = v; };
const prop = (n, name, v) => { if (n[name] !== v) n.style.setProperty(name, n[name] = v); };
const fill = (n, share) => { if (n.vFill !== share) n.style.transform = 'scaleX(' + (n.vFill = share) + ')'; };
const show = (n, on) => { if (n.hidden !== !on) n.hidden = !on; };

// The drive cluster stands under the car, on an F1 car's halo, or, where the wheel's own screen can be read, nowhere.
function driveLayout(s) {
  if (s.rearView) return 'normal';
  if (s.view === 'tcam' && s.haloHud) return 'halo';
  return s.view === 'cockpit' && s.wheelDisplay && (s.isF1 || s.displayPx >= 70) ? 'wheel' : 'normal';
}
// a timed race once its time is up: the leader's lap is the last, and so is everyone's who has the flag out
const timeUpText = (s) => (s.flagged || s.place === 1 ? 'Final lap' : 'Time up');

// settings: those in force; touch: ui.touch; message: ui.message
function createHud(section, R, { settings, touch, message }) {
  const calm = matchMedia('(prefers-reduced-motion: reduce)'), sun = section.querySelector('.sun'), minimap = createMinimap(R.map);
  const move = (node, frames, duration) => { if (!calm.matches) node.animate(frames, { duration, easing: 'cubic-bezier(.2,.8,.2,1)' }); };
  const sectors = [R.s0, R.s1, R.s2], tyres = [R.ty0, R.ty1, R.ty2, R.ty3], startLamps = [...R.startLights.children];
  const lamps = Array.from({ length: LAMPS }, () => el('i')), tcLamp = heldLamp(), absLamp = heldLamp();
  R.rev.append(...lamps);
  let snap = null, track = null, lastSlot = 0, slowAt = 0;
  let phase = '', lap = 0, place = 0, gear = null, lit = 0, fineAt = 0;      // (fineAt: the race time the car was last on its way)

  // ---- the tower: the leader, then the rows round the player
  const tower = Array.from({ length: TOWER_ROWS }, () => {
    const r = { row: el('div', 'tw-row'), pl: el('span', 'pl'), cb: el('span', 'cb'), cd: el('span', 'cd'), gp: el('span', 'gp'), id: null };
    r.row.append(r.pl, r.cb, r.cd, r.gp);
    R.tower.append(r.row);
    return r;
  });
  const places = new Map(), marks = new Map();      // by driver: the last place, and the mark of a place gained or lost
  function updateTower(s, now) {
    const st = s.standings, me = st.findIndex((e) => e.isPlayer), first = clamp(me - 3, 1, Math.max(1, st.length - TOWER_ROWS + 1));
    const racing = s.phase === 'racing' || s.phase === 'finished', was = tower.map((t) => t.id);
    if (racing) for (const e of st) {
      const old = places.get(e.id) ?? e.place;
      if (e.place !== old) marks.set(e.id, { cls: e.place < old ? ' gain' : ' loss', until: now + 1800 });
      places.set(e.id, e.place);
    }
    tower.forEach((t, k) => {
      const at = k ? first + k - 1 : 0, e = st[at];
      t.id = e?.id ?? null;
      if (!e) { cls(t.row, 'tw-row none'); return; }
      const mark = marks.get(e.id), gap = e.gap - st[me].gap;
      cls(t.row, 'tw-row' + (e.isPlayer ? ' me' : '') + (!k && first > 1 ? ' sep' : '') + (mark?.until > now ? mark.cls : ''));
      text(t.pl, String(e.place)); text(t.cd, e.code); prop(t.cb, '--c', e.color);
      data(t.cd, 't', e.tyre || '');                                       // (a race on tyres that wear: the compound)
      text(t.gp, racing && !e.isPlayer ? fmtGap(gap, 3) : '');
      cls(t.gp, 'gp' + (racing && Math.abs(at - me) === 1 && Math.abs(gap) < 1 ? ' near' : ''));      // (the fight the driver is in)
      // a row slides to its new slot, or fades in where the driver was not among them
      const from = was.indexOf(t.id);
      if (from !== k && was[k] !== null) move(t.row, from < 0 ? { opacity: [0, 1] } : { transform: ['translateY(' + (from - k) * 100 + '%)', 'none'] }, 440);
    });
  }

  // ---- the pedals over the last five seconds, newest at the right: the throttle over the brake
  const trace = sharpCanvas(R.trace), brakes = new Float32Array(PEDAL_SAMPLES), throttles = new Float32Array(PEDAL_SAMPLES);
  let head = 0;
  function drawTrace(s, steps) {
    // Below 20 Hz, hold the last reading through missed samples.
    const prev = (head + PEDAL_SAMPLES - 1) % PEDAL_SAMPLES;
    for (let i = 1; i < steps; i++) {
      brakes[head] = brakes[prev]; throttles[head] = throttles[prev];
      head = (head + 1) % PEDAL_SAMPLES;
    }
    brakes[head] = s.brake; throttles[head] = s.throttle;
    head = (head + 1) % PEDAL_SAMPLES;
    const k = trace.fit(), c = trace.ctx, { width: w, height: h } = R.trace;
    if (!w) return;
    const line = 1.6 * k, foot = h + line;                                  // (a pedal at rest draws its line just out of sight)
    c.clearRect(0, 0, w, h);
    c.fillStyle = 'rgba(245,242,236,.1)'; c.fillRect(0, h / 2, w, k);
    c.lineWidth = line; c.lineJoin = 'round';
    for (const [values, color] of [[brakes, '255,90,82'], [throttles, '98,230,160']]) {
      c.beginPath(); c.moveTo(-line, foot);
      for (let i = 0; i < PEDAL_SAMPLES; i++) c.lineTo(-line + i / (PEDAL_SAMPLES - 1) * (w + 2 * line), foot - values[(head + i) % PEDAL_SAMPLES] * (foot - 4 * k));
      c.lineTo(w + line, foot);
      c.fillStyle = 'rgba(' + color + ',.14)'; c.fill();
      c.strokeStyle = 'rgb(' + color + ')'; c.stroke();
    }
  }

  // Count complete frame intervals. Only a real pause resets the clock.
  let countedFrom = null, frames = 0;
  function resetRate() { lastSlot = 0; countedFrom = null; show(R.rate, false); }
  function countFrame(now, width, height, load) {
    if (!settings.showFps) { if (countedFrom !== null) resetRate(); return; }
    if (countedFrom === null) { countedFrom = now; frames = 0; return; }
    const elapsed = now - countedFrom;
    frames++;
    if (elapsed < 1000) return;
    const fps = frames * 1000 / elapsed;
    text(R.fps, fps < 1 ? fps.toPrecision(1) : String(Math.round(fps)));
    text(R.sceneSize, width + '×' + height);
    text(R.gpuTime, load?.ms > 0 ? ` · GPU ${load.ms.toFixed(1)} ms` : ''); text(R.card, load?.card || '');
    show(R.rate, true);
    countedFrom = now; frames = 0;
  }

  function everyFrame(s, now) {
    if (s.phase !== phase) {
      if (phase && s.phase === 'formation') reset();
      if ((phase === 'formation' || phase === 'grid') && s.phase === 'racing') message('Green flag', 'good', 2.5, 'flag');
      if (phase === 'racing' && s.phase === 'finished') message('Chequered flag', 'flag', 6);
      phase = section.dataset.phase = s.phase; slowAt = 0;
    }
    if (s.lap !== lap) {
      if (lap && s.lap > lap && s.lap === s.laps && phase === 'racing' && s.timeLeft < 0) message('Final lap', 'flag', 3.5);      // (a timed race: main.js)
      lap = s.lap; slowAt = 0;
    }
    if (s.place !== place) {
      text(R.place, String(s.place || DASH));
      if (place) move(R.place, { opacity: [0, 1], transform: ['translateY(' + (s.place < place ? 55 : -55) + '%)', 'none'] }, 440);
      place = s.place; slowAt = 0;
    }
    if (s.gear !== gear) {
      text(R.gear, gearText(s.gear));
      if (gear !== null) move(R.gear, { transform: ['scale(1.2)', 'none'] }, 260);
      gear = s.gear;
    }
    // the rev lamps come on one by one from 60 % of the shift point up to it
    const from = s.rpmShift * 0.6, on = clamp(Math.round((s.rpm - from) / (s.rpmShift - from) * LAMPS), 0, LAMPS);
    if (on !== lit) { lit = on; lamps.forEach((n, i) => n.classList.toggle('on', i < on)); }
    R.drive.classList.toggle('shift', s.shift);
    startLamps.forEach((n, i) => n.classList.toggle('on', i < s.startLights));
    fill(R.thr, Math.round(s.throttle * 40) / 40);
    fill(R.brk, Math.round(s.brake * 40) / 40);
    const held = lapHeld(s);
    text(R.clock, held ? fmtLap(s.lastLap) : fmtRun(phase === 'racing' ? s.lapTime : 0));
    R.clock.classList.toggle('pb', held && s.lastLap <= s.bestLap);
    R.tc.classList.toggle('on', tcLamp(s.tc, now));
    R.abs.classList.toggle('on', absLamp(s.abs, now));
    const layout = driveLayout(s);
    data(R.drive, 'layout', layout);
    if (layout === 'halo') for (const [name, v, unit] of [['--halo-x', s.haloHud.x, '%'], ['--halo-y', s.haloHud.y, '%'], ['--halo-span', s.haloHud.width, 'vw']]) prop(R.drive, name, (v * 100).toFixed(2) + unit);
  }

  function fastTick(s, steps) {
    const [scale, unit] = UNITS[settings.units], charge = Math.round(clamp(s.boostEnergy, 0, 1) * 100);
    drawTrace(s, steps);
    text(R.speed, String(Math.round(s.speed * scale))); text(R.unit, unit);
    text(R.rpm, String(Math.round(s.rpm / 50) * 50));
    // the charge, in the colour of what the store is doing: spending, harvesting, armed for an F1 car's Overtake, nearly empty
    const overtake = s.isF1 && s.overtake;
    show(R.hyb, !!s.energyName);
    fill(R.hybBar, charge / 100);
    text(R.hybTxt, (overtake ? 'Overtake' : s.energyName) + ' ' + charge + '%');
    data(R.hyb, 'does', overtake === 2 || (!s.isF1 && s.boostActive) ? 'spend' : s.regen ? 'charge' : overtake ? 'armed' : charge < 15 ? 'low' : '');
  }

  function slowTick(s, now) {
    const racing = phase === 'racing', formation = phase === 'formation', before = formation || phase === 'grid';
    updateTower(s, now);
    // a timed race counts its time down, not its laps
    const timed = s.timeLeft >= 0 && !before, left = timed && s.timeLeft > 0;
    text(R.lapLab, formation ? s.standingStart ? 'To grid' : 'To green' : before ? 'Grid' : left ? 'Light left' : timed ? timeUpText(s) : 'Lap');
    text(R.lap, before || (timed && !left) ? '' : left ? fmtClock(Math.ceil(s.timeLeft)) : String(s.lap));
    text(R.laps, before || timed ? '' : '/' + s.laps);
    const miles = settings.units === 'mph', d = s.formationLeft;
    const remaining = !Number.isFinite(d) ? DASH : miles ? (d / 1609.344).toFixed(2) + ' mi'
      : d < 1000 ? Math.ceil(d) + ' m' : (d / 1000).toFixed(2) + ' km';
    text(R.raceTime, formation ? remaining : fmtClock(s.raceTime));
    placeSun(sun, s.evening);
    const rival = (g) => (g && !before ? g.code + ' ' + fmtGap(Math.abs(g.gap), 3).slice(1) : DASH);
    text(R.ga, rival(s.gapAhead)); text(R.gb, rival(s.gapBehind));
    sectors.forEach((n, i) => {
      const { time, state } = s.sectors[i];
      cls(n, state !== 'none' ? state : racing && i === s.sector ? 'cur' : '');
      text(n, time > 0 ? time.toFixed(3) : 'S' + (i + 1));
    });
    text(R.cars, '/' + s.cars);
    text(R.last, fmtLap(s.lastLap)); text(R.best, fmtLap(s.bestLap));
    const delta = racing && Number.isFinite(s.delta);
    text(R.deltaTxt, delta ? fmtGap(s.delta, 3) : DASH);
    cls(R.delta, 'tm-row tm-delta' + (!delta ? '' : s.delta < 0 ? ' neg' : ' pos'));
    // the car: its wings, and on tyres that wear the compound and the tread left on each, blue while it is below its
    // temperature window, amber above it, outlined in red when nearly gone
    show(R.aero, !!s.aeroMode);
    data(R.aero, 'm', s.aeroMode); text(R.aeroTxt, (s.aeroNames || AERO_NAMES)[s.aeroMode] || '');
    const ty = s.tyres;
    show(R.tyres, !!ty);
    if (ty) {
      text(R.tyC, ty.code); data(R.tyC, 't', ty.code); text(R.tyName, ty.name);
      tyres.forEach((n, i) => {
        prop(n, '--t', String(Math.round(ty.tread[i] * 20) / 20));
        cls(n, (ty.state[i] < 0 ? 'cold' : ty.state[i] > 0 ? 'hot' : '') + (ty.tread[i] < 0.3 ? ' low' : ''));
      });
    }
    const corner = minimap.cornerAt(s.distance);
    if (corner) text(R.corner, corner);
    R.corner.classList.toggle('on', !!corner);
    // beyond the barriers: the seconds left to rejoin before the car is put back; the wrong way round
    const warn = !racing ? '' : s.outside ? 'Rejoin the circuit · ' + Math.ceil(s.outLeft) : s.wrongWay ? 'Wrong way' : '';
    if (warn) text(R.warn, warn);
    R.warn.classList.toggle('on', !!warn);
    // stranded for a few seconds: the way back to the track (not while a driver runs to the car at a Le Mans start)
    if (!racing || s.boarding || !(s.offTrack || s.wrongWay || s.speed < 3)) fineAt = s.raceTime;
    R.reset.classList.toggle('on', s.raceTime - fineAt > 3.5);
    if (formation) {
      const soon = !s.standingStart && s.timeToGreen <= 10.5;
      text(R.formTitle, s.standingStart || s.start === 'formation' ? 'Formation lap' : 'Rolling start');
      text(R.formHint, s.standingStart ? 'Returning to the grid' : 'Automatic until the green flag');
      cls(R.formC, soon ? 'c big' : 'c');
      text(R.formC, s.standingStart ? '' : soon ? String(Math.max(1, Math.ceil(s.timeToGreen))) : 'Green in ' + fmtClock(Math.ceil(s.timeToGreen)));
    }
  }

  function reset() {
    phase = ''; lap = place = fineAt = lastSlot = 0; gear = null;
    places.clear(); marks.clear(); brakes.fill(0); throttles.fill(0);
    for (const t of tower) t.id = null;
  }
  return {
    reset, resetRate,
    setTrack(t) { track = t; minimap.setTrack(t); },
    // s: Game.snapshot(); width, height: the picture as rendered, and load: { ms: the GPU's time for a frame, card: whose },
    // for the FPS counter
    update(s, now, width, height, load) {
      snap = s;
      countFrame(now, width, height, load);
      everyFrame(s, now);
      // Use fixed time slots. Rounding the interval to a whole number of
      // frames stretched five seconds of pedal history to 6.7 at 30 Hz.
      const slot = 1 + Math.floor(now / FAST), fast = slot !== lastSlot, whole = settings.hudMap === 'full';
      if (fast) {
        fastTick(s, lastSlot ? clamp(slot - lastSlot, 1, PEDAL_SAMPLES) : 1);
        lastSlot = slot;
      }
      if (fast || !(whole || touch.active)) minimap.draw(whole, s, now);       // (the road ahead glides at the screen's rate; a phone saves the work)
      if (now - slowAt >= SLOW) { slowAt = now; slowTick(s, now); }
    },
    // where the race stands, over the pause menu
    status() {
      const s = snap;
      if (!s || s.phase === 'formation') return track.name;
      return (s.timeLeft > 0 ? fmtClock(Math.ceil(s.timeLeft)) + ' left' : s.timeLeft === 0 ? timeUpText(s) : 'Lap ' + s.lap + '/' + s.laps) + ' · P' + (s.place || DASH);
    },
  };
}

export { hudHtml, createHud };
