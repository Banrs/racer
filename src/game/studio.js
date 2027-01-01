// The garage's car on show: one of the models the game has in memory anyway, standing in the studio (render/studioroom.js)
// that takes the circuit's place in the renderer while it is open. Nothing of the circuit is released or built for it, so
// opening, closing and changing cars cost a frame or two; and because the studio needs nothing of the circuit either, it
// goes on while main.js builds one (driveout.js: the way from here to the race).
// From car to car the camera travels sideways out of one studio and into the next. There is only one: as the camera
// reaches the wall it goes on from the wall opposite, and the next car stands there.
import { halfArray } from '../gpu/device.js';
import { m4, smoothstep } from '../core/math.js';
import { carParams } from '../sim/race.js';
import { makeRenderState } from '../sim/vehicle.js';
import { PROBE_SIZE } from '../render/atmosphere.js';
import { StaticScene } from '../render/static.js';
import { RtScene } from '../render/rtscene.js';
import { DOOR, GATE, PANELS, WALL, relit, roomCube, roomMeshes } from '../render/studioroom.js';
import { createSignAtlas } from '../world/trackside/signs.js';
import { StudioCamera } from './studiocamera.js';
import { DriveOut } from './driveout.js';
import { placeOf } from './shot.js';
import { TEAMS, paintCar, tyreColor } from './teams.js';

const HEIGHT = 1500;                    // where the room hangs (m): above every circuit, out of reach of every ray that meets land
const EXPOSURE = 1 / 235;
const NO_GLOW = new Float32Array(4);
const SLIDE = 1.05, HASTE = 2;          // from one studio to the next (s), and how much faster when more steps wait
const WAKE = [0.05, 0.22, 0.32, 0.5, 0.6], RISE = 0.5;       // when each panel comes up after the room is entered, and how long it takes (s)

class Studio {
  // app: main.js's (renderer, cars, carModels, fx, rainFx, game)
  constructor(app) {
    this.app = app; this.on = false; this.car = null; this.film = null; this.rs = makeRenderState();
    this.camera = new StudioCamera(WALL - 2.2); this.world = m4.create();
    this.levels = new Float32Array(PANELS.length); this.sent = new Float32Array(PANELS.length);
    this.slide = null; this.woke = 0;
  }

  // The room as it is shown, or with its way out open (exit): made on the first use, kept after.
  async _room(exit) {
    this.signs ||= await createSignAtlas([]);
    this.cube ||= roomCube(PROBE_SIZE);
    this.faces ||= this.cube.faces.map((f) => new Float32Array(f.length));
    const rt = new RtScene(), scene = new StaticScene(rt), m = roomMeshes([0, HEIGHT, 0], exit), chunk = (mb) => { scene.add(mb, false, 'studio'); return scene.chunks.at(-1); };
    chunk(m.room);
    if (exit) chunk(m.way);
    // The panels light the car and show in its paint, but as in any studio picture they hang out of the camera's sight.
    const panels = chunk(m.panels);
    let day = null, blind = null;
    if (exit) { day = chunk(m.day); scene.rt = null; blind = chunk(m.blind); }
    scene.rainCaster = false;
    await scene.init(this.signs, this.app.renderer.atmo.cubeView);
    rt.build(null, true);
    panels.mesh.indexCount = 0;
    return { drawables: [scene, this.app.cars], rt, signTex: this.signs, faces: null, exposure: EXPOSURE, day, blind };
  }
  // The room with the way out, made before it is needed (leave)
  wayOut() { return this._open(true); }
  _open(exit) { const key = exit ? 'exit' : 'show'; return (this.rooms ??= {})[key] ??= this._room(exit).catch((e) => { this.rooms[key] = null; throw e; }); }

  // Opens on a car (its id), or changes to it: dir -1 or 1 travels to it from the left or the right, 0 puts it there.
  // Resolves to the camera once the car stands there.
  show(id, dir = 0) {
    const model = Math.max(0, this.app.carModels.findIndex((m) => m.id === id));
    this.wanted = true;
    if (this.on) { this._go(model, dir); return Promise.resolve(this.camera); }
    this.model = model;
    if (!this.opening) this.camera.reset();
    this.opening ||= this._open(false).finally(() => { this.opening = null; });
    return this.opening.then((room) => { if (this.wanted && !this.on) { this._enter(room); this._place(this.model); } return this.camera; });
  }
  _go(model, dir) {
    const s = this.slide;
    if (!dir) { this.slide = null; if (model !== this.model) this._place(model); return; }
    if (!s) {
      if (model !== this.model) this.slide = { at: 0, dir, next: model, then: null, haste: 1 };
    } else if (model === s.next) {
      s.then = null;
    } else {
      s.haste = HASTE;
      if (s.at >= 0.5) s.then = { model, dir };
      else if (model !== this.model) s.next = model;
      else {
        // Still on this side of the wall. Retrace the same camera
        // path without swapping the model or clearing its history.
        s.at = 1 - s.at; s.dir *= -1; s.next = model; s.back = true;
      }
    }
  }
  _enter(room) {
    const { renderer: r, cars, fx } = this.app;
    this.kept ??= { visible: cars.visible, blur: r.post.motionBlur, interior: cars.interior };
    this.woke = 0; this.slide = null; this.room = room;
    cars.visible = 1; cars.interior = -1; cars.cabinCar = 0;
    fx?.clear();
    this._air();
    this.levels.fill(0); this._relight(true);
    r.setRoom(room);
    this.on = true;
  }
  // No weather and no sun in here, whatever the last race left, a setting changed or the circuit being built sets meanwhile
  _air() {
    const { renderer: r, rainFx, fx } = this.app;
    rainFx.amount = rainFx.rate = 0; if (fx) fx.film = 0;
    r.lights.clearDynamic(); r.lights.level = 0;
    r.wetness = r.rain = r.rainRate = 0; r.fog[0] = 1e-7; r.flash[0] = 0;
    r.clouds.coverage = -1; r.clouds.cirrus = 0; r.clouds.genus = [0, 0, 0, 0]; r.clouds.overcast = 0;
    r.setMoonlit(false); r.sunDir[0] = 0; r.sunDir[1] = 1; r.sunDir[2] = 0; r.sunSin = 0.5; r.chaseTarget = null;
    r.shadows.anchor = null; r.vol.setClock(0); r.vol.setWeather(0); r.vol.clearShare = 1; r.vol.rainExt = 0; r.profile = false;
    r.post.motionBlur = this.kept.blur && !!(this.slide || this.film); r.post.whiteout = this.film?.flash ?? 0;
  }
  // The panels at this.levels: in the light on the car, in what its paint and the floor mirror
  _relight(all = false) {
    const { levels, sent, room } = this;
    if (!all && levels.every((v, q) => Math.abs(v - sent[q]) < 0.004 && (v > 0 || !sent[q]))) return;
    sent.set(levels);
    room.faces = relit(this.cube, levels, this.faces).map(halfArray);
    room.rt.dimLamps((q) => levels[q - 1]);
    if (!all) this.app.renderer.atmo.relightRoom(room.faces);
  }
  // Back to the circuit. The caller starts its race, which sets every car, the light and the weather.
  hide() {
    this.wanted = false; this.film = null; this.app.renderer.post.whiteout = 0;
    if (!this.on) return false;
    const { renderer: r, cars } = this.app;
    this.on = false; this.slide = null;
    cars.visible = this.kept.visible; cars.interior = this.kept.interior; r.post.motionBlur = this.kept.blur; this.kept = null;
    r.setRoom(null);
    return true;
  }

  // The room every car the game has fits into: the camera's one scale for all of them
  _largest() {
    const most = (key) => Math.max(...this.app.carModels.map((m) => m.dims[key] || 0));
    return { length: most('length'), width: most('width'), height: most('height') };
  }
  // Stands a model on the floor in its works livery, at rest: wheels down, wings at full attack, the running lamps on.
  _place(index) {
    const { cars, carModels } = this.app, m = this.car = carModels[index], rs = this.rs, team = TEAMS[0];
    this.model = index;
    cars.setModel(0, index);
    paintCar(cars, 0, m, { color: m.primary ?? team.primary, accent: m.accent ?? team.accent, pattern: m.pattern ?? 0, factory: true, number: team.numbers[0] },
      m.class === 'f1' ? tyreColor() : [0, 0, 0]);
    if (m.driverRig) cars.setCabin(0, 0, 0, 0);
    rs.rpmN = 0;
    this._stand(0);
    this._cut();
  }
  // The four tyres roll on the floor as the body moves on its suspension.
  _stand(z, film) {
    const D = this.car.dims, rs = this.rs, half = D.wheelbase / 2;
    const front = film?.front.drop ?? 0, rear = film?.rear.drop ?? 0;
    const pitch = Math.atan2(rear - front, D.wheelbase);
    rs.pos.set([0, HEIGHT - (front + rear) / 2, z]);
    rs.quat.set([Math.sin(pitch / 2), 0, 0, Math.cos(pitch / 2)]);
    rs.wheels.forEach((w, i) => {
      const back = i >= 2, axle = back ? film?.rear : film?.front;
      const radius = (back && D.wheelRadiusR) || D.wheelRadius;
      const x = (i & 1 ? 0.5 : -0.5) * (back ? D.trackR : D.trackF);
      w.steer = 0; w.spin = -z / radius; w.comp = axle?.comp ?? 0; w.press = axle?.press ?? 0;
      w.pos.set([x, HEIGHT + radius - w.press, z + (back ? half : -half)]);
    });
  }
  // nothing of the last picture belongs in the next
  _cut() { this.app.cars.resetMotion(0); this.app.renderer.resetHistory = true; }

  // One frame of the show. keys: the held keys (input.js), pad: the gamepad's menu state
  frame(dt, keys, pad, still) {
    if (this.film) return;
    const { renderer: r } = this.app, C = this.camera, held = (...codes) => (codes.some((c) => keys.has(c)) ? 1 : 0);
    C.steer(held('KeyD') - held('KeyA') + pad.turn, held('KeyW') - held('KeyS') - pad.tilt, held('ArrowDown', 'Minus', 'NumpadSubtract') - held('ArrowUp', 'Equal', 'NumpadAdd') + pad.zoom, dt);
    // the panels come up one after another round a car that has just come in, and go down behind the one left
    this.woke = still ? 9 : this.woke + Math.min(dt, 0.05);
    const s = this.slide;
    let side = 0;
    if (s) {
      const was = s.at;
      s.at = Math.min(1, s.at + Math.min(dt, 0.05) / SLIDE * s.haste);
      if (was < 0.5 && s.at >= 0.5) { this._place(s.next); this.woke = 0.12; }
      const k = smoothstep(0, 1, s.at) * 2;                    // 0 .. 1 to the wall, 1 .. 2 from the wall opposite
      side = (k < 1 ? k : k - 2) * s.dir;
      if (s.at >= 1) { this.slide = null; side = 0; if (s.then) this._go(s.then.model, s.then.dir); }
    }
    const leaving = s && (s.back || s.at < 0.5) ? 1 - 0.75 * smoothstep(0.1, 0.5, s.back ? 1 - s.at : s.at) : 1;
    for (let q = 0; q < DOOR; q++) this.levels[q] = (still ? 1 : smoothstep(0, RISE, this.woke - WAKE[q])) * leaving;
    C.update(dt, this.fit ??= this._largest(), r.width / r.height, still);
    this.world.set(C.world); this.world[13] += HEIGHT;
    if (side) {
      // as far to the side as the room is wide where the camera stands
      const W = this.world, far = side * Math.max(2, Math.sqrt(Math.max(0, (WALL - 1.9) ** 2 - W[12] ** 2 - W[14] ** 2)));
      for (let k = 0; k < 3; k++) W[12 + k] += W[k] * far;
    }
    // (the wall between them crosses the picture: 1 at its right edge, -1 at its left)
    this.app.ui.wipe(s ? s.dir * (s.at < 0.5 ? 1 - smoothstep(0.34, 0.5, s.at) : -smoothstep(0.5, 0.66, s.at)) : null);
    this._draw(dt, C.fovY, 0, 0.35);
  }
  _draw(dt, fovY, brake, lamps) {
    const { renderer: r, cars, fx } = this.app;
    this._air(); this._relight();
    cars.set(0, this.rs, brake, lamps, NO_GLOW);
    fx?.update(0);
    r.fovY = fovY;
    r.render(this.world, dt);
  }

  // The film of the car leaving (driveout.js), which main.js draws with roll() until it is done. It goes on from the picture
  // on show: the same car, camera and light, until that light is down and the room with the way out takes the place of this
  // one. Resolves to the film once that room is made.
  async leave(id) {
    const model = Math.max(0, this.app.carModels.findIndex((m) => m.id === id)), m = this.app.carModels[model], W = this.world, seen = this.on && !this.slide;
    const from = seen ? { place: placeOf([W[12], W[13] - HEIGHT, W[14]], [-W[8], -W[9], -W[10]], this.camera.fovY), levels: this.levels.slice() } : null;
    this.wanted = true; this.slide = null; this.exit = null; this.next = model;
    const film = this.film = new DriveOut(carParams(m), m.dims.wheelRadiusR ?? m.dims.wheelRadius, from), room = await this._open(true);
    if (this.film === film) this.exit = room;
    return film;
  }
  // One frame of it. loaded: how much of the circuit stands
  roll(dt, loaded) {
    const { renderer: r } = this.app, F = this.film, rs = this.rs, was = F.clock;
    if (this.exit && F.dark) { this._enter(this.exit); this._place(this.next); this.exit = null; }
    if (!this.on) return;
    const { day, blind } = this.room;
    F.update(dt, loaded, !!blind, r.width / r.height);
    this.levels.set(F.levels);
    if (blind) {
      blind.mesh.indexCount = Math.round(GATE.slats * (1 - F.gate)) * 6;
      day.mesh.indexCount = F.gate > 0 ? 6 : 0;
    }
    this._stand(-F.travel, F);
    rs.rpmN = F.rpm / F.p.limiterRpm;
    const { eye, f, fov } = F.view, b = f.map((v) => -v), g = Math.hypot(b[0], b[2]), x = [b[2] / g, 0, -b[0] / g];
    m4.fromBasis(this.world, x, [b[1] * x[2], b[2] * x[0] - b[0] * x[2], -b[1] * x[0]], b, [eye[0], eye[1] + HEIGHT, eye[2]]);
    this._draw(F.clock - was, fov, 0, 0.35 + 0.6 * F.lamps);
  }
}

export { Studio };
