// The garage's car on show: one of the models the game has in memory anyway, standing in the studio (render/studioroom.js)
// that takes the circuit's place in the renderer while it is open. Nothing of the circuit is released or built, so opening,
// closing and changing cars cost a frame or two. The room is made on the first visit.
import { halfArray } from '../gpu/device.js';
import { makeRenderState } from '../sim/vehicle.js';
import { PROBE_SIZE } from '../render/atmosphere.js';
import { StaticScene } from '../render/static.js';
import { RtScene } from '../render/rtscene.js';
import { roomCube, roomMeshes, WALL } from '../render/studioroom.js';
import { createSignAtlas } from '../world/trackside/signs.js';
import { StudioCamera } from './studiocamera.js';
import { TEAMS, paintCar, tyreColor } from './teams.js';

const RISE = 300;                       // how far above the land the room hangs (m): out of reach of every ray that meets land
const EXPOSURE = 1 / 390;
const NO_GLOW = new Float32Array(4);

class Studio {
  // app: main.js's (renderer, cars, carModels, sampler, fx, ui)
  constructor(app) { this.app = app; this.on = false; this.car = null; this.camera = new StudioCamera(WALL - 2.2); this.rs = makeRenderState(); }

  async _build(y) {
    const { renderer } = this.app, rt = new RtScene(), scene = new StaticScene(rt), { room, panels } = roomMeshes([0, y, 0]);
    scene.add(room, false, 'studio'); scene.add(panels, false, 'studio-panels');
    scene.rainCaster = false;
    const signs = await createSignAtlas([]);
    await scene.init(signs, renderer.atmo.cubeView);
    rt.build(null);
    // The panels light the car and show in its paint, but as in any studio picture they hang out of the camera's sight.
    scene.chunks.at(-1).mesh.indexCount = 0;
    this.y = y; this.scene = scene; this.rt = rt; this.signs = signs;
    this.faces ||= roomCube(PROBE_SIZE).map(halfArray);
  }
  _free() {
    if (!this.scene) return;
    for (const p of this.scene.pools) { p.vb.destroy(); p.ib.destroy(); }
    this.rt.scene.destroy(); this.signs.destroy(); this.scene = null;
  }

  // Opens on a car (its id), or changes to it. Resolves to the camera once the car stands there.
  show(id) {
    const model = Math.max(0, this.app.carModels.findIndex((m) => m.id === id));
    this.wanted = true;
    if (this.on) { if (model !== this.model) this._place(model); return Promise.resolve(this.camera); }
    if (!this.opening) this.camera.reset();
    const { sampler } = this.app, y = Math.round(sampler.height(0, 0) + RISE);
    this.model = model;
    this.opening ||= (async () => {
      if (this.y !== y || !this.scene) { this._free(); await this._build(y); }
    })().finally(() => { this.opening = null; });
    return this.opening.then(() => { if (this.wanted && !this.on) this._enter(); return this.camera; });
  }
  _enter() {
    const { renderer: r, cars, fx, rainFx, game } = this.app;
    this.on = true;
    this.kept = { visible: cars.visible, blur: r.post.motionBlur };
    cars.visible = 1; cars.interior = -1; cars.cabinCar = 0;
    fx?.clear(); rainFx.amount = 0;
    r.lights.clearDynamic(); r.lights.level = 0;
    r.wetness = r.rain = r.rainRate = 0; r.fog[0] = 1e-7; r.flash[0] = 0;
    r.clouds.coverage = -1; r.clouds.cirrus = 0; r.clouds.genus = [0, 0, 0, 0]; r.clouds.overcast = 0;
    r.setMoonlit(false); r.sunDir[0] = 0; r.sunDir[1] = 1; r.sunDir[2] = 0; r.sunSin = 0.5; r.chaseTarget = null;
    r.shadows.anchor = null; r.post.motionBlur = false; r.vol.setClock(0); r.profile = false;
    r.setRoom({ drawables: [this.scene, cars], rt: this.rt, signTex: this.signs, faces: this.faces, exposure: EXPOSURE });
    if (game) game.events.length = 0;                // (nothing goes on happening out there meanwhile)
    this._place(this.model);
  }
  // Back to the circuit. The caller starts its race or its demo again, which sets every car, the light and the weather.
  hide() {
    this.wanted = false;
    if (!this.on) return false;
    const { renderer: r, cars } = this.app;
    this.on = false;
    cars.visible = this.kept.visible; r.post.motionBlur = this.kept.blur;
    r.setRoom(null);
    return true;
  }

  // Stands a model on the floor in its works livery, at rest: wheels down, wings at full attack, the running lamps on.
  _place(index) {
    const { cars, carModels } = this.app, m = this.car = carModels[index], D = m.dims, rs = this.rs, team = TEAMS[0], y = this.y;
    this.model = index;
    cars.setModel(0, index);
    paintCar(cars, 0, m, { color: m.primary ?? team.primary, accent: m.accent ?? team.accent, pattern: m.pattern ?? 0, factory: true, number: team.numbers[0] },
      m.class === 'f1' ? tyreColor(0, true, '') : [0, 0, 0]);
    if (m.driverRig) cars.setCabin(0, 0, 0, 0);
    rs.pos.set([0, y, 0]); rs.quat.set([0, 0, 0, 1]);
    const rear = D.wheelRadiusR ?? D.wheelRadius, z = D.wheelbase / 2;
    [[-D.trackF, D.wheelRadius, -z], [D.trackF, D.wheelRadius, -z], [-D.trackR, rear, z], [D.trackR, rear, z]].forEach(([t, r, at], k) => {
      Object.assign(rs.wheels[k], { steer: 0, spin: 0, comp: 0 }); rs.wheels[k].pos.set([t / 2, y + r, at]);
    });
    cars.resetMotion(0);
    this.app.renderer.resetHistory = true;
  }

  // One frame. keys: the held keys (input.js), pad: the gamepad's menu state
  frame(dt, keys, pad, still) {
    const { renderer: r, cars, fx } = this.app, C = this.camera, held = (...codes) => (codes.some((c) => keys.has(c)) ? 1 : 0);
    C.steer(held('KeyD') - held('KeyA') + pad.turn, held('KeyW') - held('KeyS') - pad.tilt, held('ArrowDown', 'Minus', 'NumpadSubtract') - held('ArrowUp', 'Equal', 'NumpadAdd') + pad.zoom, dt);
    C.update(dt, this.car.dims, r.width / r.height, still);
    const world = this.world ||= new Float32Array(16);
    world.set(C.world); world[13] += this.y;
    cars.set(0, this.rs, 0, 0.35, NO_GLOW);
    fx?.update(0);
    r.fovY = C.fovY;
    r.render(world, dt);
  }
}

export { Studio };
