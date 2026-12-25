// The Le Mans start: the cars stand in echelon along the pit side, their drivers across the road. At the green a driver
// (car.runner, on foot) runs to the door, climbs in ('enter') and fires the engine ('fire'), and the car may go
// ('away'). The person at this machine runs with the driving controls and opens the door with E; everyone else keeps
// to a timetable drawn up beforehand (car.board: react, run, enter, fire and end, in seconds from the green).
import { clamp, lerp, smoothstep, wrapAngle } from '../core/math.js';
import { ARRIVAL, doorOpenAt, strideLength, paceOf } from '../world/people/rigmath.js';

// Echelon angle (rad, nose toward the road), metres between cars along the wall, clearance of the tail from the wall,
// how far inside the far edge the drivers stand, and the lane (m left of a parked car's centre) that clears the noses
// of the cars still standing.
const LEMANS = { angle: 0.61, gap: 7.4, wallClear: 0.45, mark: 0.9, lane: 4.1 };
// A parked car's footprint for the runners (m, car frame): its half width plus a body's clearance, and half length.
const HULL = { x: 1.20, z: 2.74 };
// A driver's sprint over `dist` metres to the door: off the mark at OFF (m/s^2), the push fading toward the top speed vMax,
// then braking at HALT into the last step, still moving at ARRIVE (m/s) when the hand takes the car.
const SPRINT = { off: 7.6, halt: 6.8, arrive: 1.1 };
function sprintPlan(dist, vMax) {
  const { off, halt, arrive } = SPRINT, tau = vMax / off;
  const speed = (t) => vMax * (1 - Math.exp(-t / tau)), far = (t) => vMax * t - tau * speed(t);
  let lo = 0, hi = 20;
  for (let i = 0; i < 40; i++) {
    const t = (lo + hi) / 2, v = speed(t);
    if (far(t) + Math.max(0, v * v - arrive * arrive) / (2 * halt) < dist) lo = t; else hi = t;
  }
  return { dist, vMax, tau, peak: lo, time: lo + Math.max(0, speed(lo) - arrive) / halt };
}
// How far along it is at t (0..1).
function sprintAt(plan, t) {
  const { vMax, tau, peak, dist } = plan, on = Math.min(t, peak), v = vMax * (1 - Math.exp(-on / tau)), left = Math.min(t, plan.time) - on;
  return t >= plan.time ? 1 : clamp((vMax * on - tau * v + v * left - 0.5 * SPRINT.halt * left * left) / dist, 0, 1);
}

// Every car's place in the echelon (as a grid slot: { s, d, yaw }) and its driver's timetable.
function echelon({ track, cars }, rnd) {
  const { poleBar = -10.3 } = track.def?.startGrid || {}, sin = Math.sin(LEMANS.angle), cos = Math.cos(LEMANS.angle);
  return cars.map((c, k) => {
    const s = poleBar - 3 - k * LEMANS.gap, f = track.frame(s), i = f.i, edgeR = f.hw - f.edgeShift;
    // Surveyed bays stay inside the painted edge. A service road or an open pit merge can put the next wall tens of
    // metres farther away than the parked cars either side.
    const apron = !track.surveyRoad && track.runType[1][i] === 4 && track.wall[1][i] - edgeR > 1.2;
    const reach = c.p.halfExtents[2] * sin + c.p.halfExtents[0] * cos;
    const d = -((apron ? track.wall[1][i] - LEMANS.wallClear : edgeR - 0.3) - reach);
    // the driver's mark: across the road from the left door (about 1.3 m out from the car's centreline)
    const mark = { s: s - 1.3 * sin, d: f.hw + f.edgeShift - LEMANS.mark };
    // Quicker drivers react, sprint and strap in a little sooner; the human's driver is one of the good ones, every
    // time (nothing to practise here yet)
    const skill = c.isPlayer ? 0.85 : c.ai.skill, luck = c.isPlayer ? 0.5 : rnd();
    const sprint = sprintPlan(Math.max(3, mark.d - d - 1.3 * cos), 6.0 + 1.0 * skill + 0.4 * (luck - 0.5));
    const board = c.board = { ...mark, react: 0.42 - 0.2 * skill + 0.1 * luck, sprint, run: sprint.time, enter: 3.55 - 0.7 * skill + 0.5 * luck, fire: 1.3 - 0.2 * skill, end: 0 };
    board.end = board.react + board.run + board.enter + board.fire;
    return { s, d, yaw: LEMANS.angle, bar: s };
  });
}

// A spot given in the car's MODEL frame (x right, y up, -z forward) in world x, z. The body's position is its CG, not
// the model origin the car and its driver are drawn from (vehicle.js sampleRender), so the CG offset comes off first.
const XZ = [0, 0];
function modelXZ(c, mx, mz) {
  const g = c.p.cgLocal, ax = mx - g[0], ay = -g[1], az = mz - g[2];
  XZ[0] = c.pos[0] + c.right[0] * ax + c.up[0] * ay - c.fwd[0] * az;
  XZ[1] = c.pos[2] + c.right[2] * ax + c.up[2] * ay - c.fwd[2] * az;
  return XZ;
}
// Where the driver pulls up at the left door (world x, z), and the heading that faces the car.
function findDoor(c, r) {
  const q = modelXZ(c, ARRIVAL.x, ARRIVAL.z);
  r.doorX = q[0]; r.doorZ = q[1]; r.doorFaceYaw = Math.atan2(-c.right[0], -c.right[2]);
}
const toDoor = (r) => (r.dDoor = Math.hypot(r.doorX - r.x, r.doorZ - r.z));

// Every driver onto their mark, facing their own door.
function placeRunners(race) {
  for (const c of race.cars) {
    const mark = race.track.toWorld(c.board.s, c.board.d);
    const r = c.runner = {
      state: 'wait', x: mark[0], z: mark[2], yaw: 0, startX: mark[0], startZ: mark[2], runYaw: 0, doorX: 0, doorZ: 0, doorFaceYaw: 0,
      vx: 0, vz: 0, speed: 0, accel: 0, turnRate: 0, phase: 0, totalDist: 1, dDoor: 1,
      enterT: 0, fireT: 0, ready: 0, doorReach: 0, nearDoor: false, auto: false, autoBrake: 6, autoCruise: 2.4, dsq: false, dsqClock: 0,
    };
    findDoor(c, r);
    r.totalDist = toDoor(r) || 1;
    r.yaw = r.runYaw = Math.atan2(r.x - r.doorX, r.z - r.doorZ);
  }
}

// On the grid: the drivers crouch into the start, each in their own time, as the lights come on. The player running off
// the mark before the green is disqualified, and the start procedure stops there (the session goes from the grid to
// finished with no green). Returns false once it has.
function waitForGreen(race, h) {
  const pl = race.player, r = pl?.runner;
  if (r && race.control) {
    if (!r.dsq && race._input && (+race._input.throttle || 0) > 0.08) {
      r.dsq = true; r.state = 'dsq';
      r.x -= Math.sin(r.yaw) * 0.35; r.z -= Math.cos(r.yaw) * 0.35;
      pl.disqualified = true; pl.penalty = 9999;
      race._updateOrder();
      race.events.push({ type: 'jumpStart', car: pl.index, dsq: true, penalty: 0 });
    }
    if (r.dsq) {
      r.dsqClock += h; r.speed = Math.max(0, r.speed - 10 * h); r.ready = 0;
      if (!pl.finished && r.dsqClock > 2.8) {
        pl.finished = true; pl.finishTime = Infinity; pl.finishPlace = Infinity;
        race._updateOrder();
        race.startLights = 0; race._setPhase('finished');
      }
      return false;
    }
  }
  for (const { runner, index } of race.cars) runner.ready = clamp(runner.ready + (race.startLights > (index * 7 % 5) * 0.6 ? 2.2 : -2.2) * h, 0, 1);
  return true;
}

// One step of every driver not yet away.
function stepRunners(race, h) {
  for (const c of race.cars) {
    const r = c.runner, b = c.board;
    if (r.state === 'away') continue;
    if (c.remote && (c.speed > 0.5 || Math.hypot(c.pos[0] - c._gridX, c.pos[2] - c._gridZ) > 0.6)) { r.state = 'away'; r.speed = r.accel = r.turnRate = 0; continue; }
    if (r.state === 'enter') {
      r.enterT = Math.min(1, r.enterT + h / Math.max(0.5, b.enter));
      if (r.enterT >= 1) r.state = 'fire';
      continue;
    }
    if (r.state === 'fire') {
      r.fireT = Math.min(1, r.fireT + h / Math.max(0.3, b.fire));
      if (r.fireT >= 1) { r.state = 'away'; if (c.aiActive) c.ai.reaction = 0; }      // (an AI's launch clock: go now)
      continue;
    }
    const before = r.speed;
    findDoor(c, r); toDoor(r);      // (each step, in case the car was nudged)
    if (!c.isPlayer || c.aiActive || c.remote || race._input === null) { if (race.time >= b.react) keepTime(r, b, race.time - b.react, h); }
    else if (r.auto) walkIn(race, r, h);
    else sprint(race, c, r, h);
    if (r.state === 'enter') continue;
    r.accel += ((r.speed - before) / h - r.accel) * Math.min(1, h * 12);
    r.phase += paceOf(r) * h / strideLength(paceOf(r));
    r.doorReach = smoothstep(1.15, 0.12, toDoor(r));
  }
}

// On the timetable: off the mark, pulling up at the door and squaring up to the car over the last few strides.
function keepTime(r, b, t, h) {
  r.state = 'run';
  const u = clamp(t / b.run, 0, 1), far = sprintAt(b.sprint, t), x = r.startX + (r.doorX - r.startX) * far, z = r.startZ + (r.doorZ - r.startZ) * far;
  r.vx = (x - r.x) / h; r.vz = (z - r.z) / h; r.speed = Math.hypot(r.vx, r.vz);
  r.x = x; r.z = z;
  const yaw = r.runYaw + wrapAngle(r.doorFaceYaw - r.runYaw) * smoothstep(0.66, 1.0, u);
  r.turnRate = wrapAngle(yaw - r.yaw) / h; r.yaw = yaw;
  if (u >= 1) climbIn(r);
}

// The person at this machine: the driving controls run and turn the driver; E near the door opens it (walkIn).
function sprint(race, c, r, h) {
  const src = race._input, go = clamp(+src.throttle || 0, 0, 1), stop = clamp(+src.brake || 0, 0, 1), steer = clamp(+src.steer || 0, -1, 1), vMax = 7;
  if (r.state === 'wait' && (go > 0.05 || Math.abs(steer) > 0.15)) r.state = 'run';
  if (r.state !== 'run') return;
  r.turnRate = -steer * 2.7; r.yaw += r.turnRate * h;
  const need = (go * vMax - r.speed) / Math.max(0.05, h);
  const a = stop > 0.05 ? -9.5 * stop : need > 0 ? Math.min(SPRINT.off * (1 - 0.92 * r.speed / vMax), need) : Math.max(-6.2, need);
  r.speed = clamp(r.speed + a * h, 0, vMax);
  r.vx = -Math.sin(r.yaw) * r.speed; r.vz = -Math.cos(r.yaw) * r.speed;
  r.x += r.vx * h; r.z += r.vz * h;
  pushOutOfCars(race, r);
  const near = toDoor(r) < 2.5 && (r.x - c.pos[0]) * c.right[0] + (r.z - c.pos[2]) * c.right[2] < -1.05;
  if (near && !r.nearDoor) race.events.push({ type: 'doorPrompt', car: c.index });
  r.nearDoor = near;
  if (near && race._interactHit) {
    race._interactHit = false;
    r.auto = true; r.nearDoor = false;
    // the even braking that stops the runner at the door (a jog's at least, a hard sprint stop at most), and the pace
    // walked up to it from a standstill
    r.autoBrake = clamp(r.speed * r.speed / (2 * Math.max(0.1, r.dDoor - 0.02)), 3.5, 10);
    r.autoCruise = Math.max(2.4, r.speed);
  }
}

// E pressed near the door: brake into the last steps, squaring up to the car, and come to rest at the door. The
// velocity is turned toward the door at a runner's grip (past it, the driver plants and comes back), never swung round
// at once, and never a dead stop.
function walkIn(race, r, h) {
  const d = r.dDoor, ux = d > 1e-6 ? (r.doorX - r.x) / d : 0, uz = d > 1e-6 ? (r.doorZ - r.z) / d : 0;
  const want = Math.min(r.autoCruise, Math.sqrt(2 * r.autoBrake * d)), ex = ux * want - r.vx, ez = uz * want - r.vz;
  const share = Math.min(1, clamp(1.2 * r.autoBrake, 8, 12) * h / Math.max(1e-9, Math.hypot(ex, ez)));      // (a hard stop on foot: ~1.2 g)
  r.vx += ex * share; r.vz += ez * share;
  r.speed = Math.hypot(r.vx, r.vz);
  // the last slow step lands on the spot (E pressed too late to stop in time: past it, and back)
  if (r.speed < 1.2 && (r.vx * ux + r.vz * uz) * h >= d) { r.x = r.doorX; r.z = r.doorZ; }
  else { r.x += r.vx * h; r.z += r.vz * h; pushOutOfCars(race, r); }
  const course = r.speed > 0.4 ? Math.atan2(-r.vx, -r.vz) : d > 0.05 ? Math.atan2(-ux, -uz) : r.doorFaceYaw;
  const turn = clamp(wrapAngle(course + wrapAngle(r.doorFaceYaw - course) * smoothstep(1.1, 0.1, d) - r.yaw), -5 * h, 5 * h);
  r.turnRate = turn / h; r.yaw += turn;
  toDoor(r);
  if (r.dDoor < 0.01 && r.speed < 1.2 && Math.abs(wrapAngle(r.doorFaceYaw - r.yaw)) < 0.03) climbIn(r);
}

// At the door, square to the car, the left hand on it: the climb-in starts.
function climbIn(r) {
  r.state = 'enter'; r.x = r.doorX; r.z = r.doorZ; r.yaw = r.doorFaceYaw; r.doorReach = 1;
  r.speed = r.accel = r.turnRate = r.vx = r.vz = 0;
}

// Keep a runner out of every parked car's footprint (pushed out across the nearest side).
function pushOutOfCars(race, r) {
  for (const c of race.cars) {
    const o = modelXZ(c, 0, 0), rx = r.x - o[0], rz = r.z - o[1];          // (the hull is centred on the model origin)
    const x = rx * c.right[0] + rz * c.right[2], z = -(rx * c.fwd[0] + rz * c.fwd[2]), inX = HULL.x - Math.abs(x), inZ = HULL.z - Math.abs(z);
    if (inX <= 0 || inZ <= 0) continue;
    const side = inX < inZ, p = side ? Math.sign(x || -1) * inX : -Math.sign(z || 1) * inZ, to = side ? c.right : c.fwd;
    r.x += to[0] * p; r.z += to[2] * p;
  }
}

// Where a car's driver is: the stage, and how far through it (0..1).
function boardStage({ runner: r }) {
  const stage = r ? r.state : 'away';
  return { stage, t: stage === 'away' ? 1 : stage === 'enter' ? r.enterT : stage === 'fire' ? r.fireT : stage === 'run' ? clamp(1 - r.dDoor / Math.max(1, r.totalDist), 0, 1) : 0 };
}
// How far the driver's door stands open: shut until the driver at the door pulls it up (early in 'enter'), open while
// climbing in, pulled shut from inside before the engine fires.
const doorOpen = ({ runner: r }) => (r ? doorOpenAt(r.state, r.state === 'enter' ? r.enterT : r.fireT) : 0);

// A rival's way out of the echelon: straight off to the lane beside it, once no car already rolling comes past there,
// then over to the racing line.
function leaveEchelon(race, car) {
  const ai = car.ai, slot = race.grid[car.index], out = slot.d + LEMANS.lane, past = car.raceDist - race.grid[0].s;
  if (past > 110) { car._away = true; ai.lane = Infinity; ai.limit = Infinity; ai.syncToCar(); return; }
  ai.lane = lerp(out, car.line.offsetAt(car.s), smoothstep(15, 110, past));
  ai.limit = car.raceDist - slot.s < 1.5 && race.cars.some((o) => {
    const ds = race.track.deltaS(car.s, o.s);
    return o !== car && o.forwardSpeed > 2 && ds < 6 && ds > -(12 + 1.4 * o.forwardSpeed) && o.d > slot.d + 1.2 && o.d < out + 3.2;
  }) ? 0 : Infinity;
}

export { LEMANS, echelon, placeRunners, waitForGreen, stepRunners, boardStage, doorOpen, leaveEchelon };
