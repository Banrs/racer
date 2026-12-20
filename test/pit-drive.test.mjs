import { test } from 'node:test';
import assert from 'node:assert/strict';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { circuitById } from '../src/world/circuits/index.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

// Follow the through lane with steering and pedals. No position, timing
// or suspension overrides after the initial placement.
function drive(track, name) {
  const routes = track.surveyRoad.routes;
  const { leg, tangent } = routes.get(name), n = leg.length / 5;
  const q = track.locate(leg[0], leg[1], -1, {}), f = track.frame(q.s);
  const race = new Race({ track, carCount: 1, playerSlot: 0, models: [{class: 'lmh'}], laps: 8,
    start: 'rolling', assists: {steerHelp: 0, sc: 1, abs: 2, tc: 2, autoGears: true} });
  race.skipFormation();
  const car = race.player;
  car.reset(q.s, q.d, 10, Math.atan2(tangent[0]*f.lx+tangent[1]*f.lz, tangent[0]*f.tx+tangent[1]*f.tz));
  car._sPrev = car.s;
  let changes = 0, s = car.s;
  const check = {};
  function through({leg: v, tangent: t}, start) {
    const end = v.length/5 - 1;
    let i = start;
    for (let tick = 0; tick < 12*end; tick++) {
      const x = car.pos[0], z = car.pos[2];
      const d2 = j => (x-v[5*j])**2 + (z-v[5*j+1])**2;
      while (i < end && d2(i+1) < d2(i)) i++;
      if (i >= end-1) return;
      const side = (x-v[5*i])*t[2*i+1] - (z-v[5*i+1])*t[2*i];
      if (Math.abs(side) > .55) assert.fail(name+' drifted at '+i+' by '+side);
      // Pure pursuit from the rear axle, target 11 m/s.
      const j = 5*Math.min(end,i+5);
      const dx = v[j]-x+car.fwd[0]*1.5, dz = v[j+1]-z+car.fwd[2]*1.5;
      const right = dx*car.right[0] + dz*car.right[2], error = 11-car.speed;
      const steer = Math.atan(2*right*car.p.wheelbase/(dx*dx+dz*dz))/car.p.steerLock;
      race.step(1/60, {steer, throttle: Math.max(0,.065+error*.28), brake: Math.max(0,-error*.14)});
      for (const e of race.events) {
        if (['wallHit','wallScrape','respawn'].includes(e.type)) assert.fail(e.type+' at '+i);
      }
      race.clearEvents();
      if (car.wrongWay || car.outside || car.airborne) assert.fail('unexpected flag at '+i);
      if (car.wheels.some(w => w.surface === 2 || w.surface === 3)) assert.fail('wheel off pavement at '+i);
      // Same world coordinates received by the host, starting without
      // any local hints. In particular, do not stay on La Source entry.
      if (tick%6 === 0) {
        track.vehiclePosition(car.pos[0],car.pos[2],-1,check);
        assert.ok(Math.abs(track.deltaS(check.s,car.s)) < .02, 'host projection at '+i);
      }
      const delta = track.deltaS(s,car.s);
      if (name === 'fromGP' && delta < -4000) changes++;
      else if (!(delta >= 0 && delta < .7)) assert.fail(name+' distance jump at '+i+' by '+delta);
      s = car.s;
    }
    assert.fail('failed to reach exit at '+i+' of '+end);
  }
  through(routes.get(name),0);
  if (name === 'fromGP') {
    // This route rejoins the long entrance. Continue across the stripe.
    const long = routes.get('fromNord'), v = long.leg;
    let a = 0, best = Infinity;
    for (let i=0; i<v.length/5; i++) {
      const d = Math.hypot(v[5*i]-leg[5*(n-1)], v[5*i+1]-leg[5*(n-1)+1]);
      if (d<best) { a=i; best=d; }
    }
    assert.ok(best<1 && a>0);
    through(long,a-1);
    assert.equal(changes,1);
  }
  assert.equal(car.lapsDone, name==='fromGP' || name==='endurance' ? 0 : 1);
}

for (const [id, names] of Object.entries({
  spa:['grandPrix','endurance'], sarthe:['ford'], nordschleife:['t13'], nurburgring24h:['fromGP','fromNord'],
})) {
  for (const name of names) test(id+' drives the '+name+' pit route without contact or false lap credit', async () => {
    await prepareCircuit(circuitById(id));
    drive(getTrack(id),name);
  });
}
