#!/usr/bin/env node
// How far behind, and how unsteadily, one driver sees another. A race server and two bot drivers in one process: the
// watcher compares where it draws the driver's car, every frame, with where that car really is at that moment (the
// driver's own simulation, recorded as it runs). Also an AI car against the server's own.
//
//   node tools/netlag.mjs [--seconds 20] [--latency 0] [--jitter 0]
//   lag: how far behind the drawn car is, in ms of its own speed (along its path)
//   stutter: the frame-to-frame change of that error, in cm (what the eye sees as judder)
import { pathToFileURL } from 'node:url';
import { startServer } from '../server/server.mjs';
import { startBot, autoHost } from './bots.mjs';
import { Race } from '../src/sim/race.js';

function parseArgs(argv) {
  const o = { seconds: 20, latency: 0, jitter: 0 };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i], v = () => { if (i + 1 >= argv.length) throw new Error(`missing value for ${a}`); return +argv[++i]; };
    if (a === '--seconds') o.seconds = v();
    else if (a === '--latency') o.latency = v();
    else if (a === '--jitter') o.jitter = v();
    else throw new Error('unknown option ' + a);
  }
  return o;
}

const until = async (what, ok, ms = 120000) => {
  const t0 = Date.now();
  while (!ok()) { if (Date.now() - t0 > ms) throw new Error('timed out waiting for ' + what); await new Promise((r) => setTimeout(r, 50)); }
};

// a car's true path: [ms, x, y, z] as its owner simulates it
const history = (get) => {
  const h = [];
  return {
    h,
    record(t) { const c = get(); if (c) h.push([t, c.pos[0], c.pos[1], c.pos[2]]); if (h.length > 4000) h.splice(0, 2000); },
    at(t) {
      for (let i = h.length - 1; i > 0; i--) {
        if (h[i - 1][0] <= t) {
          const a = h[i - 1], b = h[i], k = b[0] > a[0] ? Math.min(1, (t - a[0]) / (b[0] - a[0])) : 1;
          return [a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k, a[3] + (b[3] - a[3]) * k];
        }
      }
      return null;
    },
  };
};

async function main() {
  // every race says when it has stepped (the moment its state is for: now, less the step not yet taken)
  const step = Race.prototype.step;
  Race.prototype.step = function (dt, input) { step.call(this, dt, input); this.onStepped?.(performance.now() - this.acc * 1000); };

  const { seconds: SECONDS, latency: LAT, jitter: JIT } = parseArgs(process.argv.slice(2));
  const server = await startServer({ port: 0, bind: '127.0.0.1', quiet: true });
  const url = `ws://127.0.0.1:${server.port}/net`, host = autoHost(2, { circuit: 'arvenne', grid: 20 }, 3);
  const driver = startBot({ url, name: 'Driver', latency: LAT, jitter: JIT, host });
  const watcher = startBot({ url, name: 'Watcher', latency: LAT, jitter: JIT, host });

  try {
  await until('both drivers to get their cars', () => driver.handovers === 1 && watcher.handovers === 1);
  await new Promise((r) => setTimeout(r, 3000));                 // (off the line and up to speed)
  const human = history(() => driver.race?.player);
  const aiSlot = server.room.race.cars.findIndex((c) => !c.isPlayer);
  const ai = history(() => server.room.race.cars[aiSlot]);
  const humanSlot = driver.race.player.index;
  // what the watcher drew, and when for; compared with the truth at the end (when the owner has stepped past it)
  const drawn = { human: [], ai: [] };
  const sample = (key, slot, now) => {
    const car = watcher.race?.cars[slot];
    if (car && car.speed >= 10) drawn[key].push({ t: now, pos: [...car.pos], vel: [...car.vel] });
  };
  const compare = (list, hist) => list.flatMap(({ t, pos, vel }) => {
    const truth = hist.h.length && t < hist.h.at(-1)[0] ? hist.at(t) : null;
    if (!truth) return [];
    const e = [pos[0] - truth[0], pos[1] - truth[1], pos[2] - truth[2]], sp = Math.hypot(vel[0], vel[2]) || 1;
    const along = (e[0] * vel[0] + e[2] * vel[2]) / sp;            // + = drawn ahead of the truth
    return [{ lagMs: -along / sp * 1000, err: e }];
  });
  // the owners record their cars after every step; the watcher is sampled after each of its frames (its cars are
  // placed for the moment its frame began, just before the step)
  driver.race.onStepped = (t) => human.record(t);
  server.room.race.onStepped = (t) => ai.record(t);
  let frameAt = 0;
  const update = watcher.net.update.bind(watcher.net);
  watcher.net.update = (dt) => { frameAt = performance.now(); update(dt); };
  // the tower: does the watcher place every car where the host does?
  let agree = 0, looked = 0;
  const apart = [];
  watcher.race.onStepped = () => {
    sample('human', humanSlot, frameAt); sample('ai', aiSlot, frameAt);
    const mine = watcher.race.cars, host = server.room.race.cars;
    looked++;
    if (mine.every((c, i) => c.place === host[i].place)) { agree++; return; }
    // where they differ: how far apart on the road the cars the two disagree about are (side by side is a coin toss)
    for (let i = 0; i < mine.length; i++) if (mine[i].place !== host[i].place) {
      const j = mine.findIndex((c) => c.place === host[i].place);
      if (j >= 0) apart.push(Math.abs(host[i].raceDist - host[j].raceDist));
    }
  };
  await new Promise((r) => setTimeout(r, SECONDS * 1000));
  watcher.race.onStepped = driver.race.onStepped = server.room.race.onStepped = null;
  const rows = { human: compare(drawn.human, human), ai: compare(drawn.ai, ai) };
  const st = watcher.net.stats;
  console.log(`link: ${LAT} ms ± ${JIT} each way · watcher rtt ${st.rtt} ms, jitter ${st.jitter} ms, predicting ${Math.round(st.extrapolatedMs)} ms · ${st.inKBps} KB/s in, ${st.outKBps} out`);
  apart.sort((x, y) => x - y);
  const ap = (q) => (apart.length ? apart[Math.floor(q * (apart.length - 1))].toFixed(1) : '-');
  console.log(`tower: every place as the host has it in ${(agree / looked * 100).toFixed(1)}% of frames; where not, the cars are ${ap(0.5)} m apart (median), ${ap(0.95)} m (95%)`);
  for (const [key, r] of Object.entries(rows)) {
    if (r.length < 10) { console.log(`${key}: too few samples`); continue; }
    const lags = r.map((x) => x.lagMs).sort((a, b) => a - b), q = (p) => lags[Math.floor(p * (lags.length - 1))];
    const steps = [];
    for (let i = 1; i < r.length; i++) steps.push(Math.hypot(...r[i].err.map((v, k) => v - r[i - 1].err[k])) * 100);
    steps.sort((a, b) => a - b);
    const sq = (p) => steps[Math.floor(p * (steps.length - 1))];
    console.log(`${key.padEnd(5)} lag ms: median ${q(0.5).toFixed(0)}, 10-90% ${q(0.1).toFixed(0)}..${q(0.9).toFixed(0)} · stutter cm/frame: median ${sq(0.5).toFixed(1)}, 90% ${sq(0.9).toFixed(1)}, 99% ${sq(0.99).toFixed(1)} (${r.length} frames)`);
  }
  } finally {
    driver.stop(); watcher.stop();
    await server.close();
    Race.prototype.step = step;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
