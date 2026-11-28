#!/usr/bin/env node
// Bot drivers for the race server: each is a full network client (src/net/client.js) whose car is driven by the
// game's own AI, so a race can be run and watched without people. Latency and jitter are added per bot, in both
// directions, keeping the order of messages as TCP does.
//
//   node tools/bots.mjs [--url ws://localhost:8642/net] [--bots 3] [--latency 0,30,80] [--jitter 5]
//                       [--host] [--circuit arvenne] [--laps 1]
//
// --host: whichever bot is the room's host starts a race once every bot is in (otherwise a person hosts).
import { pathToFileURL } from 'node:url';
import { NetClient } from '../src/net/client.js';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/surveyedroad.js';
import { getTrack } from '../src/world/track.js';
import { Race } from '../src/sim/race.js';
import { WEATHER_GRIP } from '../src/sim/params.js';

// A WebSocket whose traffic each way is held back by latency ± jitter ms (never reordered).
function laggy(latency, jitter) {
  return (url) => {
    const ws = new WebSocket(url), lag = () => latency + (Math.random() * 2 - 1) * jitter;
    let outAt = 0, inAt = 0;
    const later = (at, now, fn) => { const t = Math.max(at, now + lag()); setTimeout(fn, Math.max(0, t - now)); return t; };
    const proxy = {
      binaryType: 'arraybuffer', onopen: null, onmessage: null, onclose: null,
      get readyState() { return ws.readyState; },
      send(b) { if (!latency && !jitter) ws.send(b); else outAt = later(outAt, performance.now(), () => ws.readyState === 1 && ws.send(b)); },
      close() { ws.close(); },
    };
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => proxy.onopen?.();
    ws.onclose = () => proxy.onclose?.();
    ws.onmessage = (e) => { if (!latency && !jitter) proxy.onmessage?.(e); else inAt = later(inAt, performance.now(), () => proxy.onmessage?.(e)); };
    return proxy;
  };
}

// One bot. Resolves its NetClient; bot.race is the client race while one runs.
function startBot({ url, name, latency = 0, jitter = 0, host = null, log = () => {} }) {
  const bot = { name, race: null, handovers: 0, finished: false };
  let timer = null;
  const stop = () => { clearInterval(timer); timer = null; bot.race = null; };
  const net = bot.net = new NetClient(url, { name, car: null, bot: true }, {
    lobby: (l) => host?.onLobby?.(net, l),
    race: async (config) => {
      stop();
      const def = circuitById(config.settings.circuit);
      await prepareCircuit(def);
      const s = config.settings, slot = config.humans.find((h) => h.id === net.id)?.slot ?? -1;
      const n = config.cars ?? 20;
      const opts = { laps: host?.laps ?? def.laps, models: Array(n).fill({ class: 'f1' }), setup: s.setup, skipFormationLap: s.skipFormationLap,
        difficulty: s.difficulty, grip: WEATHER_GRIP[s.weather] ?? 1 };
      bot.race = new Race({ ...opts, track: getTrack(def.id), carCount: n, seed: config.seed, role: 'client', playerSlot: slot,
        humanSlots: config.humans.map((h) => h.slot), ghostHumans: s.contact !== 'full' });
      net.follow(bot.race);
      net.loaded(opts);
    },
    go: () => {
      let last = performance.now();
      timer = setInterval(() => {
        const now = performance.now(), dt = Math.min((now - last) / 1000, 0.1);
        last = now;
        net.update(dt);
        bot.race?.step(dt, null);
        net.afterStep();
        bot.race?.clearEvents();
      }, 1000 / 60);
    },
    handover: (to) => {
      if (to !== 'you') { bot.finished = !!bot.race?.player?.finished; return; }
      bot.handovers++;
      bot.race.takeOver(bot.race.player);       // the bot's own AI drives it
    },
    end: () => { stop(); log(`${name}: race over`); },
    error: (text) => log(`${name}: ${text}`),
  }, laggy(latency, jitter));
  bot.stop = () => { stop(); net.close(); };
  return bot;
}

function parse(argv) {
  const o = { url: 'ws://localhost:8642/net', bots: 3, latency: [0, 30, 80], jitter: 5, host: false, circuit: 'arvenne', laps: 1 };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i], v = () => argv[++i];
    if (a === '--url') o.url = v();
    else if (a === '--bots') o.bots = +v();
    else if (a === '--latency') o.latency = v().split(',').map(Number);
    else if (a === '--jitter') o.jitter = +v();
    else if (a === '--host') o.host = true;
    else if (a === '--circuit') o.circuit = v();
    else if (a === '--laps') o.laps = +v();
    else throw new Error('unknown option ' + a);
  }
  return o;
}

// A host that starts once `count` players are in the lobby.
function autoHost(count, settings, laps) {
  let started = false;
  return {
    laps,
    onLobby(net, l) {
      if (started || !net.isHost || l.state !== 'lobby') return;
      if (Object.entries(settings).some(([k, v]) => l.settings[k] !== v)) { net.settings(settings); return; }
      if (l.players.length >= count) { started = true; net.start(); }
    },
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const o = parse(process.argv.slice(2));
  const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
  const host = o.host ? autoHost(o.bots, { circuit: o.circuit, grid: 20 }, o.laps) : null;
  const bots = Array.from({ length: o.bots }, (_, i) => startBot({
    url: o.url, name: `Bot ${i + 1}`, latency: o.latency[i % o.latency.length], jitter: o.jitter, host, log,
  }));
  setInterval(() => {
    for (const b of bots) {
      const r = b.race, c = r?.player, st = b.net.stats;
      if (c) log(`${b.name.padEnd(6)} ${r.phase.padEnd(9)} P${c.place} lap ${c.lap} ${(c.speed * 3.6).toFixed(0).padStart(3)} km/h · rtt ${st.rtt} ms, delay ${st.delay} ms, ${st.inKBps} KB/s in, ${st.outKBps} out`);
    }
  }, 5000);
}

export { startBot, autoHost };
