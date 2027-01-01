// Binary WebSockets use a leading kind byte. JSON carries controls and timing.
// CAR sends the driver's record at up to 120 Hz. SNAPSHOT carries server cars
// at 60 Hz (10 Hz beyond 500 m) or a single relayed driver on arrival.
// Snapshot time is in race seconds. Subtract each car's age from the server
// clock in milliseconds to recover the timestamp of that car's pose.
import { makeRecord, encodeCar, decodeCar } from './carstate.js';

const PROTOCOL = 6;
const KIND = { JSON: 0, CAR: 1, SNAPSHOT: 2 };
const PHASES = ['formation', 'grid', 'racing', 'finished'];

// The wire's types, little-endian: Writer.u8(v) and so on write one, Reader.u8() reads one.
const TYPES = { u8: ['Uint8', 1], i8: ['Int8', 1], u16: ['Uint16', 2], i16: ['Int16', 2], f32: ['Float32', 4], f64: ['Float64', 8] };
class Writer {
  constructor(size) { this.dv = new DataView(new ArrayBuffer(size)); this.n = 0; }
  bytes() { return new Uint8Array(this.dv.buffer, 0, this.n).slice(); }
}
class Reader {
  constructor(bytes) { this.dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength); this.n = 0; }
}
for (const [name, [type, size]] of Object.entries(TYPES)) {
  Writer.prototype[name] = function (v) { this.dv['set' + type](this.n, v, true); this.n += size; };
  Reader.prototype[name] = function () { const v = this.dv['get' + type](this.n, true); this.n += size; return v; };
}

const text = new TextEncoder(), untext = new TextDecoder();
const scratchWriter = new Writer(1 << 14);      // (a snapshot of 20 cars takes some 4 KB)

function encodeJSON(msg) {
  const body = text.encode(JSON.stringify(msg)), out = new Uint8Array(body.length + 1);
  out[0] = KIND.JSON; out.set(body, 1);
  return out;
}

function encodeCarMsg(t, rec) {
  const w = scratchWriter;
  w.n = 0; w.u8(KIND.CAR); w.f64(t); encodeCar(w, rec);
  return w.bytes();
}

// cars: [{ slot, age (ms), rec }]
function encodeSnapshot(clock, race, cars) {
  const w = scratchWriter;
  w.n = 0; w.u8(KIND.SNAPSHOT); w.f64(clock); w.f64(race.time);
  w.u8(PHASES.indexOf(race.phase)); w.u8(race.startLights); w.f32(race.timeToGreen); w.u8(cars.length);
  for (const c of cars) { w.u8(c.slot); w.f32(c.age || 0); encodeCar(w, c.rec); }
  return w.bytes();
}

// bytes: a Uint8Array (or ArrayBuffer). Returns { kind, ... }, or null for a message this version cannot read.
function decode(bytes) {
  if (!(bytes instanceof Uint8Array)) bytes = new Uint8Array(bytes);
  try { return decodeKind(bytes); } catch { return null; }       // (truncated or malformed)
}

function decodeKind(bytes) {
  const r = new Reader(bytes), kind = r.u8();
  if (kind === KIND.JSON) return { kind, msg: JSON.parse(untext.decode(bytes.subarray(1))) };
  if (kind === KIND.CAR) return { kind, t: r.f64(), rec: decodeCar(r, makeRecord()) };
  if (kind === KIND.SNAPSHOT) {
    const clock = r.f64(), time = r.f64(), phase = PHASES[r.u8()], startLights = r.u8(), timeToGreen = r.f32(), n = r.u8();
    const cars = [];
    for (let i = 0; i < n; i++) cars.push({ slot: r.u8(), age: r.f32(), rec: decodeCar(r, makeRecord()) });
    return { kind, clock, time, phase, startLights, timeToGreen, cars };
  }
  return null;
}

// ---- timing: what the HUD, the tower and the results read from each car, plus the race's records
const CAR_TIMING = ['lap', 'lapsDone', 'place', 'raceDist', 'crossings', 'lastLap', 'bestLap', 'lapStart', 'sector', 'gapAhead', 'gapLeader',
  'finished', 'finishTime', 'finishPlace', 'penalty', 'sectorTimes', 'lastSectors', 'bestSectors'];
const RACE_TIMING = ['order', 'bestLap', 'bestLapCar', 'bestSectors', 'complete', 'finishCount', 'leaderFinishTime'];

function timingOf(race) {
  const pick = (o, keys) => Object.fromEntries(keys.map((k) => [k, ArrayBuffer.isView(o[k]) ? [...o[k]] : o[k]]));
  return { type: 'timing', race: pick(race, RACE_TIMING), cars: race.cars.map((c) => pick(c, CAR_TIMING)) };
}

function applyTiming(race, msg) {
  Object.assign(race, msg.race);
  msg.cars.forEach((t, i) => { if (race.cars[i]) Object.assign(race.cars[i], t); });
}

export { PROTOCOL, KIND, encodeJSON, encodeCarMsg, encodeSnapshot, decode, timingOf, applyTiming };
