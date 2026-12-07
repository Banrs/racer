// Network messages between the race server and the browsers. Every WebSocket message is binary; its first byte
// is the kind.
//   JSON      control: lobby, race setup, events, timing (rare or small)       { type, ... }
//   CAR       browser -> server, once per frame up to 120 Hz: the state of the car it drives       { t (race time), rec }
//   SNAPSHOT  server -> browsers, 60 Hz (10 Hz for cars over 500 m away): every car the receiver does not drive, and
//             the race clock; plus each human car's state relayed on arrival (relay: a one-car snapshot)
//             { clock (server ms), time (race s), phase, relay, startLights, timeToGreen, cars: [{ slot, age, rec }] }
//             clock is the moment the race state is for; each car's own state is age ms older than that (a human
//             car's state is its driver's, as stamped on their machine, so it is as old as it took to arrive)
// Timing (laps, sectors, gaps, order) changes slowly and goes as JSON (timingOf / applyTiming).
import { makeRecord, encodeCar, decodeCar } from './carstate.js';

const PROTOCOL = 5;
const KIND = { JSON: 0, CAR: 1, SNAPSHOT: 2 };
const PHASES = ['formation', 'grid', 'racing', 'finished'];

class Writer {
  constructor(size = 4096) { this.buf = new ArrayBuffer(size); this.dv = new DataView(this.buf); this.n = 0; }
  _room(k) {
    if (this.n + k <= this.buf.byteLength) return;
    const next = new ArrayBuffer(Math.max(this.buf.byteLength * 2, this.n + k));
    new Uint8Array(next).set(new Uint8Array(this.buf, 0, this.n));
    this.buf = next; this.dv = new DataView(next);
  }
  u8(v) { this._room(1); this.dv.setUint8(this.n, v); this.n += 1; }
  i8(v) { this._room(1); this.dv.setInt8(this.n, v); this.n += 1; }
  u16(v) { this._room(2); this.dv.setUint16(this.n, v, true); this.n += 2; }
  i16(v) { this._room(2); this.dv.setInt16(this.n, v, true); this.n += 2; }
  f32(v) { this._room(4); this.dv.setFloat32(this.n, v, true); this.n += 4; }
  f64(v) { this._room(8); this.dv.setFloat64(this.n, v, true); this.n += 8; }
  bytes() { return new Uint8Array(this.buf, 0, this.n).slice(); }
}

class Reader {
  constructor(bytes) { this.dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength); this.n = 0; }
  u8() { return this.dv.getUint8(this.n++); }
  i8() { return this.dv.getInt8(this.n++); }
  u16() { const v = this.dv.getUint16(this.n, true); this.n += 2; return v; }
  i16() { const v = this.dv.getInt16(this.n, true); this.n += 2; return v; }
  f32() { const v = this.dv.getFloat32(this.n, true); this.n += 4; return v; }
  f64() { const v = this.dv.getFloat64(this.n, true); this.n += 8; return v; }
}

const text = new TextEncoder(), untext = new TextDecoder();
const scratchWriter = new Writer(4096);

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

// cars: [{ slot, age (ms), rec }] · relay: one human car's state passed on as it arrives (not a regular snapshot)
function encodeSnapshot(clock, race, cars, relay = false) {
  const w = scratchWriter;
  w.n = 0; w.u8(KIND.SNAPSHOT); w.f64(clock); w.f64(race.time);
  w.u8(PHASES.indexOf(race.phase) | (relay ? 0x80 : 0)); w.u8(race.startLights); w.f32(race.timeToGreen); w.u8(cars.length);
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
    const clock = r.f64(), time = r.f64(), b = r.u8(), phase = PHASES[b & 0x7f], relay = !!(b & 0x80), startLights = r.u8(), timeToGreen = r.f32(), n = r.u8();
    const cars = [];
    for (let i = 0; i < n; i++) cars.push({ slot: r.u8(), age: r.f32(), rec: decodeCar(r, makeRecord()) });
    return { kind, clock, time, phase, relay, startLights, timeToGreen, cars };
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
