// AudioWorklet embeds paramLayout, defaultParams and createKernel by source.
// Keep their dependencies inside those functions. Each cylinder excites its
// bank's travelling-wave exhaust at its firing phase. Cycle variation, outlet
// jet noise, intake flow and torque-dependent gear whine share that clock.
// Roadside returns have independent delays, losses and filters. The cabin adds
// its own decay. The listener pose determines the mix of local and rival cars.
// Layout of the parameter vector the game posts once per frame, plus one-shot event codes.
function paramLayout() {
  return {
    RPM: 0, THROTTLE: 1, BRAKE: 2, GEAR: 3, SHIFTING: 4, TC: 5, LIMITER: 6, SPEED: 7, BOOST: 8, REGEN: 9,
    INTERIOR: 10, KERB: 11, DRAFT: 12, RUN: 13,
    ROLL: 14,                     // 5 values: grounded load share on asphalt, kerb, grass, gravel, painted run-off
    SCRUB_F: 19, SCRUB_R: 20, SQUEAL_F: 21, SQUEAL_R: 22, SQPITCH_F: 23, SQPITCH_R: 24, SKID: 25, PAN_F: 26, PAN_R: 27,
    EVENING: 28, CROWD: 29, FOREST: 30, WIND: 32,
    RATIO: 31,                    // the engaged gear's ratio in the gearbox
    VOL_MASTER: 33, VOL_ENGINE: 34, VOL_EFFECTS: 35, VOL_AMBIENCE: 36,
    RPM_IDLE: 37, RPM_MAX: 38, LIVE: 39,
    NOSE: 40,                     // share of the in-car view that is the nose camera (0 bonnet / cockpit, 1 nose)
    WALL_L: 41, WALL_R: 42,       // distance from the car to the barrier on each side (m)
    REFL_L: 43, REFL_R: 44,       // acoustic reflectivity of that barrier 0..1
    POSTS_L: 45, POSTS_R: 46,     // 1 where the barrier is armco on posts (a ticking reflection at speed)
    AIRBRAKE: 47, AERO_MOVE: 48,  // air-brake deployment 0..1, wing actuator speed 0..1
    CYLINDERS: 49, TURBO_SPOOL: 50,
    RAIN: 51,                     // rain falling, as a share of 10 mm/h (a storm's downpour: 2 to 3)
    WET: 52,                      // water on the track 0..1
    ROOF: 53,                     // 1 when the in-car view is behind a closed cockpit's glass, 0 an open cockpit
    FLOOR: 54,                    // the floor rubbing on the road, 1 when that takes 350 kW
    FACE_L: 55, FACE_R: 56,       // distance from the car to the front of a stand or a building on each side (m)
    FACEG_L: 57, FACEG_R: 58,     // how much of the sound it throws back 0..1
    TREES_L: 59, TREES_R: 60,     // how thick the trees stand behind the barrier 0..1
    OVER: 61,                     // under a bridge 0..1
    HALL: 62,                     // in a closed hall 0..1
    CHARGE: 63,                   // what a full throttle burns now (revs, boost), as a share of the engine's best
    RIVALS: 64, RIVAL_STRIDE: 16, RIVAL_COUNT: 10,
    R_GAIN: 0, R_RPM: 1, R_THROTTLE: 2, R_PAN: 3, R_DIST: 4, R_DDOT: 5, R_LOWPASS: 6, R_SEND: 7, R_WHOOSH: 8,
    R_REAR: 9, R_CUT: 10, R_CYLINDERS: 11, R_RADIUS: 12, R_DRIFT: 13, R_CROSS: 14, R_ID: 15,
    COUNT: 224,
    EV_UI: 1, EV_IMPACT: 2, EV_BACKFIRE: 3, EV_SHIFT: 4, EV_SCRAPE: 5, EV_THUNDER: 6,
  };
}

// The parameter vector before the first frame.
function defaultParams() {
  const L = paramLayout(), p = new Float32Array(L.COUNT);
  p[L.RPM] = p[L.RPM_IDLE] = 3000; p[L.RPM_MAX] = 15000; p[L.VOL_MASTER] = 0.8;
  p[L.VOL_ENGINE] = p[L.VOL_EFFECTS] = p[L.VOL_AMBIENCE] = p[L.LIVE] = p[L.SQPITCH_F] = p[L.SQPITCH_R] = p[L.CHARGE] = 1;
  p[L.WALL_L] = p[L.WALL_R] = p[L.FACE_L] = p[L.FACE_R] = 60;
  for (let o = L.RIVALS; o < L.COUNT; o += L.RIVAL_STRIDE) { p[o + L.R_RPM] = 5000; p[o + L.R_LOWPASS] = 8000; p[o + L.R_DIST] = 50; p[o + L.R_ID] = -1; }
  return p;
}

// kernel.setParams(Float32Array) · kernel.event(code, a, b, c) · kernel.process(outL, outR, n)
function createKernel(sampleRate) {
  const L = paramLayout();
  const sr = sampleRate, isr = 1 / sr, TAU = 6.283185307179586, CB = 32, C_AIR = 340;
  const U = 4.656612873077393e-10, NZ = U * Math.sqrt(sr / 48000);
  const U01 = 2.3283064365386963e-10;
  const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
  const panAng = (p) => (clamp(p, -1, 1) + 1) * 0.7853981633974483;
  const kc = (tau) => 1 - Math.exp(-CB * isr / tau);                         // one-pole coefficient per control block
  const kc4 = (tau) => 1 - Math.exp(-4 * CB * isr / tau);                    // one-pole coefficient per slow-control block
  const ks = (hz) => 1 - Math.exp(-TAU * Math.min(hz, sr * 0.45) * isr);     // one-pole coefficient per sample
  const svf = (hz) => 2 * Math.sin(Math.PI * Math.min(hz, sr * 0.16) * isr); // Chamberlin state-variable tuning
  const pow2 = (n) => { let p = 1; while (p < n) p <<= 1; return p; };
  const SIN = new Float32Array(4097);
  for (let i = 0; i <= 4096; i++) SIN[i] = Math.sin(TAU * i / 4096);
  // The random state sits in an array and each filter's in an object: inside a sample loop the engine keeps both in
  // registers, which it does not do with a closure's variables.
  const seed = new Int32Array([0x2f6e2b1]), draw = () => (seed[0] = (Math.imul(seed[0], 1664525) + 1013904223) | 0);
  const rnd = () => (draw() >>> 0) * U01, noise = () => draw() * NZ;
  const gauss = () => (rnd() + rnd() + rnd() - 1.5) * 2;                      // unit variance, bounded at +-3

  // a Chamberlin state-variable filter (low and band outputs; c from svf(), q = 1 / Q) and a one-pole low-pass (c from ks())
  class Svf {
    constructor() { this.low = 0; this.b = 0; }
    band(x, c, q) { this.low += c * this.b; return (this.b += c * (x - this.low - q * this.b)); }
  }
  class Lp { constructor() { this.y = 0; } run(x, c) { return (this.y += (x - this.y) * c); } }
  // a phase in turns
  class Osc {
    constructor() { this.p = 0; }
    step(inc) { this.p += inc; return (this.p -= this.p | 0); }
    sin(inc) { return SIN[(this.step(inc) * 4096) | 0]; }
  }
  // a blowdown or suction pulse: the difference of two exponentials, decay and rise
  class Pulse {
    constructor() { this.d = 0; this.r = 0; this.kd = 0; this.kr = 0; }
    fire(a, td, tr, frac) {                                    // peak a, time constants (s), frac samples ago
      const kd = this.kd = Math.exp(-isr / td), kr = this.kr = Math.exp(-isr / tr);
      const tp = Math.log(td / tr) * td * tr / (td - tr), amp = a / (Math.exp(-tp / td) - Math.exp(-tp / tr));
      this.d += amp * Math.pow(kd, frac); this.r += amp * Math.pow(kr, frac);
    }
    run() { const y = this.d - this.r; this.d *= this.kd; this.r *= this.kr; return y; }
  }
  const many = (n, C) => Array.from({ length: n }, () => new C());

  // ------------------------------------------------------------------ parameters and their smoothing
  const RIV0 = L.RIVALS, RS = L.RIVAL_STRIDE, NR = L.RIVAL_COUNT, ROLL = L.ROLL;
  const P = defaultParams(), S = Float64Array.from(P), K = new Float64Array(L.COUNT);
  K.fill(kc(0.04));
  K[L.THROTTLE] = kc(0.012); K[L.SPEED] = kc(0.06); K[L.INTERIOR] = K[L.NOSE] = kc(0.12);
  K[L.EVENING] = K[L.CROWD] = K[L.FOREST] = K[L.TREES_L] = K[L.TREES_R] = kc(0.35);
  K[L.VOL_MASTER] = K[L.VOL_ENGINE] = K[L.VOL_EFFECTS] = K[L.VOL_AMBIENCE] = kc(0.08);
  K[L.LIVE] = kc(0.045); K[L.RUN] = kc(0.12); K[L.RPM_IDLE] = K[L.RPM_MAX] = 1;
  K[L.TURBO_SPOOL] = kc(0.035); K[L.FLOOR] = kc(0.006);
  K[L.WALL_L] = K[L.WALL_R] = K[L.FACE_L] = K[L.FACE_R] = kc(0.05); K[L.OVER] = kc(0.012); K[L.TC] = kc(0.02); K[L.REFL_L] = K[L.REFL_R] = K[L.POSTS_L] = K[L.POSTS_R] = kc(0.1);
  K[L.RAIN] = K[L.WET] = kc(0.6); K[L.ROOF] = kc(0.12);
  for (let v = 0; v < NR; v++) {
    const o = RIV0 + v * RS;
    K[o + L.R_RPM] = K[o + L.R_DIST] = K[o + L.R_DDOT] = 0;    // glide and propagation clocks below
    K[o + L.R_GAIN] = kc(0.06); K[o + L.R_THROTTLE] = kc(0.02); K[o + L.R_PAN] = kc(0.018);
    K[o + L.R_LOWPASS] = kc(0.08); K[o + L.R_SEND] = kc(0.1); K[o + L.R_WHOOSH] = kc(0.1); K[o + L.R_REAR] = kc(0.1);
  }
  let sinceParams = 0, ctlN = 0;                       // samples since the last parameter frame (for extrapolating distances)
  // Engine speeds go straight from one frame's value to the next, in a frame's time: in steps they put a 60 Hz buzz on a sweep.
  let frameLen = sr / 60;
  const glide = (i) => { S[i] += (P[i] - S[i]) * Math.min(1, CB / Math.max(CB, frameLen - sinceParams)); };

  // ------------------------------------------------------------------ player engine: 72-degree V10, one exhaust per bank
  // Firing order 1-6-5-10-2-7-3-8-4-9 (bank A = cylinders 1..5, bank B = 6..10): one firing every 72 deg of crank,
  // banks alternating, so each bank pulses 2.5 times per revolution and the pair 5 times. The banks' pipes differ a
  // little and every cylinder has its own small trims, which is where the V10's half orders (2.5, 7.5 ...) come from.
  const ORDER = new Int32Array([0, 5, 4, 9, 1, 6, 2, 7, 3, 8]);
  // Flat-plane V8, with cylinders 1–4 on one bank and 5–8 on the other.
  // Order 1-5-3-7-4-8-2-6: 90 crank degrees per event, 180 per bank.
  const V8_ORDER = new Int32Array([0, 4, 2, 6, 3, 7, 1, 5]);
  // 120-degree V6, with cylinders 1-3 on one bank and 4-6 on the other. Order 1-6-3-4-2-5: 120 crank degrees per
  // event, 240 per bank, so the pair fires evenly, three times a turn, like half a V12.
  const V6_ORDER = new Int32Array([0, 5, 2, 3, 1, 4]);
  const CYL_AMP = new Float64Array([1.0, 0.955, 1.045, 0.975, 1.03, 0.965, 1.05, 0.94, 1.02, 0.99]);
  const CYL_ANG = new Float64Array([0, 0.0007, -0.0005, 0.0004, -0.0008, 0.0006, -0.0003, 0.0008, -0.0006, 0.0002]);
  const CYL_DEC = new Float64Array([1.0, 1.06, 0.95, 1.03, 0.97, 1.05, 0.96, 1.04, 0.98, 1.02]);
  // teeth of each gear's pinion
  const TIN = new Float64Array([13, 15, 17, 19, 21, 23]), LONG_TIN = new Float64Array([13, 15, 17, 19, 21, 23, 25, 27]);
  // What an engine's build changes in its voice.
  //   level: how loud its exhaust is. pipes: each bank's primary and tail (m).
  //   edge, jet: how much of the steepened waves and of the noise in each pulse gets out.
  //   turbine, filter: the share of the sound that has come through a turbine, and its low-pass. side: how far apart the outlets are.
  //   flow: the noise of the steady jet. It goes with the fourth power of the gas's speed at the outlet (Lighthill), which follows
  //     from the power: 0.75 kg/s through the V10's one 120 mm pipe, 0.62 through the 499P's pair and 0.41 through the 296's.
  //   spool, breath, whine: the turbo's level, how much of it is rushing air, and its shaft's turns a second, slow and fast.
  //   gears, coast, grit: the gearbox's level, that of its howl off the throttle, how rough its teeth sound. crown: teeth on the final drive's wheel.
  //   idle, max: the revs a rival's voice runs between.
  const ENGINES = {
    // the RB17's 4.5 l V10
    10: { order: ORDER, teeth: TIN, pipeA: [0.61, 1.02], pipeB: [0.622, 1.04], edge: 1, jet: 1, flow: 1, side: 1, idle: 3000, max: 15000, crown: 33 },
    // The 2030 Formula 1 car's 2.1 l V8: a flat crank, one turbo and one pipe out over the gearbox. No such engine has run yet: its
    // layout is assumed. Its fuel flow is capped from 10,500 rpm on, so its pulses get no stronger from there, only more.
    8: { order: V8_ORDER, teeth: LONG_TIN, level: 1.07, pipeA: [0.50, 0.66], pipeB: [0.513, 0.676], edge: 0.76, jet: 0.7, flow: 0.66, side: 0.4, turbine: 0.72, filter: ks(5000),
      spool: 0.011, whine: [800, 2050], idle: 2700, max: 15200, crown: 41 },
    // The Ferraris' 3.0 l V6, its two turbos between the banks. The 296 GT3's, 600 cv: two long pipes to the tail ...
    6: { order: V6_ORDER, teeth: TIN, pipeA: [0.50, 1.70], pipeB: [0.509, 1.72], edge: 0.8, jet: 0.62, flow: 0.33, side: 0.35, turbine: 0.7, filter: ks(4200),
      spool: 0.017, breath: 0.8, whine: [900, 2600], idle: 1700, max: 8000, crown: 43,
      // (a GT3 car, this and the Arete, turns half as fast as the others: with their gears it whined louder than it fired, like a motor taking charge)
      gears: 0.36, coast: 0.6, grit: 2.6 },
    // ... and the 499P's without its power cap, 900 cv: half as much gas again, a quarter faster out of two short pipes on the deck
    60: { order: V6_ORDER, teeth: LONG_TIN, level: 1.3, pipeA: [0.50, 0.84], pipeB: [0.509, 0.857], edge: 0.95, jet: 0.85, flow: 0.75, side: 0.2, turbine: 0.6, filter: ks(5400),
      spool: 0.02, breath: 0.8, whine: [900, 2800], idle: 2000, max: 9200, crown: 41, gears: 0.5, coast: 0.7, grit: 2 },
    // The Arete's 5.0 l V8 without turbos (audio.js voiceOf): nothing between the valves and the air, pipes tuned for 9,000 rpm
    80: { order: V8_ORDER, teeth: TIN, pipeA: [0.62, 1.12], pipeB: [0.634, 1.15], edge: 1, jet: 0.9, flow: 0.24, side: 0.5, idle: 1900, max: 9000, crown: 45,
      gears: 0.28, coast: 0.75, grit: 2.6 },
  };
  for (const n in ENGINES) ENGINES[n] = { level: 1, turbine: 0, filter: 1, spool: 0, breath: 0, whine: [1, 1], gears: 1, coast: 1, grit: 1, ...ENGINES[n] };
  const engineOf = (n) => ENGINES[n] || ENGINES[10];
  let engine = ENGINES[10];
  let order = ORDER, fireInterval = 0.1, turboInc = 0, turboGain = 0, turboC = svf(1150);
  let engT = 0, dph = 0, rpmN = 0, rpmNow = 3000, load = 0.2, engOn = false;
  let full = 1, strength = 1, dumpC = 0.2;
  let evI = 0, evCyc = 0, nextE = 0.0001, inI = 0, inCyc = 0, nextI = 0.43;
  // combustion state, set at control rate, read by the firing events
  let cov = 0.05, riseS = 0.0002, decAng = 40, pumpA = 0.1, cutAll = false, skip = 0, skipBy = 0, late = 0, limOn = false, limCyc = 0;
  let overFuel = 0, raw = 0, lights = 0, smoulder = 0, rested = 0, weakP = 0, bark = 0, bang = 0, bangN = 0, gateNz = 0.3, inAmt = 0, inDec = 0.002;
  let rpmPrev = 3000, rpmRate = 0, blip = 0, idleWob = 0, idleWobT = 0, wobT = 0, swell = 0, swellT = 0;
  const rV = 0.8, kJ = -0.62, rO = 0.93, cV = ks(5200), cOpen = ks(1700), cHp = ks(82), cNl = svf(5400), cJet = svf(3300), cBark = svf(1080), cGb = svf(2450);
  const cHb = svf(135), cScoop = svf(560), cRoar = svf(1500), cVib = svf(68), cVt1 = svf(5200), cVt2 = svf(7700);
  const cTorque = ks(110), cGust = ks(45), cPopNz = ks(2300), cSideLp = ks(5300), cRunLp = ks(4570), cVibLp = ks(233);
  // one wave in a pipe: w is the write position every pipe shares
  const MP = pow2(Math.ceil(sr * 0.0045) + 4), MM = MP - 1;
  let wP = 0, egt = 0.4;
  class Pipe {
    constructor() { this.buf = new Float32Array(MP); this.n = 1; this.f = 0; }
    len(samples) { const d = Math.max(1, Math.min(MM - 2, samples)); this.n = Math.floor(d); this.f = d - this.n; }
    read(w) { const i = w - this.n, a = this.buf[i & MM]; return a + (this.buf[(i - 1) & MM] - a) * this.f; }
  }
  const kPopR = Math.exp(-isr / 0.00006), kPopD = Math.exp(-isr / 0.0045), kPopN = Math.exp(-isr / 0.036);
  // one bank's exhaust: primary (the valve end reflects), junction into the collector, tail, open end
  class Bank {
    constructor() {
      [this.up, this.upBack, this.tail, this.tailBack] = many(4, Pipe);
      [this.gas1, this.gas2, this.valve, this.open, this.cut, this.popLp] = many(6, Lp);
      this.pulse = new Pulse(); this.gz = 0;                   // gz: how much turbulence the pulse carries
      this.popAt = -1; this.popA = 0; this.popD = 0; this.popR = 0; this.popN = 0;     // unburnt charge lighting in the pipe
    }
    tune(primary, tail) { this.up.len(primary); this.upBack.len(primary); this.tail.len(tail); this.tailBack.len(tail); }
    run(s, nz, w) {                                            // the gas at the valves in, the pressure at the outlet out
      const fj = this.up.read(w), bj = this.tailBack.read(w), fe = this.tail.read(w);
      this.up.buf[w] = s + rV * this.valve.run(this.upBack.read(w), cV);
      this.upBack.buf[w] = kJ * fj + (1 - kJ) * bj;
      let pop = 0;
      if (this.popAt >= 0 && this.popAt-- === 0) { this.popD += this.popA * 1.05; this.popR += this.popA * 1.05; this.popN += this.popA * 0.8; }
      if (this.popD > 1e-5 || this.popN > 1e-5) {
        pop = (this.popD - this.popR) + this.popN * this.popLp.run(nz, cPopNz) * 2.0; pop /= 1 + 0.14 * (pop < 0 ? -pop : pop);
        this.popD *= kPopD; this.popR *= kPopR; this.popN *= kPopN;
      }
      this.tail.buf[w] = (1 + kJ) * fj - kJ * bj + pop;
      const o = this.open.run(fe, cOpen), rad = fe - 0.38 * o;
      this.tailBack.buf[w] = -rO * o;
      return rad - this.cut.run(rad, cHp);
    }
  }
  const bankA = new Bank(), bankB = new Bank(), intake = new Pulse(), runner = new Pipe();
  runner.len(2 * 0.235 / 350 * sr);                            // (the round trip)
  const [honk, steep, jetNz, airbox, scoop, roar, whistle, tub, click1, click2, casing, compressor] = many(12, Svf);
  const [turbine, inside1, inside2, side, runLp, mount1, mount2, torqueLp, gust] = many(9, Lp), valveAir = new Svf();
  const [turboO, cam, shaft, outShaft, meshLo, meshHi, final, mgu, pwm] = many(9, Osc);
  // control-rate engine voicing
  let cGn = 0.3, exG = 0, exDir = 1, exMuf = 0, exLpc = 0.5, sideW = 0.3, nlA = 0, nlB = 0, jetG = 0, flowNz = 0, exBarkG = 0;
  let inG = 0, whG = 0, whC = 0.3, vibG = 0, vtG = 0, camG = 0, camInc = 0, inRoar = 0;
  let shInc = 0, loInc = 0, hiInc = 0, outInc = 0, fdInc = 0, trG = 0, trUn = 0, fdG = 0, trJit = 0, gbGr = 0.05, teethIn = 17, coastT = 0;
  // No two teeth are cut quite alike: each one's error comes round with its shaft, which puts the shaft's turns beside the note of the mesh.
  const PITCH = Float32Array.from({ length: 64 }, () => gauss() * 0.5);
  let steadyG = 0, dumpG = 0, dump = 0;
  let mguInc = 0, mguG = 0, pwmInc = 0, mguRegen = 0;
  let wasShifting = false, prevGear = 1, shiftDown = false, shiftEvDir = 0, shiftAge = 0, shiftCutT = 0;
  let clunkT = 1, thrSlow = 0, lifted = false, sinceLift = 9, lashT = 1, thrLast = 0;
  const kLift = kc(0.09), kEgt = kc(4), kBlip = kc(0.032), kBlipUp = kc(0.00063), kLate = kc(0.05), kCoast = kc(0.005), kDump = Math.exp(-CB * isr / 0.11), kWob = kc(0.013), kRpmRate = kc(0.0041);
  const kBarkDec = Math.exp(-CB * isr / 0.0048), kThrLast = kc(0.00096);
  const kGrMod = kc4(0.032), kJit = kc4(0.043), kScAM = kc4(0.021), kWiT = kc4(0.265), kBuMod = kc4(0.028), kCrE = kc4(0.221), kPaEnv = kc4(0.075);

  // ------------------------------------------------------------------ tyres, wind, brakes, aero
  let roC = 0.1, roG = 0, roGL = 0, roOut = 0, roAir = 0;
  const cAir = svf(212), tyreAir = new Svf();
  let keG = 0, keInc = 0, keF = 1, keR = 1;
  const keC = ks(520);
  let grG = 0, grMod = 1, grModT = 1, grT = 0;
  const grC = ks(130);
  let gvG = 0, gvThr = 1;
  const gv1c = svf(2400), gv2c = svf(650), [gv1, gv2] = many(2, Svf);
  let slipOn = false, scC = 0.1, scGL = 0, scGR = 0, scAM = 1, scAMT = 1;
  let sqFC = 0.1, sqFC2 = 0.2, sqFL = 0, sqFR = 0, sqRC = 0.1, sqRC2 = 0.2, sqRL = 0, sqRR = 0;
  let jitF = 0, jitFT = 0, jitR = 0, jitRT = 0, jitT = 0;
  let skG = 0;
  const sk1c = svf(430), sk2c = svf(790), [scrub, squealF, squealF2, squealR, squealR2, skid, skid2] = many(7, Svf);
  let wiC = 0.1, wiG = 0, wiT = 0.5, wiTT = 0.5, wiTimer = 0, wiRumG = 0;
  const wiRumC = ks(140);
  let buG = 0, buMod = 0.5, buModT = 0.5, buT = 0;
  const buC = ks(105);
  let brG = 0, brC = 0.2, abG = 0, acG = 0, acInc = 0;
  const abC = svf(320), [roll, windL, windR, bedL, bedR, brake, airBr] = many(7, Svf);
  let flG = 0, flC2 = svf(1500);                                    // the floor rubbing on the road: the tub it shakes, and the skid blocks over the grain of the asphalt
  const flC1 = svf(420), [floor1, floor2] = many(2, Svf);
  const [kerb, grass, rumble, buffet] = many(4, Lp), [kerbO, kerbO2, actuator] = many(3, Osc);

  // ------------------------------------------------------------------ rain and thunder
  // The rain around the listener: a hiss of drops on the ground and the trees (a band of noise), and drops striking
  // what is close (the car's glass and roof from the cabin, the helmet, the camera's housing): a Poisson train of
  // impulses, each ringing one of a few resonances of what it hit (a glass or carbon panel's lower modes in a cabin,
  // small hard surfaces' high ones outside), panned left or right. The cabin hears the rain's hiss through its shell.
  // Wet tyres hiss as the tread throws the water out, and the spray drums on the floor and in the wheel arches.
  let rnOn = false, rhC = 0.3, rhG = 0, rtP = 0, rtG = 0, rtQ = 0.32;
  const rtC = new Float64Array(3), [hissL, hissR, dropL0, dropL1, dropL2, dropR0, dropR1, dropR2, tread] = many(9, Svf);
  const RAIN_CAB = [480, 1150, 2500], RAIN_OUT = [2100, 4100, 6900];      // Hz: what the drops ring
  let wtG = 0, wtC = 0.3, wtLG = 0;
  const wtLC = ks(320), [spray1, spray2] = many(2, Lp);
  // Thunder (EV_THUNDER): the sound of a strike d metres off arrives d / 340 s after its flash. The channel is a few
  // kilometres of tortuous path, each stretch of it at its own distance, so what arrives is not a bang but a roll as
  // long as the spread of those distances, in swells (the channel's kinks toward the listener); the air takes the high
  // frequencies over distance, so a far strike is a low rumble and a near one opens with a ripping crack. A few voices.
  const TV = 4, TB = 6;
  const tvWait = new Float64Array(TV), tvT = new Float64Array(TV), tvOn = new Uint8Array(TV), tvC = new Float64Array(TV), tvG = new Float64Array(TV);
  const tvGL = new Float64Array(TV), tvGR = new Float64Array(TV), tvLp1 = new Float64Array(TV), tvLp2 = new Float64Array(TV), tvLp3 = new Float64Array(TV);
  const tvEnv = new Float64Array(TV), tvCr = new Float64Array(TV), tvCrD = new Float64Array(TV), tvHp = new Float64Array(TV), tvDur = new Float64Array(TV);
  const tbT = new Float64Array(TV * TB), tbA = new Float64Array(TV * TB), tbD = new Float64Array(TV * TB);
  let tvN = 0;
  function thunder(dist, pan, ground) {
    let k = 0;
    for (let i = 0; i < TV; i++) { if (!tvOn[i]) { k = i; break; } if (tvG[i] < tvG[k]) k = i; }
    if (!tvOn[k]) tvN++;
    const d = clamp(dist, 200, 20000);
    tvOn[k] = 1; tvWait[k] = d / C_AIR; tvT[k] = 0; tvEnv[k] = 0; tvLp1[k] = tvLp2[k] = tvLp3[k] = tvHp[k] = 0;
    tvG[k] = Math.min(0.5, 380 / d) * (ground ? 1 : 0.6);
    tvC[k] = ks(70 + 1900 * Math.exp(-d / 1400));
    const dur = tvDur[k] = 1.6 + d / 1600 + 1.5 * rnd();
    for (let b = 0; b < TB; b++) {
      const o = k * TB + b;
      tbT[o] = b === 0 ? 0 : dur * (0.08 + 0.7 * rnd() * rnd());
      tbA[o] = b === 0 ? 1 : 0.25 + 0.75 * rnd();
      tbD[o] = 0.25 + dur * (0.15 + 0.25 * rnd());
    }
    tvCr[k] = ground && d < 2500 ? 0.9 * Math.exp(-d / 800) : 0; tvCrD[k] = Math.exp(-1 / (0.09 * sr));
    const a = panAng(pan * 0.85);
    tvGL[k] = Math.cos(a) * 1.2; tvGR[k] = Math.sin(a) * 1.2;
  }

  // ------------------------------------------------------------------ ambience
  let amC = 0.1, amG = 0, gustPh = 0;
  let crG = 0, crTimer = 0, paG = 0, paInc = 0, paEnv = 0, paEnvT = 0, paTimer = 0, paW0 = 0, paW1 = 0.5, paW2 = 0.5;
  let paC1 = 0.1, paC2 = 0.2;
  const crE = new Float64Array(3), crT = new Float64Array(3), [cr0, cr1, cr2, pa1, pa2] = many(5, Svf), paLp = new Lp(), paO = new Osc();
  const cr0C = svf(380), cr1C = svf(900), cr2C = svf(1900), paLpC = ks(2200);
  let birdT = 2.5, crickT = 1.2;

  // ------------------------------------------------------------------ rival engine voices
  // Each voice has its own phase, cylinder trims, pipe length and formant, radiated into a
  // propagation delay line: the read point sits at the retarded distance, so Doppler, including the shift of the pipe
  // resonances and of the car's wind noise, comes out of the geometry. A second reading, a little later, is the sound that came by
  // way of the ground: the two take notches out of each other that sweep as the car goes by. Then air absorption, distance, direction.
  const RDM = pow2(Math.ceil(sr * 0.95)) - 1, EAR = pow2(Math.ceil(sr * 0.0007) + 2) - 1;
  class Rival {
    constructor() {
      this.id = -1; this.on = false; this.t = 0; this.next = 0; this.ev = 0; this.w = 0;          // phase in cycles, next firing, its cylinder
      this.engine = ENGINES[10]; this.cylinders = 10; this.trims = new Float64Array(10); this.pipe = 1; this.fc = 0; this.cov = 0;      // the car's own voice
      this.inc = 0; this.gz = 0; this.ld = 0; this.cut = false; this.amp = 0; this.jet = 0; this.tilt = 0; this.wh = 0;
      this.gl = 0; this.gr = 0; this.gs = 0; this.c = 0; this.del = 0; this.dInc = 0;              // pan, send, air, delay and its glide
      this.gap = 0; this.gInc = 0;                                                  // how much later the sound by way of the ground is
      this.pulse = new Pulse(); [this.body, this.road] = many(2, Svf); [this.loop, this.jetLp, this.tiltLp, this.air, this.ground] = many(5, Lp);
      this.ear = new Float32Array(EAR + 1); this.itd = this.itdInc = this.age = 0;
      this.buf = new Float32Array(1024); this.line = new Float32Array(RDM + 1);
    }
    clear() {
      // Ignore air older than this voice. Clearing ten full delay
      // lines in one worklet callback makes a cut expensive.
      this.age = 0; this.buf.fill(0); this.ear.fill(0);
      this.loop.y = this.jetLp.y = this.tiltLp.y = this.air.y = this.ground.y = 0;
      this.body.low = this.body.b = this.road.low = this.road.b = this.pulse.d = this.pulse.r = 0;
    }
  }
  const rivals = many(NR, Rival);
  const cTiltR = ks(2600);

  // ------------------------------------------------------------------ one-shots (impacts, UI, birds)
  const NS = 24;
  const osAct = new Uint8Array(NS), osDelay = new Int32Array(NS), osBus = new Uint8Array(NS);
  const osF = new Float64Array(NS), osGl = new Float64Array(NS), osPh = new Float64Array(NS), osPh2 = new Float64Array(NS), osR2 = new Float64Array(NS);
  const osA1 = new Float64Array(NS), osA2 = new Float64Array(NS), osNz = new Float64Array(NS), osFc = new Float64Array(NS), osQ = new Float64Array(NS);
  const osLo = new Float64Array(NS), osBd = new Float64Array(NS), osAtk = new Float64Array(NS), osAtkInc = new Float64Array(NS);
  const osEnv = new Float64Array(NS), osDec = new Float64Array(NS), osGL = new Float64Array(NS), osGR = new Float64Array(NS), osSend = new Float64Array(NS);
  const busG = new Float64Array(3);           // 0 effects, 1 ambience, 2 interface
  let osN = 0;
  // delay s, f0 Hz, glide (end/start pitch over one decay), tone amp, partial ratio, partial amp, noise amp, band Hz, band Q,
  // attack s, decay s, pan -1..1, reverb send, bus
  function shot(delay, f0, glide, a1, r2, a2, nz, bpHz, bpQ, attack, decay, pan, send, bus) {
    let k = -1, quiet = 1e9;
    for (let i = 0; i < NS; i++) {
      if (!osAct[i]) { k = i; break; }
      if (osEnv[i] < quiet) { quiet = osEnv[i]; k = i; }
    }
    if (!osAct[k]) osN++;
    osAct[k] = 1; osDelay[k] = Math.max(0, delay * sr) | 0; osBus[k] = bus;
    osF[k] = f0; osGl[k] = glide === 1 ? 1 : Math.exp(Math.log(glide) / (decay * sr)); osPh[k] = 0; osPh2[k] = 0; osR2[k] = r2;
    osA1[k] = a1; osA2[k] = a2; osNz[k] = nz; osFc[k] = svf(bpHz); osQ[k] = 1 / bpQ; osLo[k] = 0; osBd[k] = 0;
    osAtk[k] = attack > 0 ? 0 : 1; osAtkInc[k] = attack > 0 ? 1 / (attack * sr) : 1;
    osEnv[k] = 1; osDec[k] = Math.exp(-1 / (decay * sr));
    const a = panAng(pan);
    osGL[k] = Math.cos(a) * 1.2; osGR[k] = Math.sin(a) * 1.2; osSend[k] = send;
  }
  const nzShot = (delay, nz, bpHz, bpQ, attack, decay, pan, send) => shot(delay, 0, 1, 0, 1, 0, nz, bpHz, bpQ, attack, decay, pan, send, 0);
  const A5 = 880, B5 = 987.77, CS6 = 1108.73, E6 = 1318.51, A6 = 1760;
  const UI_TONES = [
    null,
    [[0, A5, 0.11, 0.08], [0.055, E6, 0.11, 0.1]],                                                                     // select
    null,
    [[0, A5, 0.2, 0.11]],                                                                                              // count
    [[0, A5, 0.16, 0.42], [0, A6, 0.2, 0.5], [0.012, E6, 0.1, 0.4]],                                                   // go
    [[0, CS6, 0.12, 0.1], [0.08, E6, 0.12, 0.14]],                                                                     // lap
    [[0, A5, 0.12, 0.12], [0.06, CS6, 0.12, 0.12], [0.12, E6, 0.12, 0.13], [0.18, A6, 0.13, 0.22]],                    // best
    [[0, E6, 0.14, 0.09], [0.14, E6, 0.14, 0.09], [0.28, A6, 0.15, 0.2]],                                              // final lap
    [[0, A5, 0.13, 0.6], [0.09, CS6, 0.12, 0.6], [0.18, E6, 0.12, 0.65], [0.27, A6, 0.13, 0.8], [0.27, B5 * 2, 0.05, 0.7]], // finish
  ];
  function tone(delay, f, amp, decay) { shot(delay, f, 1, amp, 2, amp * 0.28, 0, 1000, 1, 0.004, decay, 0, 0.12, 2); }
  function ui(kind) {
    if (UI_TONES[kind]) for (const t of UI_TONES[kind]) tone(t[0], t[1], t[2], t[3]);
  }
  // impacts carry weight: a low body thump (chassis), the material's ring or crack, and debris noise
  function impact(strength, kind, pan) {
    const s = clamp(strength, 0, 1), q = 0.35 + 0.65 * s;
    if (s <= 0) return;
    if (kind === 0) {                                     // barrier
      shot(0, 62, 0.5, 0.6 * q, 1.7, 0.25 * q, 0, 1000, 1, 0.0015, 0.16, pan * 0.4, 0.3, 0);
      nzShot(0, 0.55 * q, 800, 0.8, 0.001, 0.09, pan, 0.4);
      nzShot(0.006, 0.3 * q, 3000, 1.1, 0.003, 0.18, pan, 0.45);
      if (s > 0.4) nzShot(0.05 + 0.04 * rnd(), 0.14 * s, 5200, 1.4, 0.002, 0.25, pan * 1.2, 0.5);   // debris
    } else if (kind === 1) {                              // car to car: carbon crack + thump
      shot(0, 310, 0.9, 0.3 * q, 2.76, 0.2 * q, 0, 1000, 1, 0.0006, 0.05, pan, 0.3, 0);
      nzShot(0, 0.42 * q, 1800, 1.0, 0.0006, 0.05, pan, 0.35);
      shot(0, 85, 0.6, 0.42 * q, 2.1, 0.1 * q, 0, 1000, 1, 0.001, 0.08, pan * 0.5, 0.2, 0);
    } else {                                              // the floor comes down on the road: plank on asphalt, chassis thud, as loud as it is fast
      nzShot(0, 0.32 * s, 4200, 1.0, 0.002, 0.08, pan, 0.25);
      nzShot(0, 0.2 * s, 1300, 1.6, 0.002, 0.06, pan, 0.2);
      shot(0, 48, 0.7, 0.45 * s, 1.6, 0.12 * s, 0, 1000, 1, 0.002, 0.09, 0, 0.15, 0);
    }
  }
  function scrape(strength, pan) {
    const s = clamp(strength, 0, 1);
    if (s <= 0) return;
    nzShot(0, 0.24 * s, 2800, 0.9, 0.012, 0.14, pan, 0.35);
    nzShot(0, 0.22 * s, 700, 1.5, 0.012, 0.12, pan, 0.3);
    nzShot(0, 0.1 * s, 6200, 3, 0.01, 0.1, pan, 0.3);
  }
  // dog engagement: metallic knock through the tub plus a driveline thump
  function clunk(up) {
    if (clunkT < 0.075) return;
    clunkT = 0;
    const it = S[L.INTERIOR], g = S[L.RUN];
    shot(0.002, up ? 168 : 138, 0.68, (0.12 + 0.20 * it) * g, 2.65, (0.045 + 0.08 * it) * g, 0, 1000, 1, 0.0005, 0.042, 0, 0.14, 0);
    nzShot(0.002, (0.08 + 0.14 * it) * g, up ? 3100 : 2500, 1.4, 0.0004, 0.016, 0, 0.12);
    shot(0.007, up ? 58 : 50, 0.78, (0.10 + 0.20 * it) * g, 1.55, (0.03 + 0.05 * it) * g, 0, 1000, 1, 0.0015, 0.085, 0, 0.08, 0);
  }
  function lash(amount) {
    if (lashT < 0.22) return;
    lashT = 0;
    const it = S[L.INTERIOR], g = S[L.RUN] * amount;
    shot(0, 46, 0.82, (0.08 + 0.15 * it) * g, 2.35, 0.035 * g, 0, 1000, 1, 0.0025, 0.09, 0, 0.06, 0);
    nzShot(0, (0.025 + 0.045 * it) * g, 950, 1.8, 0.0018, 0.035, 0, 0.06);
  }
  // a forwarded backfire: one bang in a pipe (it rings through the exhaust like a real one)
  function backfire(strength) {
    const s = clamp(strength, 0, 1);
    bang = Math.max(bang, 0.45 + 0.55 * s);
    bangN = Math.max(bangN, 1);
  }

  // ------------------------------------------------------------------ space: echoes, late sound, the cabin
  const ERM = pow2(Math.ceil(sr * 0.42)) - 1, erBuf = new Float32Array(ERM + 1);
  let postInc = 0, postL = 0, postR = 0;
  const kErFade = 1 - Math.exp(-isr / 0.0026), erJump = sr * 0.005;
  // position p (samples, with a fraction) of a ring buffer
  const tap = (buf, mask, p) => { const i = p | 0, a = buf[i & mask]; return a + (buf[(i + 1) & mask] - a) * (p - i); };
  // One echo of the car: delay d and its glide per sample, fade f and its target t (a jump fades out, snaps, fades in); g: its gain, c: its
  // dullness, low: a surface that is itself low throws back only waves shorter than it is high.
  class Echo {
    constructor(low) { this.d = sr * 0.3; this.glide = 0; this.f = 0; this.t = 1; this.y = 0; this.z = 0; this.g = 0; this.c = 0.5; this.low = low ? cLow : 0; }
    // a surface d metres off that returns g of the pressure, up to hz, to a listener `off` metres along the car
    to(d, off, g, hz) {
      const path = Math.hypot(2 * d, off), want = Math.min((path - off) / C_AIR * sr + 2, ERM - 4);
      this.g = g * 6.4 / path; this.c = ks(hz);
      if (Math.abs(want - this.d) > erJump) { this.glide = 0; if (this.f < 0.02) { this.d = want; this.t = 1; } else this.t = 0; }
      else { this.glide = clamp((want - this.d) / (4 * CB), -0.3, 0.3); this.t = 1; }
    }
    run(w) {
      this.f += (this.t - this.f) * kErFade; this.d += this.glide;
      this.y += (tap(erBuf, ERM, w + ERM + 1 - this.d) - this.y) * this.c; this.z += (this.y - this.z) * this.low;
      return (this.y - this.z) * this.g * this.f;
    }
  }
  const cLow = ks(280), [wallL, wallR, wallX] = [1, 1, 1].map((low) => new Echo(low)), [faceL, faceR, faceX, deck] = many(4, Echo), [postOL, postOR] = many(2, Osc);
  // The late sound: how much of the car's goes into it, how much of everything else's, and, among trees, less of its low notes:
  // trunks and branches scatter only what is shorter than they are thick.
  let lateG = 0, lateRest = 0.3, lateHp = 0, latePower = 0, lateLength = 0;
  const late1 = (g, seconds) => { latePower += g * g; lateLength += g * g * seconds; }, near = (d) => clamp((60 - d) / 20, 0, 1);
  const cTree = ks(800), treeLp = new Lp();
  const RVLEN = [1123, 1447, 1789, 2203].map((n) => Math.round(n * sr / 48000));
  const RVM = pow2(RVLEN[3] + 2) - 1;
  const rv0 = new Float32Array(RVM + 1), rv1 = new Float32Array(RVM + 1), rv2 = new Float32Array(RVM + 1), rv3 = new Float32Array(RVM + 1);
  const APL1 = Math.round(sr * 0.0047), APL2 = Math.round(sr * 0.0113), APM = pow2(APL2 + 2) - 1;
  const ap1 = new Float32Array(APM + 1), ap2 = new Float32Array(APM + 1);
  const rvG = new Float64Array(4), [damp0, damp1, damp2, damp3] = many(4, Lp);
  let rvDamp = ks(4200);
  // Inside a closed car: a hard little room some 2 m long, 1.3 wide and 1.1 high. Its lines are the round trips between those walls.
  const BOX = [0.0117, 0.0091, 0.0076, 0.0065].map((t) => Math.round(t * sr)), BXM = pow2(BOX[0] + 2) - 1, box = BOX.map(() => new Float32Array(BXM + 1));
  const boxK = BOX.map((n) => Math.pow(10, -3 * n * isr / 0.1)), boxLp = many(4, Lp), cBox = ks(3200);
  let boxG = 0;
  // ------------------------------------------------------------------ master: low cut, bus compressor, look-ahead true-peak limiter
  let master = 1, now = 0, dn = 1e-18, cbPos = 0, first = true;
  const hpK = Math.exp(-TAU * 24 * isr);
  let cpG = 1, cpGT = 1;
  const cpK = 1 - Math.exp(-isr / 0.05), cpAtt = kc(0.05), cpRel = kc(0.6);
  const LA = Math.max(8, Math.round(sr * 0.0012)), LAM = pow2(LA + 4) - 1, bus = new Lp(), lmG = new Lp();
  let lmEnv = 0, lmHold = 0;
  lmG.y = 1;
  const CEIL = 0.84, lmAtt = 1 - Math.exp(-isr / (LA * isr * 0.22)), lmRel = Math.exp(-isr / 0.12), lmRelG = 1 - Math.exp(-isr / 0.052);
  // one side of the master
  class Side {
    constructor() { this.look = new Float32Array(LAM + 1); this.x = 0; this.y1 = 0; this.y2 = 0; this.q1 = 0; this.q2 = 0; this.q3 = 0; }
    // low cut: two one-pole high-passes (24 Hz)
    cut(x) { const y = hpK * (this.y1 + x - this.x); this.y2 = hpK * (this.y2 + y - this.y1); this.x = x; this.y1 = y; return this.y2; }
    // inter-sample peak estimate (half-sample cubic interpolation)
    peak(x) {
      const mid = (-this.q3 + 9 * this.q2 + 9 * this.q1 - x) * 0.0625;
      this.q3 = this.q2; this.q2 = this.q1; this.q1 = x;
      return Math.max(Math.abs(x), Math.abs(mid));
    }
  }
  const sideL = new Side(), sideR = new Side();

  // ------------------------------------------------------------------ firing events
  // One exhaust event: decides whether the cylinder burns, how hard and how sharp, its timing scatter, and whether
  // unburnt charge lights in the pipe. frac = how many samples ago the event fell (sub-sample exact pulse timing).
  function exFire(frac) {
    const c = order[evI], bank = evI & 1 ? bankB : bankA;
    let a, rise = riseS, dec = decAng, gz = gateNz, popA = 0, burn = !cutAll && !(limOn && (limCyc % 5) >= 2);     // hard-cut limiter: 2 cycles fire, 3 cut
    const cyc = evCyc;
    // Traction control leaves out one firing in so many, dealt out evenly and a little loosely, so that it goes round the cylinders.
    if (burn && (skip += skipBy * (0.6 + 0.8 * rnd())) >= 1) { skip -= 1; burn = false; }
    if (overFuel > 0) burn = burn && rnd() < overFuel;              // overrun: only some cylinders get the retarded spark
    if (burn) {
      const ld = overFuel > 0 && load < 0.12 ? 0.04 + 0.22 * rnd() * (0.4 + lights) : load, cv = cov + 0.05 * late;
      a = (0.1 + 0.9 * ld) * strength * CYL_AMP[c] * (1 + swell + cv * gauss());
      if (weakP > 0 && rnd() < weakP) a *= 0.35 + 0.3 * rnd();       // slow burn at idle: the lumpy cycles
      // (a charge lit late is still burning when the valve opens: more pressure let out, longer and rougher; one after a rest burns better)
      a *= (1 + 0.36 * bark) * (1 + 0.3 * late) * (1 + 0.05 * rested);
      rise *= 1 + 0.25 * cv * gauss();
      dec *= CYL_DEC[c] * (1 + 0.5 * cv * gauss()) * (1 + 0.2 * late);
      gz *= 1 + 0.2 * late; rested = 0;
    } else {
      a = pumpA * CYL_AMP[c] * (1 + 0.15 * gauss());                // no combustion: a soft pumping pulse
      rise *= 4; dec *= 1.3; gz *= 1.2; rested = 1;
    }
    // Unburnt charge smoulders in the hot pipe, an uneven roar, and gathers there until it lights: the longer that takes, the harder it
    // goes off. So the bangs come at uneven times and in all sizes, some ten a second, not one for every cylinder left out.
    if (lights > 0) {
      if (!burn) { raw++; bank.popN += smoulder * (0.3 + 1.4 * rnd()); }
      if (raw > 4 && rnd() < lights * raw * 0.0009) { popA = Math.min(0.7, 0.08 + 0.007 * raw) * (0.6 + 0.6 * rnd()); raw = 0; }
    } else raw = 0;
    if (bang > 0) { popA = Math.max(popA, bang); if (--bangN <= 0) bang = 0; else bang *= 0.88; }
    const td = Math.max(0.00018, 0.55 * dec / (6 * Math.max(rpmNow, 500)) + 0.45 * dec * 1.25e-5), tr = Math.min(rise, td * 0.45);
    bank.pulse.fire(a, td, tr, frac); bank.gz = gz;
    if (popA > 0) { bank.popAt = (sr * (popA > 0.85 ? 0.0002 + 0.0012 * rnd() : 0.0005 + 0.004 * rnd())) | 0; bank.popA = popA; }
    // Even crank spacing, fixed per-cylinder phasing and combustion timing scatter.
    if (++evI === order.length) { evI = 0; evCyc = cyc + 1; limCyc++; }
    nextE = evCyc + evI * fireInterval + CYL_ANG[order[evI]] + cov * 0.012 * gauss() * (1 - 0.6 * rpmN);
  }
  // One intake event (that cylinder's induction stroke): suction pulse into the runner; returns the valve-closing click
  function inFire(frac) {
    const c = order[inI];
    const a = inAmt * CYL_AMP[(c + 3) % order.length] * (1 + 0.6 * cov * gauss());
    const td = Math.max(0.0003, inDec * CYL_DEC[c]);
    intake.fire(a, td, td * 0.3, frac);
    const click = (0.6 + 0.8 * rnd()) * (c & 1 ? 1 : 0.8);
    if (++inI === order.length) { inI = 0; inCyc += 1; }
    nextI = inCyc + 0.43 + inI * fireInterval + CYL_ANG[order[inI]];
    return click;
  }

  // slowly varying voices: tyres, wind, brakes, aero, ambience and the space, every fourth control block
  function slowControl() {
    let i;
    const dtc = 4 * CB * isr;
    const interior = S[L.INTERIOR], nose = S[L.NOSE] * interior, cock = interior - nose, chase = 1 - interior;
    const vFx = S[L.VOL_EFFECTS], vAmb = S[L.VOL_AMBIENCE];
    // ---- tyres
    const cab = interior * clamp(S[L.ROOF], 0, 1), helm = interior - cab;
    const v = S[L.SPEED], vr = Math.min(1.3, v / 70), tyreW = chase + 0.85 * cock + 1.3 * nose;
    const hard = S[ROLL] + 0.8 * S[ROLL + 1] + 1.25 * S[ROLL + 4];
    flC2 = svf(500 + v / 0.045);                                   // (stones some 4 cm apart: the faster, the higher)
    // rolling: 32 dB for ten times the speed, loudest near 1 kHz (CNOSSOS-EU); in the car also the ring of the air in the tyres, one
    // wave round the 1.8 m of each, which comes up through the suspension
    roC = svf((330 + 9 * v) * (1 + 0.6 * S[ROLL + 4] / (hard + 0.05)));
    roG = vFx * 0.28 * Math.pow(vr, 1.6) * hard * tyreW; roGL = roG * (0.5 + 0.5 * cock); roOut = 0.28 * vFx * Math.pow(vr, 1.6) * hard; roAir = roG * 0.22 * cab;
    keG = vFx * 0.55 * S[L.KERB] * (0.8 + 0.4 * interior); keInc = Math.max(4, v / 0.6) * isr;      // (track.js kerbTooth: a tooth every 0.6 m)
    grG = vFx * 3.4 * S[ROLL + 2] * Math.min(1, v / 25);
    if ((grT -= dtc) <= 0) { grT = 0.107 + 0.293 * rnd(); grModT = 0.35 + 1.1 * rnd(); }
    grMod += (grModT - grMod) * kGrMod;
    gvG = vFx * S[ROLL + 3] * Math.min(1, v / 18);
    gvThr = 1 - 2 * (50 + 650 * Math.min(1, v / 30)) * isr;
    const scF = S[L.SCRUB_F], scR = S[L.SCRUB_R], sqF = S[L.SQUEAL_F], sqR = S[L.SQUEAL_R], skd = S[L.SKID];
    slipOn = scF + scR + sqF + sqR + skd > 1e-3;
    if ((jitT -= dtc) <= 0) { jitT = 0.053 + 0.133 * rnd(); jitFT = rnd() * 2 - 1; jitRT = rnd() * 2 - 1; scAMT = 0.55 + 0.9 * rnd(); }
    jitF += (jitFT - jitF) * kJit; jitR += (jitRT - jitR) * kJit; scAM += (scAMT - scAM) * kScAM;
    const aF = panAng(S[L.PAN_F]), aR = panAng(S[L.PAN_R]);
    const cF = Math.cos(aF) * 1.2, sF = Math.sin(aF) * 1.2, cR = Math.cos(aR) * 1.2, sR = Math.sin(aR) * 1.2;
    const scLvl = vFx * 0.2 * Math.min(1.2, scF + scR), scW = scF / (scF + scR + 1e-4);
    scC = svf(480 + 160 * scW + 60 * jitF);
    scGL = scLvl * (cF * scW + cR * (1 - scW)); scGR = scLvl * (sF * scW + sR * (1 - scW));
    const fF = 1180 * clamp(S[L.SQPITCH_F], 0.6, 1.6) * (1 + 0.035 * jitF), fR = 990 * clamp(S[L.SQPITCH_R], 0.6, 1.6) * (1 + 0.035 * jitR);
    sqFC = svf(fF); sqFC2 = svf(fF * 2.03); sqRC = svf(fR); sqRC2 = svf(fR * 2.03);
    const lF = vFx * 0.3 * Math.pow(clamp(sqF, 0, 1.5), 1.2), lR = vFx * 0.3 * Math.pow(clamp(sqR, 0, 1.5), 1.2);
    sqFL = lF * cF; sqFR = lF * sF; sqRL = lR * cR; sqRR = lR * sR;
    skG = vFx * 0.2 * clamp(skd, 0, 1.5);
    // carbon brakes: a dry hiss that grows with pedal and speed, a grind as the car slows
    const brk = clamp(S[L.BRAKE], 0, 1);
    brG = vFx * 0.05 * brk * Math.min(1, v / 30) * (0.5 + 0.5 * interior) * (1 + 1.5 * clamp((14 - v) / 10, 0, 1));
    brC = svf(1100 + 60 * Math.min(v, 80));
    // active aero: the air brake makes a deep roar of its own; actuators whirr while the wings move
    abG = vFx * 0.5 * clamp(S[L.AIRBRAKE], 0, 1) * Math.min(1.2, v * v / 4900) * (0.6 + 0.4 * interior);
    acG = vFx * 0.012 * clamp(S[L.AERO_MOVE], 0, 1) * (0.3 + 0.7 * interior); acInc = 640 * isr;

    // ---- wind
    const va = S[L.WIND], windW = 0.7 * chase + 1.1 * (cock - cab) + 0.75 * cab + 1.2 * nose;
    if ((wiTimer -= dtc) <= 0) { wiTimer = 0.533 + 1.333 * rnd(); wiTT = rnd(); }
    wiT += (wiTT - wiT) * kWiT;
    wiC = svf((220 + 7 * va + 80 * wiT) * (1 - 0.35 * cab));
    wiG = vFx * 0.75 * Math.min(1.4, va * va / 8100) * windW * (0.75 + 0.25 * wiT); wiRumG = wiG * 2.2;
    const dr = clamp((S[L.DRAFT] - 0.3) / 0.5, 0, 1);
    if ((buT -= dtc) <= 0) { buT = 0.133 + 0.24 * rnd(); buModT = rnd(); }
    buMod += (buModT - buMod) * kBuMod;
    buG = vFx * 3.2 * dr * Math.min(1, v / 50) * (0.3 + 0.7 * buMod);

    // ---- rain, wet tyres
    const rain = clamp(S[L.RAIN], 0, 4), wet = clamp(S[L.WET], 0, 1);
    rnOn = rain > 0.01 || wet * v > 0.3;
    rhG = vAmb * 0.05 * Math.sqrt(rain) * (chase + 0.45 * helm + 0.22 * cab);
    rhC = svf(3600 - 2500 * cab);
    // drops striking near: from a cabin, on the windscreen and the roof (more of them at speed: the glass sweeps the
    // air's drops up), elsewhere the lens housing or the helmet
    rtP = Math.min(0.45, rain * (cab * 700 * (1 + v / 22) + helm * 500 * (1 + v / 30) + chase * 900) * isr);
    rtG = vFx * (0.1 * cab + 0.035 * helm + 0.022 * chase) / Math.sqrt(1 + rtP * sr / 1500);
    const fr = cab > 0.5 ? RAIN_CAB : RAIN_OUT;
    rtQ = cab > 0.5 ? 0.16 : 0.32;
    for (i = 0; i < 3; i++) rtC[i] = svf(fr[i] * (0.97 + 0.06 * rnd()));
    const wv = Math.pow(Math.min(1.3, v / 70), 1.5) * wet;
    wtG = vFx * 0.4 * wv * tyreW; wtC = svf(1500 + 28 * Math.min(v, 90)); wtLG = vFx * 0.9 * wv * (0.4 + 0.6 * interior);
    roG *= 1 - 0.45 * wet; roGL *= 1 - 0.45 * wet;

    // ---- ambience: conifer wind, grandstand murmur, distant PA, evening birds and crickets
    const ev = S[L.EVENING], crowd = S[L.CROWD];
    gustPh += dtc * 0.07; if (gustPh > 1000) gustPh -= 1000;
    amC = svf(900 - 260 * ev + 150 * wiT);
    amG = vAmb * 0.085 * (1 - 0.35 * ev) * (0.6 + 0.25 * Math.sin(TAU * gustPh) + 0.15 * Math.sin(TAU * 2.9 * gustPh + 1));
    crG = vAmb * 0.17 * crowd; paG = vAmb * 0.11 * crowd;
    if (crG > 1e-5) {
      if ((crTimer -= dtc) <= 0) { crTimer = 0.4 + 1.07 * rnd(); for (i = 0; i < 3; i++) crT[i] = 0.25 + 0.75 * rnd() * rnd(); }
      for (i = 0; i < 3; i++) crE[i] += (crT[i] - crE[i]) * kCrE;
      if ((paTimer -= dtc) <= 0) { paTimer = 0.24 + 0.69 * rnd(); paEnvT = rnd() < 0.3 ? 0 : 0.3 + 0.7 * rnd(); paW0 = rnd(); paW1 = rnd(); paW2 = rnd(); }
      paEnv += (paEnvT - paEnv) * kPaEnv;
      paInc = (104 + 26 * paW0) * isr; paC1 = svf(430 + 380 * paW1); paC2 = svf(1250 + 900 * paW2);
    }
    birdT -= dtc;
    if (birdT <= 0) {
      birdT = (2.5 + 5 * rnd()) / Math.max(0.15, 1 - ev * 1.5);
      const lvl = vAmb * 0.02 * clamp(1 - ev / 0.62, 0, 1);
      if (lvl > 1e-5) {
        const n = 2 + (rnd() * 4) | 0, f0 = 2600 + 2000 * rnd(), pan = rnd() * 1.6 - 0.8, gap = 0.07 + 0.05 * rnd();
        for (i = 0; i < n; i++) shot(i * gap, f0 * (0.92 + 0.2 * rnd()), 0.75 + 0.6 * rnd(), lvl, 2, lvl * 0.12, 0, 1000, 1, 0.004, 0.03 + 0.02 * rnd(), pan, 0.6, 1);
      }
    }
    crickT -= dtc;
    if (crickT <= 0) {
      crickT = 0.2 + 0.6 * rnd();
      const lvl = vAmb * 0.02 * clamp((ev - 0.45) / 0.35, 0, 1) * (1 - 0.42 * S[L.FOREST]);
      if (lvl > 1e-5) {
        const f0 = 4300 + 500 * rnd(), pan = rnd() * 1.8 - 0.9, n = 3 + (rnd() * 3) | 0;
        for (i = 0; i < n; i++) shot(i * 0.026, f0, 1, lvl, 1.5, lvl * 0.2, 0, 1000, 1, 0.002, 0.007, pan, 0.4, 1);
      }
    }

    // ---- space: the car's mirror image in each surface beside it, heard from where the listener sits (about 6 m behind it in the
    // chase view). Its sound there is what is heard at 6.4 m, less the longer way; a cabin's shell, or a helmet, lets part of it in.
    const shell = 1 - 0.55 * helm - 0.72 * cab, dull = 1 - 0.5 * helm - 0.75 * cab, off = 6.4 * chase + 1.5 * cock + 4.5 * nose;
    const wl = clamp(S[L.WALL_L], 0.5, 60), wr = clamp(S[L.WALL_R], 0.5, 60), rl = clamp(S[L.REFL_L], 0, 1) * near(wl), rr = clamp(S[L.REFL_R], 0, 1) * near(wr);
    const al = clamp(S[L.FACE_L], 2, 60), ar = clamp(S[L.FACE_R], 2, 60), bl = clamp(S[L.FACEG_L], 0, 1) * near(al), br = clamp(S[L.FACEG_R], 0, 1) * near(ar);
    const under = clamp(S[L.OVER], 0, 1);
    wallL.to(wl, off, rl * shell, 6500 * dull); wallR.to(wr, off, rr * shell, 6500 * dull); wallX.to(wl + wr, off, 0.7 * rl * rr * shell, 4500 * dull);
    faceL.to(al, off, bl * shell, 3600 * dull); faceR.to(ar, off, br * shell, 3600 * dull); faceX.to(al + ar, off, 0.7 * bl * br * shell, 2500 * dull);
    deck.to(4.6, off, 0.8 * under * shell, 5000 * dull);
    postInc = v / 2.0 * isr; postL = 0.45 * clamp(S[L.POSTS_L], 0, 1); postR = 0.45 * clamp(S[L.POSTS_R], 0, 1);
    // What is left after those: next to nothing in the open; between two fronts sound goes to and fro and up out of the street, among
    // trees it is scattered from trunk to trunk, in a hall it stays. Each has its loudness and its length; the loudest sets the length.
    const street = Math.sqrt(bl * br), trees = 0.5 * (clamp(S[L.TREES_L], 0, 1) + clamp(S[L.TREES_R], 0, 1)), hall = clamp(S[L.HALL], 0, 1);
    latePower = lateLength = 0;
    late1(0.015, 0.4); late1(0.05 * rl * rr, 0.3); late1(0.22 * street + 0.05 * Math.max(bl, br), 0.6 + 0.9 * street); late1(0.11 * trees, 0.8); late1(0.3 * under, 0.45); late1(0.6 * hall, 2);
    const rt = lateLength / latePower, all = Math.sqrt(latePower);
    lateHp = 0.85 * Math.min(1, 0.11 * trees / all); lateRest = 0.3 + 0.7 * Math.min(1, all / 0.2);
    for (i = 0; i < 4; i++) rvG[i] = Math.pow(10, -3 * RVLEN[i] * isr / rt);
    lateG = all * shell * Math.sqrt(1 - rvG[1] * rvG[1]);
    rvDamp = ks((5200 - 1200 * hall) * (1 - 0.6 * cab));
    boxG = 0.34 * cab;
  }

  // ------------------------------------------------------------------ control rate (every CB samples)
  function control() {
    let i;
    for (i = 0; i < RIV0; i++) if (i !== L.RPM) S[i] += (P[i] - S[i]) * K[i];
    glide(L.RPM);
    const dtc = CB * isr;
    sinceParams += CB;
    if (engT > 4096) { engT -= 4096; nextE -= 4096; nextI -= 4096; evCyc -= 4096; inCyc -= 4096; }
    dn = -dn;
    const interior = S[L.INTERIOR], nose = S[L.NOSE] * interior, cock = interior - nose, chase = 1 - interior;
    const vEng = S[L.VOL_ENGINE] * S[L.RUN], vFx = S[L.VOL_EFFECTS], vAmb = S[L.VOL_AMBIENCE];
    busG[0] = vFx; busG[1] = vAmb; busG[2] = 1;
    engOn = vEng > 1e-4;
    if (engineOf(P[L.CYLINDERS]) !== engine) {
      engine = engineOf(P[L.CYLINDERS]); order = engine.order; skip = raw = 0; fireInterval = 1 / order.length;
      evI = inI = 0; evCyc = inCyc = engT; nextE = engT; nextI = engT + 0.43;
      turbine.y = 0;
    }
    const idle = S[L.RPM_IDLE], rmax = Math.max(idle + 1000, S[L.RPM_MAX]);
    // idle hunts a little, like a race engine on a high idle; under load the driveline and the charge still give a little either way
    if ((wobT -= dtc) <= 0) { wobT = 0.013 + 0.027 * rnd(); idleWobT = gauss(); swellT = 0.06 * gauss(); }
    swell += (swellT - swell) * kWob;
    idleWob += (idleWobT - idleWob) * kWob;
    const thr = clamp(S[L.THROTTLE], 0, 1), thrRaw = clamp(P[L.THROTTLE], 0, 1);
    const atIdle = clamp((idle + 700 - S[L.RPM]) / 700, 0, 1) * (1 - thr);
    const rpm = clamp(S[L.RPM] * (1 + (0.0014 + 0.0106 * atIdle + 0.004 * late) * idleWob), 400, 17000);
    rpmNow = rpm;
    rpmN = clamp((rpm - idle) / (rmax - idle), 0, 1);
    rpmRate += ((rpm - rpmPrev) / dtc - rpmRate) * kRpmRate; rpmPrev = rpm;
    // shift direction detection: upshift uses full ignition-cut + re-ignition BRAP; downshift fires a crisp rev-match blip!
    const teeth = engine.teeth, charge = clamp(S[L.CHARGE], 0, 1.1), gear = clamp(Math.round(P[L.GEAR]), -1, teeth.length);
    if (shiftCutT > 0) shiftCutT = Math.max(0, shiftCutT - dtc);
    const shifting = P[L.SHIFTING] > 0.5 || shiftCutT > 0;
    if (shifting) {
      if (!wasShifting) {
        shiftAge = 0;
        shiftDown = shiftEvDir < 0 || (gear > 0 && prevGear > 0 && gear < prevGear) || (thrRaw < 0.25 && rpmRate > 2500);
        if (engOn) clunk(!shiftDown && (shiftEvDir > 0 || thrRaw > 0.3));
      } else {
        shiftAge += dtc;
        if (!shiftDown && thrRaw < 0.25 && (rpmRate > 2500 || (gear > 0 && prevGear > 0 && gear < prevGear))) shiftDown = true;
      }
    }
    // throttle blip on a downshift (active rev-match during shift, or sim revs climbing off-throttle)
    let bT = 0;
    if (shiftDown && shifting) {
      const blipWin = shiftAge < 0.065 ? 1 - shiftAge * 7 : 0;
      const rateDrive = rpmRate > 1200 ? clamp(rpmRate / 28000, 0, 0.92) : 0;
      bT = Math.max(rateDrive, 0.62 * blipWin);
    } else if (thrRaw < 0.25 && rpmRate > 3200) {
      bT = clamp(rpmRate / 34000, 0, 0.72);
    }
    blip += (bT - blip) * (bT > blip ? kBlipUp : kBlip);
    const idleLoad = 0.16 * clamp((idle + 1200 - rpm) / 1200, 0, 1);
    load = Math.max(Math.pow(thr, 0.8), idleLoad, blip);
    dph = rpm / 120 * isr;
    // ignition cuts: upshift cut (never cut during downshift rev-match!), limiter, traction control
    cutAll = shifting && !shiftDown;
    limOn = P[L.LIMITER] > 0.5;
    // traction control: a later spark takes the first 15 % of the torque off, cylinders left out up to a third of the rest, and
    // for more than that the engine's own throttles close
    const held = clamp(S[L.TC], 0, 0.9);
    late += (Math.min(1, held / 0.15) - late) * kLate; skipBy = clamp((held - 0.15) / 0.85, 0, 0.3);
    load *= Math.sqrt(Math.min(1, (1 - held) / 0.595));
    clunkT += dtc; lashT += dtc;
    if (shiftDown && shifting && shiftAge < dtc * 1.5) bark = Math.max(bark, 0.85);
    if (!shifting && wasShifting) {
      if (!shiftDown && thrRaw > 0.35) { bark = 1.35; bang = Math.max(bang, 1.3 + 0.35 * rnd()); bangN = 2; }
      else if (shiftDown && rpm > 5500) { bang = Math.max(bang, 0.45 + 0.35 * rnd()); bangN = 1; }
      else if (rpm > 6500) { bang = Math.max(bang, 0.35 * rnd()); bangN = 1; }
      shiftDown = false; shiftEvDir = 0;
    }
    wasShifting = shifting;
    if (!shifting) prevGear = gear;
    bark *= kBarkDec;
    // driveline lash: the slack taken up when the throttle snaps open or shut at speed
    if (engOn && S[L.SPEED] > 4 && Math.abs(thrRaw - thrLast) > 0.35 && !shifting) lash(Math.min(1, Math.abs(thrRaw - thrLast)));
    thrLast += (thrRaw - thrLast) * kThrLast;
    // lift-off: an overrun map lights some cylinders late, the pipe crackles and pops, decaying over ~1.5 s
    thrSlow += (thrRaw - thrSlow) * kLift;
    if (!lifted && thrRaw < 0.1 && thrSlow > 0.45) { lifted = true; sinceLift = 0; }
    else if (lifted && thrRaw > 0.3) lifted = false;
    sinceLift += dtc;
    const over = thr < 0.08 && rpm > idle + 900 && !shifting && blip < 0.12 ? 1 : 0;
    const win = lifted ? Math.max(0, 1 - sinceLift / 1.6) : 0;
    overFuel = over ? 0.03 + 0.52 * win * clamp((rpm / rmax - 0.32) / 0.32, 0, 1) : 0;
    lights = over ? win * clamp((rpm / rmax - 0.3) / 0.3, 0, 1) : limOn ? 0.6 : 0;
    smoulder = 0.6 * lights / (0.036 * rpm / 120 * order.length);
    // combustion character: cycle-to-cycle scatter falls with load; pulses sharpen and lengthen with load
    cov = 0.03 + 0.11 * (1 - load) * (1 - load) + 0.05 * atIdle;
    weakP = 0.04 * atIdle + 0.01 * (1 - load);
    riseS = 0.00026 - 0.00022 * load * (0.55 + 0.45 * rpmN);
    decAng = 32 + 26 * load;
    // what the pulses add up to while every cylinder burns a full charge: the engine's torque, and the gas it blows out, are measured by it
    const fall = Math.max(0.00018, 0.55 * decAng / (6 * rpm) + 0.45 * decAng * 1.25e-5), rise = Math.min(riseS, fall * 0.45), top = Math.log(fall / rise) * fall * rise / (fall - rise);
    full = (fall - rise) / (Math.exp(-top / fall) - Math.exp(-top / rise)) * rpm / 120 * order.length;
    strength = 1 - 0.45 * (1 - charge) * thr;
    pumpA = 0.060 + 0.044 * rpmN;
    gateNz = 0.14 + 0.22 * load * rpmN + 0.22 * (1 - load);
    cGn = ks(2400 + 2600 * load * rpmN);
    egt += (0.3 + 0.7 * load * (0.35 + 0.65 * rpmN) - egt) * kEgt;
    // pipes: hot gas; lengths fixed, the speed of sound follows the exhaust temperature slowly
    const cg = 560 + 120 * egt;
    bankA.tune(engine.pipeA[0] / cg * sr, engine.pipeA[1] / (0.9 * cg) * sr);
    bankB.tune(engine.pipeB[0] / cg * sr, engine.pipeB[1] / (0.9 * cg) * sr);
    // exhaust outlet voicing: chesty low-mid body, resonant collector bark, asymmetric wave-steepening & jet roar
    const hot = load * load * strength * (0.25 + 0.75 * rpmN);
    nlA = 0.42 * hot; nlB = 0.15 * hot;
    jetG = 0.22 * hot * (0.4 + 0.6 * rpmN);
    exBarkG = 0.30 * load * (0.35 + 0.65 * rpmN);
    flowNz = 0.004 + 0.009 * rpmN + 0.007 * (1 - load) * rpmN;
    exG = vEng * 0.72 * engine.level * (0.62 + 0.38 * rpmN);
    exDir = chase + 0.22 * cock + 0.28 * nose; exMuf = 0.76 * cock + 0.42 * nose;
    exLpc = ks(cock + nose > 1e-3 ? (1050 * cock + 2100 * nose) / (cock + nose) : 2200);
    sideW = 0.32 * chase + 0.12 * interior;
    // A turbine takes some edge off the exhaust jet and steepened pressure waves. The V8's two outlets radiate their
    // 2nd-order bank pulses separately; the V6's leave side by side.
    nlA *= engine.edge; nlB *= engine.edge; jetG *= engine.jet; sideW *= engine.side;
    steadyG = 0.36 * engine.flow * rpmN * (rpmN * (1 + late) + 0.5 * late);
    // induction: carbon airbox + roof-scoop howl at wide throttle and on downshift blips; butterflies whistle off-throttle
    inAmt = Math.pow(Math.max(thr, 0.8 * blip), 1.25) * (0.28 + 0.72 * rpmN) + 0.04;
    inDec = 55 / (6 * rpm);
    inG = vEng * 0.46 * (0.20 * chase + 1.05 * cock + 0.45 * nose);
    inRoar = 0.28 * Math.pow(Math.max(thr, 0.75 * blip), 1.5) * rpmN;
    whG = vEng * 0.005 * (1 - thr) * rpmN * (0.2 + 0.8 * interior); whC = svf(2300 + 1900 * rpmN);
    const spool = clamp(S[L.TURBO_SPOOL], 0, 1);
    turboInc = (engine.whine[0] + (engine.whine[1] - engine.whine[0]) * spool * (0.4 + 0.6 * rpmN)) * isr;
    turboGain = vEng * engine.spool * spool * (0.55 + 0.45 * interior); turboC = svf(turboInc * sr);
    // the throttle shuts on a compressor still turning: the air it has pressed together is let go
    if (lifted && sinceLift < dtc * 1.5) dump = engine.breath * spool; else dump *= kDump;
    dumpG = vEng * 0.09 * dump * (0.45 + 0.55 * interior); dumpC = svf(1500 + 1300 * dump);
    // mechanical layer
    vibG = vEng * 0.62 * (cock + 0.40 * nose) * (0.45 + 0.55 * load);
    vtG = vEng * 0.036 * (0.06 * chase + 0.9 * cock + 0.3 * nose) * (0.35 + 0.65 * rpmN);
    camInc = rpm / 60 * 18 * isr; camG = vEng * 0.0038 * (0.06 * chase + 1 * cock + 0.3 * nose) * rpmN;
    // straight-cut sequential dog-box: its teeth sing with the torque they carry, which is the engine's own, pulse by pulse
    // (engineBlock), and off the throttle with the engine's drag
    const gw = (0.22 * chase + 1.0 * cock + 0.46 * nose) * engine.gears;
    const gk = gear >= 1 ? gear - 1 : 2;
    teethIn = teeth[gk]; shInc = rpm / 60 * isr; loInc = shInc * teeth[gk > 0 ? gk - 1 : 2]; hiInc = shInc * teeth[gk < teeth.length - 1 ? gk + 1 : 3];
    outInc = gear >= 1 ? rpm / 60 / P[L.RATIO] * isr : 0;
    const driveT = Math.max(thr, 0.7 * blip);
    coastT += ((cutAll ? 0 : (1 - driveT) * (0.35 + 0.65 * rpmN) * (0.11 + 0.76 * interior) * engine.coast) - coastT) * kCoast;
    trG = gear >= 1 ? vEng * gw * 0.064 * (0.25 + 0.75 * Math.sqrt(rpmN)) : 0;
    trUn = gear >= 1 ? vEng * gw * 0.008 * (0.12 + 0.88 * Math.max(driveT, coastT)) * rpmN : vEng * gw * 0.010 * rpmN;
    gbGr = gear >= 1 && !cutAll ? (0.04 + 0.14 * clamp(coastT - driveT, 0, 1)) * (0.15 + 0.85 * interior) * engine.grit : 0.02;
    fdInc = S[L.SPEED] / (TAU * 0.34) * engine.crown * isr; fdG = vEng * gw * Math.min(1, S[L.SPEED] / 55) * 0.024;
    trJit = (0.002 + 0.004 * clamp(coastT - driveT, 0, 1)) * engine.grit;
    // hybrid MGU-K / SiC inverter electric whine: rising turbine shriek on deploy, resonant harvesting howl on braking regen
    const bst = clamp(S[L.BOOST], 0, 1), reg = clamp(S[L.REGEN], 0, 1);
    const mguAct = Math.max(bst, 0.86 * reg);
    mguRegen = reg / (bst + reg + 1e-4);
    mguInc = (55 + 14.5 * S[L.SPEED]) * isr;
    pwmInc = Math.min(9200, 5600 + 850 * bst - 650 * reg + 12 * S[L.SPEED]) * isr;
    mguG = vEng * 0.068 * Math.pow(mguAct, 0.85) * (0.48 * chase + 1.0 * cock + 0.65 * nose);

    if ((++ctlN & 3) === 1) slowControl();

    // ---- rivals
    const vE = S[L.VOL_ENGINE];
    for (let r = 0; r < NR; r++) {
      const o = RIV0 + r * RS, v = rivals[r];
      const id = P[o + L.R_ID];
      if (id < 0) { v.id = -1; v.on = false; S[o] = 0; continue; }
      const fresh = id !== v.id || v.engine !== engineOf(P[o + L.R_CYLINDERS]);
      if (fresh) {
        v.id = id;
        for (i = 1; i < L.R_CUT; i++) S[o + i] = P[o + i];
        // this car's own voice: cylinder trims, pipe length, body formant, roughness
        let h = (Math.imul((v.id | 0) + 0x9e37, 0x2c1b3c6d) ^ 0x5bd1e995) | 0;
        const hr = () => { h = (Math.imul(h, 1664525) + 1013904223) | 0; return (h >>> 0) * U01; };
        for (i = 0; i < 10; i++) v.trims[i] = 1 + 0.12 * (hr() + hr() - 1) + (i & 1 ? 0.05 : -0.05) * (hr() - 0.3);
        v.pipe = Math.round(sr * (0.0029 + 0.0016 * hr())); v.fc = svf(700 + 520 * hr()); v.cov = 0.025 + 0.025 * hr();
        v.engine = engineOf(P[o + L.R_CYLINDERS]); v.cylinders = v.engine.order.length;
        v.t = hr(); v.next = v.t + 0.1 * hr(); v.ev = (hr() * v.cylinders) | 0;
      }
      for (i = 0; i < L.R_CUT; i++) if (K[o + i]) S[o + i] += (P[o + i] - S[o + i]) * K[o + i];
      glide(o + L.R_RPM);
      const g = S[o] * vE;
      if (g <= 2e-4) { v.on = false; continue; }
      // Evaluate the emission time and its derivative at audio rate.
      // The sideways component rounds the pitch sweep through a pass.
      const elapsed = Math.min(sinceParams * isr, 0.2), radius = P[o + L.R_RADIUS];
      const drift = P[o + L.R_DRIFT], speed = P[o + L.R_DDOT] / C_AIR + drift;
      const x = radius + speed * elapsed, y = P[o + L.R_CROSS] * elapsed;
      const rNow = Math.sqrt(x * x + y * elapsed);
      const slope = elapsed < 0.2 ? (speed * x + y) / Math.max(rNow, 1e-5) - drift : 0;
      const lag = P[o + L.R_DIST] / C_AIR + rNow - radius - drift * elapsed;
      const target = clamp(lag * sr, 2, RDM - 0.003 * sr);
      const gap = 1.5 / Math.max(lag * C_AIR, 2) / C_AIR * sr;
      // Woodworth's spherical head, ears 17.5 cm apart. Only the
      // seated view has a head between the ears and the passing car.
      const side = clamp(S[o + L.R_PAN] / 0.9, -1, 1);
      const itd = cock * sr * 0.0875 / C_AIR * (side + Math.asin(side));
      if (fresh || !v.on || Math.abs(target - v.del) > 0.15 * sr) {
        v.clear(); v.del = clamp(target - CB * slope, 2, RDM - 0.003 * sr); v.gap = gap; v.itd = itd;
      }
      v.on = true;
      // Smooth prediction errors over 25 ms when the next frame arrives.
      const glideRate = slope + (target - v.del - CB * slope) * isr / 0.025;
      v.dInc = clamp(clamp(glideRate, -0.55, 0.55), (2 - v.del) / CB, (RDM - 0.003 * sr - v.del) / CB);
      v.gInc = clamp((gap - v.gap) / CB, -0.05, 0.05);
      v.itdInc = (itd - v.itd) / CB;
      const re = v.engine, rIdle = re.idle, rMax = re.max;
      const rr = clamp(S[o + 1], 500, 17000), ld = Math.max(Math.pow(clamp(S[o + 2], 0, 1), 0.8), 0.16 * clamp((rIdle + 1200 - rr) / 1200, 0, 1));
      const rn = clamp((rr - rIdle) / (rMax - rIdle), 0, 1);
      v.inc = rr / 120 * isr; v.ld = ld; v.cut = P[o + L.R_CUT] > 0.5;
      const td = (32 + 26 * ld) / (6 * rr), tr = Math.min(0.00024 - 0.00017 * ld * (0.45 + 0.55 * rn), td * 0.45);
      v.pulse.kd = Math.exp(-isr / td); v.pulse.kr = Math.exp(-isr / tr);
      v.gz = 0.3 + 0.5 * ld * rn;
      const hot = ld * ld * (0.25 + 0.75 * rn);
      v.jet = 0.9 * re.jet * hot * (0.4 + 0.6 * rn);
      v.amp = 0.5 * (0.62 + 0.38 * rn);
      v.tilt = (0.35 + 0.65 * clamp(S[o + L.R_REAR], 0, 1)) * (1 - 0.35 * re.turbine);                 // behind the car: the outlet faces you
      const a = panAng(S[o + 3]);
      // Distance and pan belong at the listener, after propagation.
      v.gl = g * Math.cos(a) * 1.2; v.gr = g * Math.sin(a) * 1.2; v.gs = g * S[o + L.R_SEND];
      v.c = ks(clamp(S[o + L.R_LOWPASS], 250, sr * 0.45));
      v.wh = vFx * 0.12 * S[o + L.R_WHOOSH];
    }

    flG = S[L.FLOOR] > 1e-3 ? S[L.VOL_EFFECTS] * 0.6 * S[L.FLOOR] * (0.6 + 0.4 * S[L.INTERIOR]) : 0;
    master = S[L.VOL_MASTER] * S[L.LIVE];
  }

  // ------------------------------------------------------------------ audio rate
  // Each section renders one control block into the mix buses, with the block's gains in locals.
  const mL = new Float64Array(CB), mR = new Float64Array(CB), mS = new Float64Array(CB), mE = new Float64Array(CB), mB = new Float64Array(CB);

  function engineBlock(m) {
    let t = engT, w = wP;
    const turb = engine.turbine, turbF = engine.filter, breath = engine.breath, tc = turboC, dp = dph, ti = turboInc, tgTurbo = turboGain, i1 = loInc, i2 = hiInc;
    const xg = exG, xdi = exDir, xmu = exMuf, xlc = exLpc, swd = sideW, na = nlA, nb = nlB, jg = jetG, fnz = flowNz, bkg = exBarkG;
    const ig = inG, irr = inRoar, wg = whG, wc = whC, vg = vibG, vtg = vtG, cg = camG, ci = camInc;
    const si = shInc, osi = outInc, fdi = fdInc, tin = teethIn, ct = coastT, per = 1 / full, sg = steadyG, bx = boxG, dg = dumpG, dc = dumpC, tg = trG, tu = trUn, fdg = fdG, tj = trJit, gbg = gbGr, mi = mguInc, mgg = mguG, pwi = pwmInc, mgr = mguRegen;
    const dnn = dn;
    for (let i = 0; i < m; i++) {
      const n1 = noise(), n2 = noise(), n3 = noise();
      // ---- firing events
      let vti = 0;
      t += dp;
      if (t >= nextE) { exFire((t - nextE) / dp); vti = 0.6; }
      if (t >= nextI) vti += inFire((t - nextI) / dp);
      // ---- blowdown pulses, each carrying its own turbulent flow noise (broadband, but falling off above a few kHz)
      const pa = bankA.pulse.run(), pb = bankB.pulse.run();
      const ga = bankA.gas2.run(bankA.gas1.run(n1, cGn), cGn), gb = bankB.gas2.run(bankB.gas1.run(n2, cGn), cGn);
      const ra = bankA.run(pa * (1 + bankA.gz * ga * 2.2) + fnz * gb, n3, w), rb = bankB.run(pb * (1 + bankB.gz * gb * 2.2) + fnz * ga, n1, w);
      // what burns, against a full charge in every cylinder: the torque on the gears, and more slowly the stream of gas
      const tq = torqueLp.run((pa + pb) * per, cTorque), gas = gust.run((pa + pb) * per, cGust);
      // ---- radiation: outlet pressure, collector midrange bark, finite-amplitude hardening, jet noise
      let ex = (ra + rb) * 1.78;
      ex += honk.band(ex, cBark, 0.85) * bkg;
      steep.band(ex, cNl, 1.2);
      const nlo = steep.low, xl = nlo > 2.5 ? 2.5 : nlo < -2.5 ? -2.5 : nlo, xp = xl > 0 ? xl : 0;
      ex += na * xl * xl - nb * xl * xl * xl + jetNz.band(n2 * xp * xp, cJet, 1.3) * jg + (ga + gb) * gas * gas * sg;      // (and the noise of the steady jet, which goes on between the pulses)
      if (turb > 0) ex = (1 - turb) * ex + turb * turbine.run(ex, turbF);
      // perspective: direct outlet sound outside, muffled through the tub inside
      const exo = (ex * xdi + inside2.run(inside1.run(ex, xlc), xlc) * xmu) * xg, exs = side.run((ra - rb) * 1.78, cSideLp) * swd * xg * xdi;
      // ---- intake: suction pulses into the runner (closed valve end, open bellmouth), airbox, scoop, roar
      const ip = intake.run(), iv = -ip - 0.62 * runLp.run(runner.read(w), cRunLp);
      runner.buf[w] = iv;
      const rr = roar.band(n3 * (ip < 0 ? -ip : ip) * 3, cRoar, 1.2) * irr, wh = whistle.band(n1, wc, 0.05);
      let mono = (iv * 0.55 + airbox.band(iv, cHb, 0.45) * 0.6 + scoop.band(iv, cScoop, 0.6) * 0.5 + rr) * ig + wh * wg;
      if (tgTurbo > 1e-5) mono += tgTurbo * ((1 - breath) * turboO.sin(ti) + 0.15 * wh + (breath > 0 ? breath * 2.6 * compressor.band(n2, tc, 0.22) : 0));
      if (dg > 1e-5) mono += valveAir.band(n1, dc, 0.7) * dg;
      // ---- chassis-borne vibration: the raw firing pulses through the engine mounts and tub
      const vb = mount2.run(mount1.run(pa + pb, cVibLp), cVibLp);
      mono += (vb * 0.6 + tub.band(vb, cVib, 0.5) * 0.5) * vg;
      // ---- valvetrain clicks (two metallic resonances) and the cam drive gear train
      mono += (click1.band(vti * n2, cVt1, 0.12) + click2.band(vti * n3, cVt2, 0.1) * 0.7) * vtg + cam.sin(ci) * cg;
      // ---- straight-cut sequential gearbox: loaded & idle pairs in constant mesh through a resonant transaxle casing,
      // shaft run-out sidebands, coast-side chatter, final drive; then the hybrid MGU-K and SiC inverter whine
      const drive = tq > 0.12 ? (tq - 0.12) * 1.14 : 0, tor = 0.06 + 0.94 * (drive > ct ? drive : ct), ro = 1 + 0.18 * shaft.sin(si) + 0.16 * outShaft.sin(osi);
      const at = shaft.p * tin, tooth = at | 0, u = at - tooth, err = PITCH[tooth] + (PITCH[tooth + 1 === tin ? 0 : tooth + 1] - PITCH[tooth]) * u;
      const gp = ((u + 0.05 * err + tj * n3 * 7 + 1) * 4096) & 4095, te = (1 + 0.45 * err) * ro * tg * tor, gFund = SIN[gp];
      const gMesh = gFund + 0.52 * SIN[(gp * 2) & 4095] + 0.24 * SIN[(gp * 3) & 4095] + gbg * n2;
      const gIdle = (meshLo.sin(i1) + meshHi.sin(i2)) * tu;
      mono += gFund * te * 0.78 + casing.band(gMesh * te + gIdle, cGb, 0.55) * 1.15 + gIdle * 0.45;
      mono += (final.sin(fdi) + 0.38 * SIN[((final.p * 8192) | 0) & 4095]) * fdg * (0.16 + 0.84 * tor) * (1 + 0.3 * err);
      if (mgg > 1e-5) {
        const m1 = mgu.sin(mi), mp = (mgu.p * 4096) | 0, m2 = SIN[(mp * 2) & 4095], m3 = SIN[(mp * 3) & 4095], m4 = SIN[(mp * 4) & 4095];
        const inv = pwm.sin(pwi) * (0.28 + 0.45 * m2);
        mono += (m1 * (0.35 + 0.25 * mgr) + m2 * 0.85 + m3 * (0.62 - 0.14 * mgr) + m4 * (0.26 - 0.10 * mgr) + inv * (0.26 + 0.10 * mgr)) * mgg;
      }
      mL[i] += exo + exs + mono + dnn; mR[i] += exo - exs + mono + dnn;
      mB[i] = (exo + mono) * bx;
      mE[i] = ex * xg * 0.9 + (iv * 0.4 + rr) * ig * 0.3;
      w = (w + 1) & MM;
    }
    engT = t; wP = w;
  }

  // rolling roar, kerb, grass rumble, wind, slipstream buffeting, conifer wind bed, brakes, air brake, aero actuators
  function worldBlock(m) {
    const rc = roC, rg = roG, rgl = roGL, ro = roOut, ra = roAir, kg = keG, ki = keInc, gg = grG * grMod + gvG * 2.2, wc = wiC, wg = wiG, wrg = wiRumG, bg = buG, ac = amC, ag = amG, dnn = dn;
    const bc = brC, brg = brG, abg = abG, acg = acG, aci = acInc;
    const kOn = kg > 1e-4, gOn = gg > 1e-4, xOn = brg + abg + acg > 1e-5;
    for (let i = 0; i < m; i++) {
      const n1 = noise(), n2 = noise(), n3 = noise(), n4 = noise();
      const rol = roll.band(n1 + dnn, rc, 1.4);
      let ty = rol * rg + roll.low * rgl;
      mE[i] += rol * ro;
      if (ra > 1e-5) ty += tyreAir.band(rol, cAir, 0.07) * ra;
      if (kOn) {
        // (each tooth knocks the front wheel, and the back one after it, never twice as hard)
        const k1 = 1 - kerbO.step(ki), k2 = 1 - kerbO2.step(ki * 1.0007), a = k1 * k1, b = k2 * k2;
        if (k1 > 1 - ki) keF = 0.5 + rnd(); if (k2 > 1 - ki) keR = 0.4 + 0.8 * rnd();
        ty += kerb.run(((a * a - 0.2) * keF + (b * b - 0.2) * keR) * 0.75 * (1 + 0.6 * n2), keC) * kg;
      }
      if (gOn) ty += grass.run(n3, grC) * gg;
      if (flG > 0) ty += (floor1.band(n4, flC1, 0.7) + floor2.band(n3, flC2, 0.9) * 0.55) * flG;
      ty += rumble.run(n1, wiRumC) * wrg + buffet.run(n3, buC) * bg;
      if (xOn) {
        ty += brake.band(n4, bc, 0.9) * brg + airBr.band(n2, abC, 1.1) * abg + (actuator.sin(aci) + 0.5 * SIN[((actuator.p * 12288) | 0) & 4095]) * acg;
      }
      mL[i] += ty + windL.band(n2 + dnn, wc, 1.6) * wg + bedL.band(n3 + dnn, ac, 2) * ag;
      mR[i] += ty + windR.band(n4 + dnn, wc, 1.6) * wg + bedR.band(n1 + dnn, ac, 2) * ag;
    }
  }

  // gravel: a hail of stones on the floor and arches
  function gravelBlock(m) {
    const thr = gvThr, sc = 9 / (1 - thr), g = gvG * 0.5;
    for (let i = 0; i < m; i++) {
      const u = draw() * U, nn = noise() * 0.15, imp = u > thr ? (u - thr) * sc : 0;
      const y = (gv1.band(imp, gv1c, 0.5) + gv2.band(imp + nn, gv2c, 0.8) * 0.9) * g;
      mL[i] += y; mR[i] += y;
    }
  }

  // tyres at and past the limit: scrub growl, squeal (two detuned resonances per axle), lock-up / wheelspin
  function slipBlock(m) {
    const c0 = scC, am = scAM, gL = scGL, gR = scGR, cf = sqFC, cf2 = sqFC2, fL = sqFL, fR = sqFR, cr = sqRC, cr2 = sqRC2, rL = sqRL, rR = sqRR, kg = skG;
    for (let i = 0; i < m; i++) {
      const n1 = noise(), n2 = noise() * 0.5, n3 = noise() * 0.5, sc = scrub.band(n1 * am, c0, 0.4);
      const qf = squealF.band(n2, cf, 0.0625) + squealF2.band(n2, cf2, 0.1) * 0.3, qr = squealR.band(n3, cr, 0.0625) + squealR2.band(n3, cr2, 0.1) * 0.3;
      const sk = (skid.band(n1, sk1c, 0.2) + skid2.band(n1, sk2c, 0.25) * 0.6) * kg;
      mL[i] += sc * gL + qf * fL + qr * rL + sk; mR[i] += sc * gR + qf * fR + qr * rR + sk;
    }
  }

  // grandstand murmur and a distant public-address voice (glottal buzz through two wandering formants, no words)
  function crowdBlock(m) {
    const e0 = crE[0] * crG, e1 = crE[1] * crG, e2 = crE[2] * crG, pi = paInc, pe = paEnv, pc1 = paC1, pc2 = paC2, pg = paG;
    for (let i = 0; i < m; i++) {
      const c0 = cr0.band(noise(), cr0C, 0.66) * e0, c1 = cr1.band(noise(), cr1C, 0.66) * e1, c2 = cr2.band(noise(), cr2C, 0.66) * e2;
      const src = (1 - 2 * paO.step(pi)) * pe, pv = paLp.run(pa1.band(src, pc1, 0.25) + pa2.band(src, pc2, 0.25) * 0.6, paLpC) * pg;
      mL[i] += c0 + c1 * 0.4 + c2 + pv * 0.35; mR[i] += c0 * 0.4 + c1 + c2 + pv * 0.35;
      mS[i] += pv * 0.9 + (c0 + c1 + c2) * 0.3;
    }
  }

  // One rival: firing events with per-car trims and scatter, blowdown pulses, one pipe, body formant,
  // jet and wind noise, then the propagation delay (Doppler), air absorption, pan, distance
  function rivalBlock(v, m) {
    const { cylinders, trims, pipe, fc, cov, inc, gz, ld, cut, amp, jet, tilt, wh, gl, gr, gs, c, dInc, gInc } = v;
    const { pulse, body, road, loop, jetLp, tiltLp, air, ground, buf, line } = v;
    const { ear, itdInc } = v;
    let { t, next, ev, w, del, gap, age, itd } = v;
    for (let i = 0; i < m; i++) {
      const nn = noise();
      t += inc;
      if (t >= next) {
        const g1 = draw() * U, g2 = draw() * U;
        const bankGain = cylinders === 8 ? (ev & 1 ? 0.93 : 1.07) : 1;
        const a = (cut ? 0.08 : 0.1 + 0.9 * ld) * trims[ev] * (1 + cov * 1.7 * (g1 + g2)) * bankGain;
        pulse.d += a * 1.6; pulse.r += a * 1.6;
        if (++ev >= cylinders) ev = 0;
        next += 1 / cylinders;
      }
      const y = pulse.run() * (1 + gz * nn) - 0.55 * loop.run(buf[(w - pipe) & 1023], cLoopR);
      buf[w] = y; w = (w + 1) & 1023;
      const yl = y > 2.5 ? 2.5 : y < -2.5 ? -2.5 : y, yp = yl > 0 ? yl : 0;
      const s = (y * 0.45 + body.band(y, fc, 0.5) * 0.4 + 0.35 * yl * yl + jetLp.run(nn * yp * yp, cSideLp) * jet) * amp, tl = tiltLp.run(s, cTiltR);
      // propagation: write at the source, read at the retarded distance
      const dw = (now + i) & RDM;
      line[dw] = tl + (s - tl) * tilt + (road.band(nn, cRoad, 1.2) + 0.25 * nn) * wh;
      const at = dw + RDM + 1 - del;
      const x = air.run(0.85 * (del <= age ? tap(line, RDM, at) : 0)
        + 0.6 * ground.run(del + gap <= age ? tap(line, RDM, at - gap) : 0, cGround), c);
      const e = dw & EAR;
      ear[e] = x;
      const later = tap(ear, EAR, e + EAR + 1 - Math.abs(itd));
      mL[i] += (itd > 0 ? later : x) * gl; mR[i] += (itd < 0 ? later : x) * gr; mS[i] += x * gs;
      age++; del += dInc; gap += gInc; itd += itdInc;
    }
    if (t >= 1024) { t -= 1024; next -= 1024; }
    v.t = t; v.next = next; v.ev = ev; v.w = w; v.del = del; v.gap = gap; v.age = age; v.itd = itd;
  }
  const cLoopR = ks(3400), cGround = ks(2600), cRoad = svf(950);         // (tyres on asphalt are loudest near 1 kHz)

  // one impact / interface / bird voice
  function shotBlock(k, m) {
    let i = 0;
    if (osDelay[k] > 0) { if (osDelay[k] >= m) { osDelay[k] -= m; return; } i = osDelay[k]; osDelay[k] = 0; }
    let a = osAtk[k], env = osEnv[k], f = osF[k], p1 = osPh[k], p2 = osPh2[k], lo = osLo[k], bd = osBd[k];
    const ai = osAtkInc[k], dec = osDec[k], gl = osGl[k], a1 = osA1[k], a2 = osA2[k], r2 = osR2[k], nz = osNz[k], fc = osFc[k], q = osQ[k];
    const bg = busG[osBus[k]], gL = osGL[k] * bg, gR = osGR[k] * bg, gS = osSend[k] * bg;
    for (; i < m; i++) {
      if (a < 1) { a += ai; if (a > 1) a = 1; }
      let s = 0;
      if (a1 > 0) {
        p1 += f * isr; p1 -= p1 | 0; s = SIN[(p1 * 4096) | 0] * a1;
        if (a2 > 0) { p2 += f * r2 * isr; p2 -= p2 | 0; s += SIN[(p2 * 4096) | 0] * a2; }
        f *= gl;
      }
      if (nz > 0) {
        lo += fc * bd; bd += fc * (noise() - lo - q * bd);
        s += bd * nz;
      }
      s *= env * a; env *= dec;
      mL[i] += s * gL; mR[i] += s * gR; mS[i] += s * gS;
    }
    osAtk[k] = a; osEnv[k] = env; osF[k] = f; osPh[k] = p1; osPh2[k] = p2; osLo[k] = lo; osBd[k] = bd;
    if (env < 1e-4 && a >= 1) { osAct[k] = 0; osN--; }
  }

  // the car thrown back by what stands beside it (its posts tick in an armco's echo) and by a bridge over it
  function reflectBlock(m) {
    const pi = postInc, kL = postL, kR = postR, walls = wallL.g + wallR.g > 1e-4, faces = faceL.g + faceR.g > 1e-4, under = deck.g > 1e-4;
    for (let i = 0; i < m; i++) {
      const w = (now + i) & ERM;
      erBuf[w] = mE[i];
      let l = 0, r = 0, both = 0;
      if (walls) {
        const pL = postOL.sin(pi), pR = postOR.sin(pi * 1.07);
        l = wallL.run(w) * (1 - kL + kL * 2 * pL * pL); r = wallR.run(w) * (1 - kR + kR * 2 * pR * pR); both = wallX.run(w);
      }
      if (faces) { l += faceL.run(w); r += faceR.run(w); both += faceX.run(w); }
      if (under) both += deck.run(w);
      mL[i] += l + 0.25 * r + both * 0.7; mR[i] += r + 0.25 * l + both * 0.7;
    }
  }

  // the cabin's own room: four lines that feed each other, two to each ear
  function boxBlock(m) {
    const [b0, b1, b2, b3] = box, [n0, n1, n2, n3] = BOX, [k0, k1, k2, k3] = boxK, [f0, f1, f2, f3] = boxLp, c = cBox;
    for (let i = 0; i < m; i++) {
      const w = (now + i) & BXM, x = mB[i], y0 = f0.run(b0[(w - n0) & BXM], c), y1 = f1.run(b1[(w - n1) & BXM], c), y2 = f2.run(b2[(w - n2) & BXM], c), y3 = f3.run(b3[(w - n3) & BXM], c), h = (y0 + y1 + y2 + y3) * 0.5;
      b0[w] = x + (y0 - h) * k0; b1[w] = x + (y1 - h) * k1; b2[w] = x + (y2 - h) * k2; b3[w] = x + (y3 - h) * k3;
      mL[i] += y0 - y2; mR[i] += y1 - y3;
    }
  }

  function rainBlock(m) {
    const hc = rhC, hg = rhG, tp = rtP, tg = rtG, wc = wtC, wg = wtG, wlg = wtLG, [c0, c1, c2] = rtC, q = rtQ;
    for (let i = 0; i < m; i++) {
      const n1 = noise(), n2 = noise(), u = rnd(), hl = hissL.band(n1, hc, 1.1), hr = hissR.band(n2, hc, 1.1);
      // a drop strikes: its size a (most small, a few large) into one resonance on one side
      let hit = -1, a = 0;
      if (u < tp) {
        const u2 = rnd();
        a = (u2 < 0.08 ? 3 : 1) * (0.3 + u / tp) * tg; hit = ((u2 * 6) | 0) % 3 + (u2 * 37 % 1 < 0.5 ? 0 : 3);
      }
      // (an impulse a / c into a band rings at about a)
      const tL = dropL0.band(hit === 0 ? a / c0 : 0, c0, q) + dropL1.band(hit === 1 ? a / c1 : 0, c1, q) + dropL2.band(hit === 2 ? a / c2 : 0, c2, q);
      const tR = dropR0.band(hit === 3 ? a / c0 : 0, c0, q) + dropR1.band(hit === 4 ? a / c1 : 0, c1, q) + dropR2.band(hit === 5 ? a / c2 : 0, c2, q);
      // wet tyres: the tread's hiss, and the spray drumming low in the arches and on the floor
      const w = tread.band((n1 + n2) * 0.7, wc, 1.2) * wg + spray2.run(spray1.run(n2, wtLC), wtLC) * wlg * 3;
      mL[i] += hl * hg + tL + w; mR[i] += hr * hg + tR + w; mS[i] += (hl + hr) * hg * 0.3 + w * 0.15;
    }
  }

  // one thunder voice: low-passed noise under the swells' envelope (worked out per block), and a near strike's crack
  function thunderBlock(k, m) {
    let i = 0;
    if (tvWait[k] > 0) { tvWait[k] -= m * isr; if (tvWait[k] > 0) return; i = Math.min(m - 1, Math.max(0, (-tvWait[k] * sr) | 0)); }
    const t = tvT[k], o = k * TB;
    let target = 0;
    for (let b = 0; b < TB; b++) {
      const x = t - tbT[o + b];
      if (x > 0) target += tbA[o + b] * (1 - Math.exp(-x / 0.06)) * Math.exp(-x / tbD[o + b]);
    }
    target = Math.min(target, 1.4);
    const cab = S[L.INTERIOR] * clamp(S[L.ROOF], 0, 1);
    const g = tvG[k] * S[L.VOL_AMBIENCE] * (1 - 0.45 * cab), c = tvC[k] * (1 - 0.5 * cab), gL = tvGL[k] * g, gR = tvGR[k] * g;
    let e = tvEnv[k], p1 = tvLp1[k], p2 = tvLp2[k], p3 = tvLp3[k], cr = tvCr[k], hp = tvHp[k];
    const de = (target - e) / (m - i), crd = tvCrD[k], norm = 2.2 / Math.sqrt(c);
    for (; i < m; i++) {
      const n = noise();
      p1 += (n - p1) * c; p2 += (p1 - p2) * c; p3 += (p2 - p3) * c * 0.5;
      e += de;
      hp += (n - hp) * 0.25;
      let s = (p2 * 0.7 + p3 * 1.6) * e * norm;
      if (cr > 1e-4) { s += (n - hp) * cr * (1 - 0.6 * cab); cr *= crd; }
      mL[i] += s * gL; mR[i] += s * gR; mS[i] += s * g * 0.5;
    }
    tvEnv[k] = e; tvLp1[k] = p1; tvLp2[k] = p2; tvLp3[k] = p3; tvCr[k] = cr; tvHp[k] = hp;
    tvT[k] = t + m * isr;
    if (tvT[k] > tvDur[k] + 3 && e < 1e-3) { tvOn[k] = 0; tvN--; }
  }

  const softClip = (x) => {
    if (x > 0.855) { const u = (x - 0.855) * 10; return 0.855 + 0.065 * u / (1 + u); }
    if (x < -0.855) { const u = (-x - 0.855) * 10; return -0.855 - 0.065 * u / (1 + u); }
    return x;
  };
  // an allpass diffuser
  const diffuse = (buf, n, w, x, g) => { const z = buf[(w - n) & APM], u = x + g * z; buf[w & APM] = u; return z - g * u; };
  // reverb (diffused 4-line FDN), master low cut, bus compressor, true-peak limiter
  function outputBlock(outL, outR, i0, m) {
    let cg = cpG, le = lmEnv, lh = lmHold;
    const [L0, L1, L2, L3] = RVLEN, [g0, g1, g2, g3] = rvG, ms = master, dnn = dn, dmp = rvDamp, lg0 = lateG, rest = lateRest, hp = lateHp, cgi = (cpGT - cg) / m;
    for (let i = 0; i < m; i++) {
      const w = now + i;
      // diffusion: two allpasses, then the feedback network
      const x = diffuse(ap2, APL2, w, diffuse(ap1, APL1, w, mS[i] * rest + (mE[i] - hp * treeLp.run(mE[i], cTree)) * lg0, 0.6), 0.55);
      const d0 = damp0.run(rv0[(w - L0) & RVM], dmp), d1 = damp1.run(rv1[(w - L1) & RVM], dmp);
      const d2 = damp2.run(rv2[(w - L2) & RVM], dmp), d3 = damp3.run(rv3[(w - L3) & RVM], dmp), hs = (d0 + d1 + d2 + d3) * 0.5;
      rv0[w & RVM] = x + (d0 - hs) * g0; rv1[w & RVM] = x + (d1 - hs) * g1; rv2[w & RVM] = x + (d2 - hs) * g2; rv3[w & RVM] = x + (d3 - hs) * g3;
      let xl = sideL.cut((mL[i] + (d0 + d2) * 0.7) * ms) + dnn, xr = sideR.cut((mR[i] + (d1 + d3) * 0.7) * ms) + dnn;
      // bus compressor (gain computed per block, ramped here)
      bus.run((xl * xl + xr * xr) * 0.5, cpK);
      cg += cgi;
      xl *= cg; xr *= cg;
      // look-ahead limiter
      const pk = Math.max(sideL.peak(xl), sideR.peak(xr));
      if (pk >= le) { le = pk; lh = LA; } else if (lh > 0) lh--; else le = pk + (le - pk) * lmRel;
      const gt = le > CEIL ? CEIL / le : 1, lg = lmG.run(gt, gt < lmG.y ? lmAtt : lmRelG);
      sideL.look[w & LAM] = xl; sideR.look[w & LAM] = xr;
      outL[i0 + i] = softClip(sideL.look[(w - LA) & LAM] * lg); outR[i0 + i] = softClip(sideR.look[(w - LA) & LAM] * lg);
    }
    cpG = cg; lmEnv = le; lmHold = lh;
    // compressor gain for the next block: 2:1 above -17 dBFS RMS, at most 7 dB of reduction; slow, so that no bang or knock ducks the engine under it
    const lvl = 10 * Math.log10(bus.y + 1e-12), over = lvl + 17;
    const tgt = over > 0 ? Math.pow(10, -Math.min(7, over * 0.5) / 20) : 1;
    cpGT = cpG + (tgt - cpG) * (tgt < cpG ? cpAtt : cpRel);
  }

  function run(outL, outR, i0, m) {
    for (let i = 0; i < m; i++) { mL[i] = 0; mR[i] = 0; mS[i] = 0; mE[i] = 0; mB[i] = 0; }
    if (engOn) engineBlock(m);
    worldBlock(m);
    if (gvG > 1e-4) gravelBlock(m);
    if (slipOn) slipBlock(m);
    if (crG > 1e-5) crowdBlock(m);
    if (rnOn) rainBlock(m);
    if (tvN > 0) for (let k = 0; k < TV; k++) if (tvOn[k]) thunderBlock(k, m);
    for (const v of rivals) if (v.on) rivalBlock(v, m);
    if (osN > 0) for (let k = 0; k < NS; k++) if (osAct[k]) shotBlock(k, m);
    reflectBlock(m);
    if (boxG > 1e-3) boxBlock(m);
    outputBlock(outL, outR, i0, m);
    now = (now + m) & 0x3fffffff;                              // (2^30: a multiple of every ring's length)
  }

  return {
    setParams(p) {
      const n = Math.min(p.length, L.COUNT);
      for (let i = 0; i < n; i++) { const x = p[i]; if (x === x) P[i] = x; }
      if (sinceParams > 0) frameLen += (clamp(sinceParams, 0.004 * sr, 0.05 * sr) - frameLen) * 0.1;
      sinceParams = 0;
      if (first) { first = false; S.set(P); }          // no fade from the built-in defaults on the first frame
    },
    // one-shots: EV_UI (a = kind 1..8) · EV_IMPACT (a = strength, b = 0 wall | 1 car | 2 underbody, c = pan)
    // EV_BACKFIRE (a = strength) · EV_SHIFT (a = 1 up | 0 down) · EV_SCRAPE (a = strength, c = pan)
    // EV_THUNDER (a = distance m, b = pan, c = 1 a strike to ground): heard a / 340 s later
    event(code, a, b, c) {
      if (code === L.EV_UI) ui(a | 0);
      else if (code === L.EV_IMPACT) impact(a, b | 0, c || 0);
      else if (code === L.EV_BACKFIRE) backfire(a);
      else if (code === L.EV_SHIFT) {
        // an upshift's cut follows SHIFTING: the event supplies one only where a slow frame missed the flag
        const up = a > 0.5; shiftEvDir = up ? 1 : -1;
        if (!up) shiftCutT = 0.036; else if (!wasShifting) shiftCutT = 0.024;
        if (S[L.RUN] > 0.01) clunk(up);
      }
      else if (code === L.EV_SCRAPE) scrape(a, c || 0);
      else if (code === L.EV_THUNDER) thunder(a, b || 0, c > 0.5);
    },
    process(outL, outR, n) {
      let i0 = 0;
      while (i0 < n) {
        if (cbPos === 0) control();
        const m = Math.min(CB - cbPos, n - i0);
        run(outL, outR, i0, m);
        cbPos += m; if (cbPos >= CB) cbPos = 0;
        i0 += m;
      }
    },
  };
}

export { paramLayout, defaultParams, createKernel };
