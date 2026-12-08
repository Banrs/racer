// Alpenglow audio DSP kernel: every sound in the game is synthesised here, sample by sample.
// createKernel() references nothing but paramLayout(): audio.js embeds the source text of both functions in
// the AudioWorklet module.
//
// Each cylinder follows its engine's firing order and generates a separate
// blowdown pulse whose strength, sharpness and timing vary from cylinder to cylinder and cycle to cycle. The pulses
// run through a physical exhaust per bank (primary, collector junction, tail pipe, open end, all as travelling-wave
// delay lines, so the pipe resonances stay put while the pulse train sweeps through them), then finite-amplitude
// hardening and jet noise at the outlet. A separate intake (runner, airbox, scoop) roars at wide throttle. Gearbox,
// valvetrain, hybrid motor and chassis vibration form the mechanical layer; three listening perspectives weight it.

// Layout of the parameter vector the game posts once per frame, plus one-shot event codes.
function paramLayout() {
  return {
    RPM: 0, THROTTLE: 1, BRAKE: 2, GEAR: 3, SHIFTING: 4, TC: 5, LIMITER: 6, SPEED: 7, BOOST: 8, REGEN: 9,
    INTERIOR: 10, KERB: 11, DRAFT: 12, RUN: 13,
    ROLL: 14,                     // 5 values: grounded load share on asphalt, kerb, grass, gravel, painted run-off
    SCRUB_F: 19, SCRUB_R: 20, SQUEAL_F: 21, SQUEAL_R: 22, SQPITCH_F: 23, SQPITCH_R: 24, SKID: 25, PAN_F: 26, PAN_R: 27,
    EVENING: 28, CROWD: 29, FOREST: 30, OPEN: 31, WIND: 32,
    VOL_MASTER: 33, VOL_ENGINE: 34, VOL_EFFECTS: 35, VOL_AMBIENCE: 36,
    RPM_IDLE: 37, RPM_MAX: 38, LIVE: 39,
    NOSE: 40,                     // share of the in-car view that is the nose camera (0 bonnet / cockpit, 1 nose)
    WALL_L: 41, WALL_R: 42,       // distance from the car to the barrier on each side (m)
    REFL_L: 43, REFL_R: 44,       // acoustic reflectivity of that barrier 0..1
    POSTS_L: 45, POSTS_R: 46,     // 1 where the barrier is armco on posts (a ticking reflection at speed)
    AIRBRAKE: 47, AERO_MOVE: 48,  // air-brake deployment 0..1, wing actuator speed 0..1
    CYLINDERS: 49, TURBO_SPOOL: 50,
    RIVALS: 51, RIVAL_STRIDE: 13, RIVAL_COUNT: 10,
    R_GAIN: 0, R_RPM: 1, R_THROTTLE: 2, R_PAN: 3, R_DIST: 4, R_DDOT: 5, R_LOWPASS: 6, R_SEND: 7, R_WHOOSH: 8,
    R_REAR: 9, R_CUT: 10, R_CYLINDERS: 11, R_ID: 12,
    RAIN: 181,                    // rain falling, as a share of 10 mm/h (a storm's downpour: 2 to 3)
    WET: 182,                     // water on the track 0..1
    ROOF: 183,                    // 1 when the in-car view is behind a closed cockpit's glass, 0 an open cockpit
    COUNT: 184,
    EV_UI: 1, EV_IMPACT: 2, EV_BACKFIRE: 3, EV_SHIFT: 4, EV_SCRAPE: 5, EV_THUNDER: 6,
  };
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
  let seed = 0x2f6e2b1;
  const rnd = () => { seed = (Math.imul(seed, 1664525) + 1013904223) | 0; return (seed >>> 0) * U01; };
  const gauss = () => (rnd() + rnd() + rnd() - 1.5) * 2;                      // unit variance, bounded at +-3

  // ------------------------------------------------------------------ parameters and their smoothing
  const RIV0 = L.RIVALS, RS = L.RIVAL_STRIDE, NR = L.RIVAL_COUNT, ROLL = L.ROLL;
  const P = new Float32Array(L.COUNT), S = new Float64Array(L.COUNT), K = new Float64Array(L.COUNT);
  P[L.RPM] = 3000; P[L.RPM_IDLE] = 3000; P[L.RPM_MAX] = 15000; P[L.LIVE] = 1; P[L.OPEN] = 1;
  P[L.VOL_MASTER] = 0.8; P[L.VOL_ENGINE] = 1; P[L.VOL_EFFECTS] = 1; P[L.VOL_AMBIENCE] = 1;
  P[L.SQPITCH_F] = 1; P[L.SQPITCH_R] = 1; P[L.WALL_L] = 60; P[L.WALL_R] = 60;
  K.fill(kc(0.04));
  K[L.RPM] = kc(0.010); K[L.THROTTLE] = kc(0.012); K[L.SPEED] = kc(0.06); K[L.INTERIOR] = K[L.NOSE] = kc(0.12);
  K[L.EVENING] = K[L.CROWD] = K[L.FOREST] = K[L.OPEN] = kc(0.35);
  K[L.VOL_MASTER] = K[L.VOL_ENGINE] = K[L.VOL_EFFECTS] = K[L.VOL_AMBIENCE] = kc(0.08);
  K[L.LIVE] = kc(0.045); K[L.RUN] = kc(0.12); K[L.RPM_IDLE] = K[L.RPM_MAX] = 1;
  K[L.TURBO_SPOOL] = kc(0.035);
  K[L.WALL_L] = K[L.WALL_R] = kc(0.05); K[L.REFL_L] = K[L.REFL_R] = K[L.POSTS_L] = K[L.POSTS_R] = kc(0.1);
  K[L.RAIN] = K[L.WET] = kc(0.6); K[L.ROOF] = kc(0.12);
  const rId = new Float64Array(NR).fill(-1);
  for (let v = 0; v < NR; v++) {
    const o = RIV0 + v * RS;
    P[o + L.R_RPM] = 5000; P[o + L.R_LOWPASS] = 8000; P[o + L.R_ID] = -1; P[o + L.R_DIST] = 50;
    K[o + L.R_GAIN] = kc(0.06); K[o + L.R_RPM] = kc(0.025); K[o + L.R_THROTTLE] = kc(0.02); K[o + L.R_PAN] = kc(0.05);
    K[o + L.R_LOWPASS] = kc(0.08); K[o + L.R_SEND] = kc(0.1); K[o + L.R_WHOOSH] = kc(0.1); K[o + L.R_REAR] = kc(0.1);
    K[o + L.R_CUT] = 1; K[o + L.R_DIST] = 1; K[o + L.R_DDOT] = 1;
  }
  S.set(P);
  let sinceParams = 0, ctlN = 0;                       // samples since the last parameter frame (for extrapolating distances)

  // ------------------------------------------------------------------ player engine: 72-degree V10, one exhaust per bank
  // Firing order 1-6-5-10-2-7-3-8-4-9 (bank A = cylinders 1..5, bank B = 6..10): one firing every 72 deg of crank,
  // banks alternating, so each bank pulses 2.5 times per revolution and the pair 5 times. The banks' pipes differ a
  // little and every cylinder has its own small trims, which is where the V10's half orders (2.5, 7.5 ...) come from.
  const ORDER = new Int32Array([0, 5, 4, 9, 1, 6, 2, 7, 3, 8]);
  // Flat-plane V8, with cylinders 1–4 on one bank and 5–8 on the other.
  // Order 1-5-3-7-4-8-2-6: 90 crank degrees per event, 180 per bank.
  const V8_ORDER = new Int32Array([0, 4, 2, 6, 3, 7, 1, 5]);
  const CYL_AMP = new Float64Array([1.0, 0.955, 1.045, 0.975, 1.03, 0.965, 1.05, 0.94, 1.02, 0.99]);
  const CYL_ANG = new Float64Array([0, 0.0007, -0.0005, 0.0004, -0.0008, 0.0006, -0.0003, 0.0008, -0.0006, 0.0002]);
  const CYL_DEC = new Float64Array([1.0, 1.06, 0.95, 1.03, 0.97, 1.05, 0.96, 1.04, 0.98, 1.02]);
  const TIN = new Float64Array([13, 15, 17, 19, 21, 23]);
  const GEARS = new Float64Array([5.577, 4.183, 3.264, 2.58, 2.015, 1.70]);    // gearbox ratios (matches sim/params.js)
  const V8_TIN = new Float64Array([13, 15, 17, 19, 21, 23, 25, 27]);
  const V8_GEARS = new Float64Array([4.48, 3.43, 2.72, 2.25, 1.93, 1.70, 1.51, 1.30]); // matches F1_2030
  const v8ExhaustFilter = ks(4800);
  let v8Exhaust = 0;
  let order = ORDER, fireInterval = 0.1, turboPhase = 0, turboInc = 0, turboGain = 0;
  let engT = 0, dph = 0, rpmN = 0, rpmNow = 3000, load = 0.2, engOn = false;
  let evI = 0, evCyc = 0, nextE = 0.0001, inI = 0, inCyc = 0, nextI = 0.43;
  // combustion state, set at control rate, read by the firing events
  let cov = 0.05, riseS = 0.0002, decAng = 40, pumpA = 0.1, cutAll = false, cutRand = 0, limOn = false, limCyc = 0;
  let win01 = 0, overFuel = 0, pPopCut = 0, pPopOver = 0, weakP = 0, bark = 0, bang = 0, bangN = 0, gateNz = 0.3, inAmt = 0, inDec = 0.002;
  let rpmPrev = 3000, rpmRate = 0, blip = 0, idleWob = 0, idleWobT = 0, wobT = 0;
  const EVO = new Float64Array(8);                             // the last firing event: bank, injections, shape, pop
  // exhaust pipes (travelling waves): primary forward / backward, collector + tail forward / backward, per bank
  const MP = pow2(Math.ceil(sr * 0.0045) + 4), MM = MP - 1;
  const pfA = new Float32Array(MP), pbA = new Float32Array(MP), cfA = new Float32Array(MP), cbA = new Float32Array(MP);
  const pfB = new Float32Array(MP), pbB = new Float32Array(MP), cfB = new Float32Array(MP), cbB = new Float32Array(MP);
  const runB = new Float32Array(MP);                           // intake runner (round trip)
  let wP = 0, egt = 0.4;
  const dly = new Float64Array(10);                            // integer / fraction pairs: primary A, tail A, primary B, tail B, runner
  // pipe state
  let xdA = 0, xrA = 0, kdA = 0.9, krA = 0.5, gzA = 0, xdB = 0, xrB = 0, kdB = 0.9, krB = 0.5, gzB = 0;
  let lvA = 0, lvB = 0, loA = 0, loB = 0, hpA = 0, hpB = 0;
  let ppA = -1, paA = 0, pdA = 0, prA = 0, pnA = 0, ppB = -1, paB = 0, pdB = 0, prB = 0, pnB = 0;
  let gnA = 0, gnB = 0, gnA2 = 0, gnB2 = 0, pzA = 0, pzB = 0, nlLo = 0, nlBd = 0, jtLo = 0, jtBd = 0, bkLo = 0, bkBd = 0, exLp1 = 0, exLp2 = 0, sdLp = 0;
  let xid = 0, xir = 0, kid = 0.9, kir = 0.6, rnLp = 0, hbLo = 0, hbBd = 0, scLo2 = 0, scBd2 = 0, roLo2 = 0, roBd2 = 0, whLo = 0, whBd = 0;
  let vbA = 0, vbB = 0, vbLo = 0, vbBd = 0, vtL1 = 0, vtB1 = 0, vtL2 = 0, vtB2 = 0, vtImp = 0;
  let gbLo = 0, gbBd = 0;
  const rV = 0.8, kJ = -0.62, rO = 0.93, cV = ks(5200), cOpen = ks(1700), cHp = ks(82), cNl = svf(5400), cJet = svf(3300), cBark = svf(1080), cGb = svf(2450);
  const cHb = svf(135), cScoop = svf(560), cRoar = svf(1500), cVib = svf(68), cVt1 = svf(5200), cVt2 = svf(7700);
  const cPopNz = ks(2300), cSideLp = ks(5300), cRunLp = ks(4570), cVibLp = ks(233);
  const kPopR = Math.exp(-isr / 0.00006), kPopD = Math.exp(-isr / 0.0045), kPopN = Math.exp(-isr / 0.036);
  // control-rate engine voicing
  let cGn = 0.3, exG = 0, exDir = 1, exMuf = 0, exLpc = 0.5, sideW = 0.3, nlA = 0, nlB = 0, jetG = 0, flowNz = 0, exBarkG = 0;
  let inG = 0, whG = 0, whC = 0.3, vibG = 0, vtG = 0, camG = 0, camInc = 0, camPh = 0, inRoar = 0;
  let shInc = 0, shPh = 0, outInc = 0, outPh = 0, fdInc = 0, fdPh = 0, trG = 0, trUn = 0, fdG = 0, trJit = 0, gbGr = 0.05;
  const gPh = new Float64Array(3), gInc = new Float64Array(3);
  let mguInc = 0, mguG = 0, mguPh = 0, pwmPh = 0, pwmInc = 0, mguRegen = 0;
  let wasShifting = false, prevGear = 1, shiftDown = false, shiftEvDir = 0, shiftAge = 0, shiftCutT = 0;
  let clunkT = 1, thrSlow = 0, lifted = false, sinceLift = 9, lashT = 1, thrLast = 0;
  const kLift = kc(0.09), kEgt = kc(4), kBlip = kc(0.032), kBlipUp = kc(0.00063), kWob = kc(0.013), kRpmRate = kc(0.0041);
  const kBarkDec = Math.exp(-CB * isr / 0.0048), kThrLast = kc(0.00096);
  const kGrMod = kc4(0.032), kJit = kc4(0.043), kScAM = kc4(0.021), kWiT = kc4(0.265), kBuMod = kc4(0.028), kCrE = kc4(0.221), kPaEnv = kc4(0.075);

  // ------------------------------------------------------------------ tyres, wind, brakes, aero
  let roC = 0.1, roG = 0, roGL = 0, roLo = 0, roBd = 0;
  let keG = 0, keInc = 0, kePh = 0, keLp = 0;
  const keC = ks(520);
  let grG = 0, grLp = 0, grMod = 1, grModT = 1, grT = 0;
  const grC = ks(130);
  let gvG = 0, gvThr = 1, gv1lo = 0, gv1bd = 0, gv2lo = 0, gv2bd = 0;
  const gv1c = svf(2400), gv2c = svf(650);
  let slipOn = false, scC = 0.1, scGL = 0, scGR = 0, scLo = 0, scBd = 0, scAM = 1, scAMT = 1;
  let sqFC = 0.1, sqFC2 = 0.2, sqFL = 0, sqFR = 0, sqRC = 0.1, sqRC2 = 0.2, sqRL = 0, sqRR = 0;
  let sfLo = 0, sfBd = 0, sf2Lo = 0, sf2Bd = 0, srLo = 0, srBd = 0, sr2Lo = 0, sr2Bd = 0;
  let jitF = 0, jitFT = 0, jitR = 0, jitRT = 0, jitT = 0;
  let skG = 0, sk1lo = 0, sk1bd = 0, sk2lo = 0, sk2bd = 0;
  const sk1c = svf(430), sk2c = svf(790);
  let wiC = 0.1, wiG = 0, wiLoL = 0, wiBdL = 0, wiLoR = 0, wiBdR = 0, wiT = 0.5, wiTT = 0.5, wiTimer = 0, wiRum = 0, wiRumG = 0;
  const wiRumC = ks(140);
  let buG = 0, buLp = 0, buMod = 0.5, buModT = 0.5, buT = 0;
  const buC = ks(105);
  let brG = 0, brC = 0.2, brLo = 0, brBd = 0, abG = 0, abLo = 0, abBd = 0, acG = 0, acPh = 0, acInc = 0;
  const abC = svf(320);

  // ------------------------------------------------------------------ rain and thunder
  // The rain around the listener: a hiss of drops on the ground and the trees (a band of noise), and drops striking
  // what is close (the car's glass and roof from the cabin, the helmet, the camera's housing): a Poisson train of
  // impulses, each ringing one of a few resonances of what it hit (a glass or carbon panel's lower modes in a cabin,
  // small hard surfaces' high ones outside), panned left or right. The cabin hears the rain's hiss through its shell.
  // Wet tyres hiss as the tread throws the water out, and the spray drums on the floor and in the wheel arches.
  let rnOn = false, rhC = 0.3, rhQ = 1, rhG = 0, rhLoL = 0, rhBdL = 0, rhLoR = 0, rhBdR = 0, rtP = 0, rtG = 0;
  const rtC = new Float64Array(3), rtQ = new Float64Array(3), rtLo = new Float64Array(6), rtBd = new Float64Array(6);
  const RAIN_CAB = [480, 1150, 2500], RAIN_OUT = [2100, 4100, 6900];      // Hz: what the drops ring
  let wtG = 0, wtC = 0.3, wtLo = 0, wtBd = 0, wtLG = 0, wtLp = 0, wtLp2 = 0;
  const wtLC = ks(320);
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
  let amC = 0.1, amG = 0, amLoL = 0, amBdL = 0, amLoR = 0, amBdR = 0, gustPh = 0;
  let crG = 0, crTimer = 0, paG = 0, paPh = 0, paInc = 0, paEnv = 0, paEnvT = 0, paTimer = 0, paW0 = 0, paW1 = 0.5, paW2 = 0.5, paLp = 0;
  let paC1 = 0.1, paC2 = 0.2, pa1lo = 0, pa1bd = 0, pa2lo = 0, pa2bd = 0;
  const crE = new Float64Array(3), crT = new Float64Array(3), crLo = new Float64Array(3), crBd = new Float64Array(3);
  const crC = [svf(380), svf(900), svf(1900)];
  const paLpC = ks(2200);
  let birdT = 2.5, crickT = 1.2;

  // ------------------------------------------------------------------ rival engine voices
  // Each voice has its own phase, cylinder trims, pipe length and formant, radiated into a
  // propagation delay line: the read point sits at the retarded distance, so Doppler, including the shift of the pipe
  // resonances and of the car's wind noise, comes out of the geometry. Then air absorption, distance, direction.
  const RDM = pow2(Math.ceil(sr * 0.95)) - 1;
  const rT = new Float64Array(NR), rW = new Int32Array(NR), rD = new Int32Array(NR), rOn = new Uint8Array(NR), rNx = new Float64Array(NR), rEv = new Int32Array(NR);
  const rXd = new Float64Array(NR), rXr = new Float64Array(NR), rKd = new Float64Array(NR), rKr = new Float64Array(NR), rGz = new Float64Array(NR);
  const rLp = new Float64Array(NR), rLo = new Float64Array(NR), rBd = new Float64Array(NR), rDl = new Float64Array(NR), rTl = new Float64Array(NR), rWl = new Float64Array(NR);
  const rInc = new Float64Array(NR), rLd = new Float64Array(NR), rAmp = new Float64Array(NR), rJet = new Float64Array(NR), rTilt = new Float64Array(NR);
  const rGL = new Float64Array(NR), rGR = new Float64Array(NR), rGS = new Float64Array(NR), rC = new Float64Array(NR), rWh = new Float64Array(NR);
  const rDel = new Float64Array(NR), rDInc = new Float64Array(NR), rFc = new Float64Array(NR), rCyl = new Float64Array(NR * 10), rCov = new Float64Array(NR), rCut = new Uint8Array(NR);
  const rBuf = [], rDB = [];
  let rDW = 0;
  for (let v = 0; v < NR; v++) { rBuf.push(new Float32Array(1024)); rDB.push(new Float32Array(RDM + 1)); rD[v] = Math.round(sr * 0.0036); rFc[v] = svf(900); rT[v] = v * 0.037; rNx[v] = rT[v] + 0.1; }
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
    } else {                                              // underbody strike: plank on asphalt, chassis thud
      nzShot(0, 0.32 * q, 4200, 1.0, 0.002, 0.08, pan, 0.25);
      nzShot(0, 0.2 * q, 1300, 1.6, 0.002, 0.06, pan, 0.2);
      shot(0, 48, 0.7, 0.45 * q, 1.6, 0.12 * q, 0, 1000, 1, 0.002, 0.09, 0, 0.15, 0);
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

  // ------------------------------------------------------------------ space: barrier reflections, valley, reverb
  const ERM = pow2(Math.ceil(sr * 0.42)) - 1, erBuf = new Float32Array(ERM + 1);
  let erW = 0, erGL = 0, erGR = 0, erGX = 0, erLpL = 0, erLpR = 0, erLpX = 0;
  let postPhL = 0, postPhR = 0, postInc = 0, postL = 0, postR = 0, erOn = false;
  const erD = new Float64Array([sr * 0.3, sr * 0.3, sr * 0.4]), erI = new Float64Array(3);
  const erF = new Float64Array(3), erT = new Float64Array(3).fill(1);   // per tap: fade now / target (a jump fades out, snaps, fades in)
  const erC = ks(4200), kErFade = 1 - Math.exp(-isr / 0.0026), erJump = sr * 0.005;
  const VAM = pow2(Math.ceil(sr * 0.72)) - 1, vaBuf = new Float32Array(VAM + 1), vaD1 = Math.round(sr * 0.43), vaD2 = Math.round(sr * 0.69);
  let vaW = 0, vaG = 0, vaLp = 0;
  const vaC = ks(900);
  const RVLEN = [1123, 1447, 1789, 2203].map((n) => Math.round(n * sr / 48000));
  const RVM = pow2(RVLEN[3] + 2) - 1;
  const rv0 = new Float32Array(RVM + 1), rv1 = new Float32Array(RVM + 1), rv2 = new Float32Array(RVM + 1), rv3 = new Float32Array(RVM + 1);
  const APL1 = Math.round(sr * 0.0047), APL2 = Math.round(sr * 0.0113), APM = pow2(APL2 + 2) - 1;
  const ap1 = new Float32Array(APM + 1), ap2 = new Float32Array(APM + 1);
  const rvG = new Float64Array(4);
  let rvW = 0, apW = 0, rvD0 = 0, rvD1 = 0, rvD2 = 0, rvD3 = 0, sendEng = 0.1, rvDamp = ks(4200), rvOut = 0.7;
  // ------------------------------------------------------------------ master: low cut, bus compressor, look-ahead true-peak limiter
  let master = 1, h1L = 0, h1Lx = 0, h2L = 0, h2Lx = 0, h1R = 0, h1Rx = 0, h2R = 0, h2Rx = 0, dn = 1e-18, cbPos = 0, first = true;
  const hpK = Math.exp(-TAU * 24 * isr);
  let cpEnv = 0, cpG = 1, cpGT = 1;
  const cpK = 1 - Math.exp(-isr / 0.05), cpAtt = kc(0.012), cpRel = kc(0.25);
  const LA = Math.max(8, Math.round(sr * 0.0012)), LAM = pow2(LA + 4) - 1, laL = new Float32Array(LAM + 1), laR = new Float32Array(LAM + 1);
  let laW = 0, lmEnv = 0, lmHold = 0, lmG = 1, tp1L = 0, tp2L = 0, tp3L = 0, tp1R = 0, tp2R = 0, tp3R = 0;
  const CEIL = 0.84, lmAtt = 1 - Math.exp(-isr / (LA * isr * 0.22)), lmRel = Math.exp(-isr / 0.12), lmRelG = 1 - Math.exp(-isr / 0.052);

  // ------------------------------------------------------------------ firing events
  // One exhaust event: decides whether the cylinder burns, how hard and how sharp, its timing scatter, and whether
  // unburnt charge lights in the pipe. frac = how many samples ago the event fell (sub-sample exact pulse timing).
  // difference of two exponentials, rise and decay, normalised to unit peak
  function setPulse(a, td, tr, frac) {
    const kd = Math.exp(-isr / td), kr = Math.exp(-isr / tr);
    const tp = Math.log(td / tr) * td * tr / (td - tr), amp = a / (Math.exp(-tp / td) - Math.exp(-tp / tr));
    EVO[1] = amp * Math.pow(kd, frac); EVO[2] = amp * Math.pow(kr, frac); EVO[3] = kd; EVO[4] = kr;
  }
  function exFire(frac) {
    const c = order[evI], b = evI & 1;
    let a, rise = riseS, dec = decAng, gz = gateNz, popA = 0, burn = true;
    const q = rnd(), cyc = evCyc;
    if (cutAll) burn = false;
    else if (limOn && (limCyc % 5) >= 2) burn = false;            // hard-cut limiter: 2 cycles fire, 3 cut
    else if (q < cutRand) burn = false;                             // traction control drops cylinders
    if (overFuel > 0) burn = burn && rnd() < overFuel;              // overrun: only some cylinders get the retarded spark
    if (burn) {
      const ld = overFuel > 0 && load < 0.12 ? 0.04 + 0.22 * rnd() * (0.4 + win01) : load;
      a = (0.1 + 0.9 * ld) * CYL_AMP[c] * (1 + cov * gauss());
      if (weakP > 0 && rnd() < weakP) a *= 0.35 + 0.3 * rnd();       // slow burn at idle: the lumpy cycles
      a *= 1 + 0.36 * bark;
      rise *= 1 + 0.25 * cov * gauss();
      dec *= CYL_DEC[c] * (1 + 0.5 * cov * gauss());
    } else {
      a = pumpA * CYL_AMP[c] * (1 + 0.15 * gauss());                // no combustion: a soft pumping pulse
      rise *= 4; dec *= 1.3; gz *= 1.2;
      if (rnd() < pPopCut) popA = 0.25 + 0.5 * rnd();
    }
    if (overFuel > 0 && rnd() < pPopOver) popA = Math.max(popA, 0.15 + 0.6 * rnd() * rnd());
    if (bang > 0) { popA = Math.max(popA, bang); if (--bangN <= 0) bang = 0; else bang *= 0.88; }
    const td = Math.max(0.00018, 0.55 * dec / (6 * Math.max(rpmNow, 500)) + 0.45 * dec * 1.25e-5), tr = Math.min(rise, td * 0.45);
    EVO[0] = b; setPulse(a, td, tr, frac); EVO[5] = gz;
    EVO[6] = popA > 0 ? (sr * (popA > 0.85 ? 0.0002 + 0.0012 * rnd() : 0.0005 + 0.004 * rnd())) | 0 : -1; EVO[7] = popA;
    // Even crank spacing, fixed per-cylinder phasing and combustion timing scatter.
    if (++evI === order.length) { evI = 0; evCyc = cyc + 1; limCyc++; }
    nextE = evCyc + evI * fireInterval + CYL_ANG[order[evI]] + cov * 0.012 * gauss() * (1 - 0.6 * rpmN);
  }
  // One intake event (that cylinder's induction stroke): suction pulse into the runner, plus a valve-closing click
  function inFire(frac) {
    const c = order[inI];
    const a = inAmt * CYL_AMP[(c + 3) % order.length] * (1 + 0.6 * cov * gauss());
    const td = Math.max(0.0003, inDec * CYL_DEC[c]);
    setPulse(a, td, td * 0.3, frac);
    EVO[5] = (0.6 + 0.8 * rnd()) * (c & 1 ? 1 : 0.8);
    if (++inI === order.length) { inI = 0; inCyc += 1; }
    nextI = inCyc + 0.43 + inI * fireInterval + CYL_ANG[order[inI]];
  }

  // slowly varying voices: tyres, wind, brakes, aero, ambience and the space, every fourth control block
  function slowControl() {
    let i;
    const dtc = 4 * CB * isr;
    const interior = S[L.INTERIOR], nose = S[L.NOSE] * interior, cock = interior - nose, chase = 1 - interior;
    const vFx = S[L.VOL_EFFECTS], vAmb = S[L.VOL_AMBIENCE];
    // ---- tyres
    const v = S[L.SPEED], vr = Math.min(1, v / 70), tyreW = chase + 0.85 * cock + 1.3 * nose;
    const hard = S[ROLL] + 0.8 * S[ROLL + 1] + 1.25 * S[ROLL + 4];
    roC = svf((330 + 9 * v) * (1 + 0.6 * S[ROLL + 4] / (hard + 0.05)));
    roG = vFx * 0.28 * Math.pow(vr, 1.3) * hard * tyreW; roGL = roG * (0.5 + 0.5 * cock);
    keG = vFx * 0.55 * S[L.KERB] * (0.8 + 0.4 * interior); keInc = Math.max(4, v / 0.75) * isr;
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
    const va = S[L.WIND], windW = 0.7 * chase + cock + 1.2 * nose;
    if ((wiTimer -= dtc) <= 0) { wiTimer = 0.533 + 1.333 * rnd(); wiTT = rnd(); }
    wiT += (wiTT - wiT) * kWiT;
    wiC = svf(220 + 7 * va + 80 * wiT);
    wiG = vFx * 0.75 * Math.min(1.4, va * va / 8100) * windW * (0.75 + 0.25 * wiT); wiRumG = wiG * 2.2;
    const dr = clamp((S[L.DRAFT] - 0.3) / 0.5, 0, 1);
    if ((buT -= dtc) <= 0) { buT = 0.133 + 0.24 * rnd(); buModT = rnd(); }
    buMod += (buModT - buMod) * kBuMod;
    buG = vFx * 3.2 * dr * Math.min(1, v / 50) * (0.3 + 0.7 * buMod);

    // ---- rain, wet tyres
    const rain = clamp(S[L.RAIN], 0, 4), wet = clamp(S[L.WET], 0, 1), cab = interior * clamp(S[L.ROOF], 0, 1), helm = interior - cab;
    rnOn = rain > 0.01 || wet * v > 0.3;
    rhG = vAmb * 0.05 * Math.sqrt(rain) * (chase + 0.45 * helm + 0.22 * cab);
    rhC = svf(3600 - 2500 * cab); rhQ = 1.1;
    // drops striking near: from a cabin, on the windscreen and the roof (more of them at speed: the glass sweeps the
    // air's drops up), elsewhere the lens housing or the helmet
    rtP = Math.min(0.45, rain * (cab * 700 * (1 + v / 22) + helm * 500 * (1 + v / 30) + chase * 900) * isr);
    rtG = vFx * (0.1 * cab + 0.035 * helm + 0.022 * chase) / Math.sqrt(1 + rtP * sr / 1500);
    const fr = cab > 0.5 ? RAIN_CAB : RAIN_OUT, qq = cab > 0.5 ? 0.16 : 0.32;
    for (i = 0; i < 3; i++) { rtC[i] = svf(fr[i] * (0.97 + 0.06 * rnd())); rtQ[i] = qq; }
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
      const lvl = vAmb * 0.02 * clamp((ev - 0.45) / 0.35, 0, 1) * (0.4 + 0.6 * S[L.OPEN]);
      if (lvl > 1e-5) {
        const f0 = 4300 + 500 * rnd(), pan = rnd() * 1.8 - 0.9, n = 3 + (rnd() * 3) | 0;
        for (i = 0; i < n; i++) shot(i * 0.026, f0, 1, lvl, 1.5, lvl * 0.2, 0, 1000, 1, 0.002, 0.007, pan, 0.4, 1);
      }
    }

    // ---- space: reflections of the car off the barriers alongside, the stands, the valley; the reverb tail
    const forest = S[L.FOREST], open = S[L.OPEN], refW = 1 - 0.55 * interior;
    const wl = clamp(S[L.WALL_L], 0.5, 60), wr = clamp(S[L.WALL_R], 0.5, 60);
    // the image of the car in each barrier, heard from where the listener sits (about 6 m behind it in the chase view)
    const off = 6.4 * chase + 1.5 * cock + 4.5 * nose, pL = Math.hypot(2 * wl, off), pR = Math.hypot(2 * wr, off), pX = Math.hypot(2 * (wl + wr), off);
    const gl = clamp(S[L.REFL_L], 0, 1) * off / pL * clamp((60 - wl) / 20, 0, 1) * refW;
    const gr = clamp(S[L.REFL_R], 0, 1) * off / pR * clamp((60 - wr) / 20, 0, 1) * refW;
    const tD = [(pL - off) / C_AIR * sr + 2, (pR - off) / C_AIR * sr + 2, Math.min((pX - off) / C_AIR * sr + 2, ERM - 4)];
    for (i = 0; i < 3; i++) {
      if (Math.abs(tD[i] - erD[i]) > erJump) { erI[i] = 0; if (erF[i] < 0.02) { erD[i] = tD[i]; erT[i] = 1; } else erT[i] = 0; }
      else { erI[i] = clamp((tD[i] - erD[i]) / (4 * CB), -0.3, 0.3); erT[i] = 1; }
    }
    erGL = gl; erGR = gr; erGX = gl * gr * 0.9;
    erOn = gl + gr > 1e-4;
    postInc = v / 2.0 * isr; postL = 0.45 * clamp(S[L.POSTS_L], 0, 1); postR = 0.45 * clamp(S[L.POSTS_R], 0, 1);
    vaG = 0.12 * open * (1 - 0.6 * forest);
    const rt = clamp(0.35 + 0.55 * forest + 0.8 * crowd - 0.15 * open, 0.3, 1.6);
    for (i = 0; i < 4; i++) rvG[i] = Math.pow(10, -3 * RVLEN[i] * isr / rt);
    rvDamp = ks(6500 - 3300 * forest);
    rvOut = 0.6 + 0.4 * forest;
    sendEng = (0.04 + 0.22 * forest + 0.14 * crowd) * (1 - 0.45 * open);
  }

  // ------------------------------------------------------------------ control rate (every CB samples)
  function setDelay(k, samples) { const d = Math.max(1, Math.min(MM - 2, samples)), di = Math.floor(d); dly[k] = di; dly[k + 1] = d - di; }
  function control() {
    let i;
    for (i = 0; i < RIV0; i++) S[i] += (P[i] - S[i]) * K[i];
    const dtc = CB * isr;
    sinceParams += CB;
    if (engT > 4096) { engT -= 4096; nextE -= 4096; nextI -= 4096; evCyc -= 4096; inCyc -= 4096; }
    dn = -dn;
    const interior = S[L.INTERIOR], nose = S[L.NOSE] * interior, cock = interior - nose, chase = 1 - interior;
    const vEng = S[L.VOL_ENGINE] * S[L.RUN], vFx = S[L.VOL_EFFECTS], vAmb = S[L.VOL_AMBIENCE];
    busG[0] = vFx; busG[1] = vAmb; busG[2] = 1;
    engOn = vEng > 1e-4;
    const v8 = P[L.CYLINDERS] === 8;
    const firing = v8 ? V8_ORDER : ORDER;
    if (firing !== order) {
      order = firing; fireInterval = 1 / order.length;
      evI = inI = 0; evCyc = inCyc = engT; nextE = engT; nextI = engT + 0.43;
      v8Exhaust = 0;
    }
    const idle = S[L.RPM_IDLE], rmax = Math.max(idle + 1000, S[L.RPM_MAX]);
    // idle hunts a little, like a race engine on a high idle
    if ((wobT -= dtc) <= 0) { wobT = 0.013 + 0.027 * rnd(); idleWobT = gauss(); }
    idleWob += (idleWobT - idleWob) * kWob;
    const thr = clamp(S[L.THROTTLE], 0, 1), thrRaw = clamp(P[L.THROTTLE], 0, 1);
    const atIdle = clamp((idle + 700 - S[L.RPM]) / 700, 0, 1) * (1 - thr);
    const rpm = clamp(S[L.RPM] * (1 + 0.012 * idleWob * atIdle), 400, 17000);
    rpmNow = rpm;
    rpmN = clamp((rpm - idle) / (rmax - idle), 0, 1);
    rpmRate += ((rpm - rpmPrev) / dtc - rpmRate) * kRpmRate; rpmPrev = rpm;
    // shift direction detection: upshift uses full ignition-cut + re-ignition BRAP; downshift fires a crisp rev-match blip!
    const gears = v8 ? V8_GEARS : GEARS, teeth = v8 ? V8_TIN : TIN;
    const gear = clamp(Math.round(P[L.GEAR]), -1, gears.length);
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
    cutRand = P[L.TC] > 0.5 ? 0.38 : 0;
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
    win01 = win;
    overFuel = over ? 0.03 + 0.52 * win * clamp((rpm - 4800) / 4800, 0, 1) : 0;
    pPopOver = over ? (0.0008 + 0.18 * win * win) * clamp((rpm - 4500) / 4000, 0, 1) : 0;
    pPopCut = cutAll ? 0.01 : limOn ? 0.06 : cutRand > 0 ? 0.12 : 0;   // per cut event (about 1100 a second at the top)
    // combustion character: cycle-to-cycle scatter falls with load; pulses sharpen and lengthen with load
    cov = 0.03 + 0.11 * (1 - load) * (1 - load) + 0.05 * atIdle;
    weakP = 0.04 * atIdle + 0.01 * (1 - load);
    riseS = 0.00026 - 0.00022 * load * (0.55 + 0.45 * rpmN);
    decAng = 32 + 26 * load;
    pumpA = 0.060 + 0.044 * rpmN;
    gateNz = 0.14 + 0.22 * load * rpmN + 0.22 * (1 - load);
    cGn = ks(2400 + 2600 * load * rpmN);
    egt += (0.3 + 0.7 * load * (0.35 + 0.65 * rpmN) - egt) * kEgt;
    // pipes: hot gas; lengths fixed, the speed of sound follows the exhaust temperature slowly
    const cg = 560 + 120 * egt;
    setDelay(0, (v8 ? 0.44 : 0.61) / cg * sr); setDelay(2, (v8 ? 0.68 : 1.02) / (0.9 * cg) * sr);
    setDelay(4, (v8 ? 0.459 : 0.622) / cg * sr); setDelay(6, (v8 ? 0.72 : 1.04) / (0.9 * cg) * sr);
    setDelay(8, 2 * 0.235 / 350 * sr);
    // exhaust outlet voicing: chesty low-mid body, resonant collector bark, asymmetric wave-steepening & jet roar
    const hot = load * load * (0.25 + 0.75 * rpmN);
    nlA = 0.42 * hot; nlB = 0.15 * hot;
    jetG = 0.22 * hot * (0.4 + 0.6 * rpmN);
    exBarkG = 0.30 * load * (0.35 + 0.65 * rpmN);
    flowNz = 0.004 + 0.009 * rpmN + 0.007 * (1 - load) * rpmN;
    exG = vEng * 0.72 * (0.62 + 0.38 * rpmN);
    exDir = chase + 0.22 * cock + 0.28 * nose; exMuf = 0.76 * cock + 0.42 * nose;
    exLpc = ks(cock + nose > 1e-3 ? (1050 * cock + 2100 * nose) / (cock + nose) : 2200);
    sideW = 0.32 * chase + 0.12 * interior;
    if (v8) {
      // The turbine takes some edge off the exhaust jet and steepened pressure waves.
      nlA *= 0.72; nlB *= 0.72; jetG *= 0.6;
      sideW *= 1.45; // the two outlets radiate their 2nd-order bank pulses separately
    }
    // induction: carbon airbox + roof-scoop howl at wide throttle and on downshift blips; butterflies whistle off-throttle
    inAmt = Math.pow(Math.max(thr, 0.8 * blip), 1.25) * (0.28 + 0.72 * rpmN) + 0.04;
    inDec = 55 / (6 * rpm);
    inG = vEng * 0.46 * (0.20 * chase + 1.05 * cock + 0.45 * nose);
    inRoar = 0.28 * Math.pow(Math.max(thr, 0.75 * blip), 1.5) * rpmN;
    whG = vEng * 0.005 * (1 - thr) * rpmN * (0.2 + 0.8 * interior); whC = svf(2300 + 1900 * rpmN);
    const spool = clamp(S[L.TURBO_SPOOL], 0, 1);
    turboInc = (1150 + 2400 * spool * (0.4 + 0.6 * rpmN)) * isr;
    turboGain = v8 ? vEng * 0.011 * spool * (0.55 + 0.45 * interior) : 0;
    // mechanical layer
    vibG = vEng * 0.62 * (cock + 0.40 * nose) * (0.45 + 0.55 * load);
    vtG = vEng * 0.036 * (0.06 * chase + 0.9 * cock + 0.3 * nose) * (0.35 + 0.65 * rpmN);
    camInc = rpm / 60 * 18 * isr; camG = vEng * 0.0038 * (0.06 * chase + 1 * cock + 0.3 * nose) * rpmN;
    // straight-cut sequential dog-box: prominent howl under load AND strong coast-side overrun wail, unloaded during upshift cut
    const gw = 0.22 * chase + 1.0 * cock + 0.46 * nose;
    const gk = gear >= 1 ? gear - 1 : 2;
    gInc[0] = rpm / 60 * teeth[gk] * isr; gInc[1] = rpm / 60 * teeth[gk > 0 ? gk - 1 : 2] * isr; gInc[2] = rpm / 60 * teeth[gk < teeth.length - 1 ? gk + 1 : 3] * isr;
    shInc = rpm / 60 * isr; outInc = gear >= 1 ? rpm / 60 / gears[gear - 1] * isr : 0;
    const driveT = Math.max(thr, 0.7 * blip);
    const coastT = (1 - driveT) * (0.35 + 0.65 * rpmN) * (0.11 + 0.76 * interior);
    const torque = cutAll ? 0.06 : Math.max(driveT, coastT);
    trG = gear >= 1 ? vEng * gw * 0.064 * (0.06 + 0.94 * torque) * (0.25 + 0.75 * Math.sqrt(rpmN)) : 0;
    trUn = gear >= 1 ? vEng * gw * 0.008 * (0.12 + 0.88 * torque) * rpmN : vEng * gw * 0.010 * rpmN;
    gbGr = gear >= 1 && !cutAll ? (0.04 + 0.14 * clamp(coastT - driveT, 0, 1)) * (0.15 + 0.85 * interior) : 0.02;
    fdInc = S[L.SPEED] / (TAU * 0.34) * 33 * isr; fdG = vEng * gw * Math.min(1, S[L.SPEED] / 55) * 0.024 * (0.16 + 0.84 * torque);
    trJit = 0.002 + 0.005 * torque + 0.004 * clamp(coastT - driveT, 0, 1);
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
      const o = RIV0 + r * RS;
      const fresh = P[o + L.R_ID] !== rId[r];
      if (fresh) {
        rId[r] = P[o + L.R_ID];
        for (i = 1; i < RS - 1; i++) S[o + i] = P[o + i];
        // this car's own voice: cylinder trims, pipe length, body formant, roughness
        let h = (Math.imul((rId[r] | 0) + 0x9e37, 0x2c1b3c6d) ^ 0x5bd1e995) | 0;
        const hr = () => { h = (Math.imul(h, 1664525) + 1013904223) | 0; return (h >>> 0) * U01; };
        for (i = 0; i < 10; i++) rCyl[r * 10 + i] = 1 + 0.12 * (hr() + hr() - 1) + (i & 1 ? 0.05 : -0.05) * (hr() - 0.3);
        rD[r] = Math.round(sr * (0.0029 + 0.0016 * hr())); rFc[r] = svf(700 + 520 * hr()); rCov[r] = 0.025 + 0.025 * hr();
        const cylinders = P[o + L.R_CYLINDERS] === 8 ? 8 : 10;
        rT[r] = hr(); rNx[r] = rT[r] + 0.1 * hr(); rEv[r] = (hr() * cylinders) | 0;
        rDB[r].fill(0); rDl[r] = 0;
      }
      for (i = 0; i < L.R_CYLINDERS; i++) S[o + i] += (P[o + i] - S[o + i]) * K[o + i];
      const g = S[o] * vE;
      const target = clamp((P[o + L.R_DIST] + P[o + L.R_DDOT] * Math.min(sinceParams * isr, 0.2)) / C_AIR * sr, 2, RDM - 8);
      if (fresh || !rOn[r]) rDel[r] = target;
      rDInc[r] = clamp((target - rDel[r]) / CB, -0.45, 0.45);
      if (!rOn[r] && g > 2e-4) { rDB[r].fill(0); rDl[r] = 0; }      // a voice waking up must not replay stale air
      rOn[r] = g > 2e-4 ? 1 : 0;
      if (!rOn[r]) continue;
      const rivalV8 = P[o + L.R_CYLINDERS] === 8;
      const rIdle = rivalV8 ? 2700 : v8 ? 3000 : idle, rMax = rivalV8 ? 15200 : v8 ? 15000 : rmax;
      const rr = clamp(S[o + 1], 500, 17000), ld = Math.max(Math.pow(clamp(S[o + 2], 0, 1), 0.8), 0.16 * clamp((rIdle + 1200 - rr) / 1200, 0, 1));
      const rn = clamp((rr - rIdle) / (rMax - rIdle), 0, 1);
      rInc[r] = rr / 120 * isr; rLd[r] = ld; rCut[r] = P[o + L.R_CUT] > 0.5 ? 1 : 0;
      const td = (32 + 26 * ld) / (6 * rr), tr = Math.min(0.00024 - 0.00017 * ld * (0.45 + 0.55 * rn), td * 0.45);
      rKd[r] = Math.exp(-isr / td); rKr[r] = Math.exp(-isr / tr);
      rGz[r] = 0.3 + 0.5 * ld * rn;
      const hot = ld * ld * (0.25 + 0.75 * rn);
      rJet[r] = (rivalV8 ? 0.54 : 0.9) * hot * (0.4 + 0.6 * rn);
      rAmp[r] = g * 0.5 * (0.62 + 0.38 * rn);
      rTilt[r] = 0.35 + 0.65 * clamp(S[o + L.R_REAR], 0, 1);                 // behind the car: the outlet faces you
      const a = panAng(S[o + 3]);
      rGL[r] = Math.cos(a) * 1.2; rGR[r] = Math.sin(a) * 1.2; rGS[r] = S[o + L.R_SEND];
      rC[r] = ks(clamp(S[o + L.R_LOWPASS], 250, sr * 0.45));
      rWh[r] = g * vFx * 0.09 * S[o + L.R_WHOOSH];
    }

    master = S[L.VOL_MASTER] * S[L.LIVE];
  }

  // ------------------------------------------------------------------ audio rate
  // Each section renders one control block into the mix buses with its state held in locals (closure variables
  // are an order of magnitude slower inside sample loops).
  const mL = new Float64Array(CB), mR = new Float64Array(CB), mS = new Float64Array(CB), mE = new Float64Array(CB);

  function engineBlock(m) {
    let sd = seed, t = engT, nE = nextE, nI = nextI, w = wP;
    const v8 = order === V8_ORDER;
    let turbine = v8Exhaust;
    let tph = turboPhase;
    const ti = turboInc, tgTurbo = turboGain;
    let xa = xdA, ya = xrA, ka = kdA, qa = krA, za = gzA, xb = xdB, yb = xrB, kb = kdB, qb = krB, zb = gzB;
    let la = lvA, lb = lvB, oa = loA, ob = loB, ha = hpA, hb = hpB;
    let p1 = ppA, a1 = paA, d1 = pdA, r1 = prA, n1s = pnA, p2 = ppB, a2 = paB, d2 = pdB, r2 = prB, n2s = pnB;
    let qa1 = gnA, qb1 = gnB, qa2 = gnA2, qb2 = gnB2, za1 = pzA, zb1 = pzB, nlo = nlLo, nbd = nlBd, jlo = jtLo, jbd = jtBd, blo = bkLo, bbd = bkBd, e1 = exLp1, e2 = exLp2, slp = sdLp;
    let ixd = xid, ixr = xir, ikd = kid, ikr = kir, rl = rnLp, hlo = hbLo, hbd = hbBd, slo = scLo2, sbd = scBd2, olo = roLo2, obd = roBd2, wlo = whLo, wbd = whBd;
    let va = vbA, vb = vbB, vlo = vbLo, vbd = vbBd, t1l = vtL1, t1b = vtB1, t2l = vtL2, t2b = vtB2, vti = vtImp;
    let gblo = gbLo, gbbd = gbBd;
    let cph = camPh, sph = shPh, oph = outPh, fph = fdPh, mph = mguPh, wph = pwmPh;
    let g0 = gPh[0], g1 = gPh[1], g2 = gPh[2];
    const i0 = gInc[0], i1 = gInc[1], i2 = gInc[2];
    const dp = dph, dPA = dly[0], fPA = dly[1], dCA = dly[2], fCA = dly[3], dPB = dly[4], fPB = dly[5], dCB = dly[6], fCB = dly[7], dRn = dly[8], fRn = dly[9];
    const xg = exG, xdi = exDir, xmu = exMuf, xlc = exLpc, swd = sideW, na = nlA, nb = nlB, jg = jetG, fnz = flowNz, bkg = exBarkG;
    const ig = inG, irr = inRoar, wg = whG, wc = whC, vg = vibG, vtg = vtG, cg = camG, ci = camInc;
    const si = shInc, osi = outInc, fdi = fdInc, tg = trG, tu = trUn, fdg = fdG, tj = trJit, gbg = gbGr, mi = mguInc, mgg = mguG, pwi = pwmInc, mgr = mguRegen;
    const se = sendEng, dnn = dn;
    for (let i = 0; i < m; i++) {
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n1 = sd * NZ;
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n2 = sd * NZ;
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n3 = sd * NZ;
      // ---- firing events
      t += dp;
      if (t >= nE) {
        seed = sd; exFire((t - nE) / dp); sd = seed; nE = nextE;
        if (EVO[0] === 0) { xa += EVO[1]; ya += EVO[2]; ka = EVO[3]; qa = EVO[4]; za = EVO[5]; if (EVO[6] >= 0) { p1 = EVO[6]; a1 = EVO[7]; } }
        else { xb += EVO[1]; yb += EVO[2]; kb = EVO[3]; qb = EVO[4]; zb = EVO[5]; if (EVO[6] >= 0) { p2 = EVO[6]; a2 = EVO[7]; } }
        vti += 0.6;
      }
      if (t >= nI) {
        seed = sd; inFire((t - nI) / dp); sd = seed; nI = nextI;
        ixd += EVO[1]; ixr += EVO[2]; ikd = EVO[3]; ikr = EVO[4]; vti += EVO[5];
      }
      // ---- blowdown pulses, each carrying its own turbulent flow noise
      const pa = xa - ya, pb = xb - yb;
      xa *= ka; ya *= qa; xb *= kb; yb *= qb;
      // turbulence through the valve is broadband but falls off above a few kHz
      qa1 += (n1 - qa1) * cGn; qa2 += (qa1 - qa2) * cGn; qb1 += (n2 - qb1) * cGn; qb2 += (qb1 - qb2) * cGn;
      const sa = pa * (1 + za * qa2 * 2.2) + fnz * qb2, sb = pb * (1 + zb * qb2 * 2.2) + fnz * qa2;
      // ---- exhaust bank A: primary (valve end reflects), junction into the collector, tail, open end
      let fj = pfA[(w - dPA) & MM], bv = pbA[(w - dPA) & MM];
      fj += (pfA[(w - dPA - 1) & MM] - fj) * fPA; bv += (pbA[(w - dPA - 1) & MM] - bv) * fPA;
      let fe = cfA[(w - dCA) & MM], bj = cbA[(w - dCA) & MM];
      fe += (cfA[(w - dCA - 1) & MM] - fe) * fCA; bj += (cbA[(w - dCA - 1) & MM] - bj) * fCA;
      la += (bv - la) * cV;
      pfA[w] = sa + rV * la;
      pbA[w] = kJ * fj + (1 - kJ) * bj;
      let pop = 0;
      if (p1 >= 0) { if (p1-- === 0) { d1 += a1 * 1.05; r1 += a1 * 1.05; n1s += a1 * 0.8; } }
      if (d1 > 1e-5 || n1s > 1e-5) { za1 += (n3 - za1) * cPopNz; pop = (d1 - r1) + n1s * za1 * 2.0; pop /= 1 + 0.14 * (pop < 0 ? -pop : pop); d1 *= kPopD; r1 *= kPopR; n1s *= kPopN; }
      cfA[w] = (1 + kJ) * fj - kJ * bj + pop;
      oa += (fe - oa) * cOpen;
      cbA[w] = -rO * oa;
      const radA = fe - 0.38 * oa;
      // ---- bank B
      fj = pfB[(w - dPB) & MM]; bv = pbB[(w - dPB) & MM];
      fj += (pfB[(w - dPB - 1) & MM] - fj) * fPB; bv += (pbB[(w - dPB - 1) & MM] - bv) * fPB;
      fe = cfB[(w - dCB) & MM]; bj = cbB[(w - dCB) & MM];
      fe += (cfB[(w - dCB - 1) & MM] - fe) * fCB; bj += (cbB[(w - dCB - 1) & MM] - bj) * fCB;
      lb += (bv - lb) * cV;
      pfB[w] = sb + rV * lb;
      pbB[w] = kJ * fj + (1 - kJ) * bj;
      pop = 0;
      if (p2 >= 0) { if (p2-- === 0) { d2 += a2 * 1.05; r2 += a2 * 1.05; n2s += a2 * 0.8; } }
      if (d2 > 1e-5 || n2s > 1e-5) { zb1 += (n1 - zb1) * cPopNz; pop = (d2 - r2) + n2s * zb1 * 2.0; pop /= 1 + 0.14 * (pop < 0 ? -pop : pop); d2 *= kPopD; r2 *= kPopR; n2s *= kPopN; }
      cfB[w] = (1 + kJ) * fj - kJ * bj + pop;
      ob += (fe - ob) * cOpen;
      cbB[w] = -rO * ob;
      const radB = fe - 0.38 * ob;
      // ---- radiation: outlet pressure, collector midrange bark, finite-amplitude hardening, jet noise
      ha += (radA - ha) * cHp; hb += (radB - hb) * cHp;
      const ra = radA - ha, rb = radB - hb;
      let ex = (ra + rb) * 1.78;
      blo += cBark * bbd; bbd += cBark * (ex - blo - 0.85 * bbd);
      ex += bbd * bkg;
      nlo += cNl * nbd; nbd += cNl * (ex - nlo - 1.2 * nbd);
      const xl = nlo > 2.5 ? 2.5 : nlo < -2.5 ? -2.5 : nlo, xp = xl > 0 ? xl : 0;
      jlo += cJet * jbd; jbd += cJet * (n2 * xp * xp - jlo - 1.3 * jbd);
      ex += na * xl * xl - nb * xl * xl * xl + jbd * jg;
      slp += ((ra - rb) * 1.78 - slp) * cSideLp;
      if (v8) {
        turbine += (ex - turbine) * v8ExhaustFilter;
        ex = 0.24 * ex + 0.76 * turbine;
      }
      // perspective: direct outlet sound outside, muffled through the tub inside
      e1 += (ex - e1) * xlc; e2 += (e1 - e2) * xlc;
      const exo = (ex * xdi + e2 * xmu) * xg, exs = slp * swd * xg * xdi;
      // ---- intake: suction pulses into the runner (closed valve end, open bellmouth), airbox, scoop, roar
      const ip = ixd - ixr; ixd *= ikd; ixr *= ikr;
      let rn = runB[(w - dRn) & MM]; rn += (runB[(w - dRn - 1) & MM] - rn) * fRn;
      rl += (rn - rl) * cRunLp;
      const iv = -ip - 0.62 * rl;
      runB[w] = iv;
      hlo += cHb * hbd; hbd += cHb * (iv - hlo - 0.45 * hbd);
      slo += cScoop * sbd; sbd += cScoop * (iv - slo - 0.6 * sbd);
      olo += cRoar * obd; obd += cRoar * (n3 * (ip < 0 ? -ip : ip) * 3 - olo - 1.2 * obd);
      wlo += wc * wbd; wbd += wc * (n1 - wlo - 0.05 * wbd);
      let mono = (iv * 0.55 + hbd * 0.6 + sbd * 0.5 + obd * irr) * ig + wbd * wg;
      if (tgTurbo > 1e-5) {
        tph += ti; tph -= tph | 0;
        mono += tgTurbo * (SIN[(tph * 4096) | 0] + 0.15 * wbd);
      }
      // ---- chassis-borne vibration: the raw firing pulses through the engine mounts and tub
      va += (pa + pb - va) * cVibLp; vb += (va - vb) * cVibLp;
      vlo += cVib * vbd; vbd += cVib * (vb - vlo - 0.5 * vbd);
      mono += (vb * 0.6 + vbd * 0.5) * vg;
      // ---- valvetrain clicks (two metallic resonances) and the cam drive gear train
      t1l += cVt1 * t1b; t1b += cVt1 * (vti * n2 - t1l - 0.12 * t1b);
      t2l += cVt2 * t2b; t2b += cVt2 * (vti * n3 - t2l - 0.1 * t2b);
      vti = 0;
      cph += ci; cph -= cph | 0;
      mono += (t1b + t2b * 0.7) * vtg + SIN[(cph * 4096) | 0] * cg;
      // ---- straight-cut sequential gearbox: loaded & idle pairs in constant mesh through a resonant transaxle casing,
      // shaft run-out sidebands, coast-side chatter, final drive; then the hybrid MGU-K and SiC inverter whine
      sph += si; sph -= sph | 0; oph += osi; oph -= oph | 0;
      // (g0: the loaded pair, g1 / g2: the idle pairs either side of it, all in constant mesh)
      g0 += i0 * (1 + tj * n3 * 7); g0 -= g0 | 0; g1 += i1; g1 -= g1 | 0; g2 += i2; g2 -= g2 | 0;
      const ro = 1 + 0.28 * SIN[(sph * 4096) | 0] + 0.16 * SIN[(oph * 4096) | 0];
      const gp = (g0 * 4096) | 0;
      const gFund = SIN[gp];
      const gMesh = gFund + 0.52 * SIN[(gp * 2) & 4095] + 0.24 * SIN[(gp * 3) & 4095] + gbg * n2;
      const gIdle = (SIN[(g1 * 4096) | 0] + SIN[(g2 * 4096) | 0]) * tu;
      gblo += cGb * gbbd; gbbd += cGb * (gMesh * ro * tg + gIdle - gblo - 0.55 * gbbd);
      mono += gFund * ro * tg * 0.78 + gbbd * 1.15 + gIdle * 0.45;
      fph += fdi; fph -= fph | 0;
      mono += (SIN[(fph * 4096) | 0] + 0.38 * SIN[((fph * 8192) | 0) & 4095]) * fdg;
      if (mgg > 1e-5) {
        mph += mi; mph -= mph | 0; wph += pwi; wph -= wph | 0;
        const mp = (mph * 4096) | 0, wp = (wph * 4096) | 0;
        const m1 = SIN[mp], m2 = SIN[(mp * 2) & 4095], m3 = SIN[(mp * 3) & 4095], m4 = SIN[(mp * 4) & 4095];
        const inv = SIN[wp] * (0.28 + 0.45 * m2);
        mono += (m1 * (0.35 + 0.25 * mgr) + m2 * 0.85 + m3 * (0.62 - 0.14 * mgr) + m4 * (0.26 - 0.10 * mgr) + inv * (0.26 + 0.10 * mgr)) * mgg;
      }
      w = (w + 1) & MM;
      mL[i] += exo + exs + mono + dnn; mR[i] += exo - exs + mono + dnn;
      mS[i] += (exo + mono * 0.3) * se;
      mE[i] = ex * xg * 0.9 + (iv * 0.4 + obd * irr) * ig * 0.3;
    }
    seed = sd; engT = t; wP = w; turboPhase = tph; v8Exhaust = turbine;
    xdA = xa; xrA = ya; kdA = ka; krA = qa; gzA = za; xdB = xb; xrB = yb; kdB = kb; krB = qb; gzB = zb;
    lvA = la; lvB = lb; loA = oa; loB = ob; hpA = ha; hpB = hb;
    ppA = p1; paA = a1; pdA = d1; prA = r1; pnA = n1s; ppB = p2; paB = a2; pdB = d2; prB = r2; pnB = n2s;
    gnA = qa1; gnB = qb1; gnA2 = qa2; gnB2 = qb2; pzA = za1; pzB = zb1; nlLo = nlo; nlBd = nbd; jtLo = jlo; jtBd = jbd; bkLo = blo; bkBd = bbd; exLp1 = e1; exLp2 = e2; sdLp = slp;
    xid = ixd; xir = ixr; kid = ikd; kir = ikr; rnLp = rl; hbLo = hlo; hbBd = hbd; scLo2 = slo; scBd2 = sbd; roLo2 = olo; roBd2 = obd; whLo = wlo; whBd = wbd;
    vbA = va; vbB = vb; vbLo = vlo; vbBd = vbd; vtL1 = t1l; vtB1 = t1b; vtL2 = t2l; vtB2 = t2b; vtImp = vti;
    gbLo = gblo; gbBd = gbbd;
    camPh = cph; shPh = sph; outPh = oph; fdPh = fph; mguPh = mph; pwmPh = wph;
    gPh[0] = g0; gPh[1] = g1; gPh[2] = g2;
  }

  // rolling roar, kerb, grass rumble, wind, slipstream buffeting, conifer wind bed, brakes, air brake, aero actuators
  function worldBlock(m) {
    let sd = seed, rlo = roLo, rbd = roBd, kph = kePh, klp = keLp, glp = grLp;
    let wlL = wiLoL, wbL = wiBdL, wlR = wiLoR, wbR = wiBdR, wr = wiRum, bl = buLp, alL = amLoL, abL = amBdL, alR = amLoR, abR = amBdR;
    let blo = brLo, bbd = brBd, aLo = abLo, aBd = abBd, aph = acPh;
    const rc = roC, rg = roG, rgl = roGL, kg = keG, ki = keInc, gg = grG * grMod + gvG * 2.2, wc = wiC, wg = wiG, wrg = wiRumG, bg = buG, ac = amC, ag = amG, dnn = dn;
    const bc = brC, brg = brG, abg = abG, acg = acG, aci = acInc;
    const kOn = kg > 1e-4, gOn = gg > 1e-4, xOn = brg + abg + acg > 1e-5;
    for (let i = 0; i < m; i++) {
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n1 = sd * NZ;
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n2 = sd * NZ;
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n3 = sd * NZ;
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n4 = sd * NZ;
      rlo += rc * rbd; rbd += rc * (n1 + dnn - rlo - 1.4 * rbd);
      let ty = rbd * rg + rlo * rgl;
      if (kOn) {
        kph += ki; if (kph >= 1) kph -= 1;
        const kx = 1 - kph, k2 = kx * kx;
        klp += ((k2 * k2 - 0.2) * (1 + 0.6 * n2) - klp) * keC;
        ty += klp * kg;
      }
      if (gOn) { glp += (n3 - glp) * grC; ty += glp * gg; }
      wlL += wc * wbL; wbL += wc * (n2 + dnn - wlL - 1.6 * wbL);
      wlR += wc * wbR; wbR += wc * (n4 + dnn - wlR - 1.6 * wbR);
      wr += (n1 - wr) * wiRumC; bl += (n3 - bl) * buC;
      ty += wr * wrg + bl * bg;
      if (xOn) {
        blo += bc * bbd; bbd += bc * (n4 - blo - 0.9 * bbd);
        aLo += abC * aBd; aBd += abC * (n2 - aLo - 1.1 * aBd);
        aph += aci; aph -= aph | 0;
        ty += bbd * brg + aBd * abg + (SIN[(aph * 4096) | 0] + 0.5 * SIN[((aph * 12288) | 0) & 4095]) * acg;
      }
      alL += ac * abL; abL += ac * (n3 + dnn - alL - 2 * abL);
      alR += ac * abR; abR += ac * (n1 + dnn - alR - 2 * abR);
      mL[i] += ty + wbL * wg + abL * ag; mR[i] += ty + wbR * wg + abR * ag;
    }
    seed = sd; roLo = rlo; roBd = rbd; kePh = kph; keLp = klp; grLp = glp;
    wiLoL = wlL; wiBdL = wbL; wiLoR = wlR; wiBdR = wbR; wiRum = wr; buLp = bl; amLoL = alL; amBdL = abL; amLoR = alR; amBdR = abR;
    brLo = blo; brBd = bbd; abLo = aLo; abBd = aBd; acPh = aph;
  }

  // gravel: a hail of stones on the floor and arches
  function gravelBlock(m) {
    let sd = seed, l1 = gv1lo, b1 = gv1bd, l2 = gv2lo, b2 = gv2bd;
    const thr = gvThr, sc = 9 / (1 - thr), g = gvG * 0.5;
    for (let i = 0; i < m; i++) {
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const u = sd * U;
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const nn = sd * NZ * 0.15;
      const imp = u > thr ? (u - thr) * sc : 0;
      l1 += gv1c * b1; b1 += gv1c * (imp - l1 - 0.5 * b1);
      l2 += gv2c * b2; b2 += gv2c * (imp + nn - l2 - 0.8 * b2);
      const y = (b1 + b2 * 0.9) * g;
      mL[i] += y; mR[i] += y;
    }
    seed = sd; gv1lo = l1; gv1bd = b1; gv2lo = l2; gv2bd = b2;
  }

  // tyres at and past the limit: scrub growl, squeal (two detuned resonances per axle), lock-up / wheelspin
  function slipBlock(m) {
    let sd = seed, cl = scLo, cb = scBd, fl1 = sfLo, fb1 = sfBd, fl2 = sf2Lo, fb2 = sf2Bd, rl1 = srLo, rb1 = srBd, rl2 = sr2Lo, rb2 = sr2Bd;
    let kl1 = sk1lo, kb1 = sk1bd, kl2 = sk2lo, kb2 = sk2bd;
    const c0 = scC, am = scAM, gL = scGL, gR = scGR, cf = sqFC, cf2 = sqFC2, fL = sqFL, fR = sqFR, cr = sqRC, cr2 = sqRC2, rL = sqRL, rR = sqRR, kg = skG;
    for (let i = 0; i < m; i++) {
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n1 = sd * NZ;
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n2 = sd * NZ * 0.5;
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n3 = sd * NZ * 0.5;
      cl += c0 * cb; cb += c0 * (n1 * am - cl - 0.4 * cb);
      fl1 += cf * fb1; fb1 += cf * (n2 - fl1 - 0.0625 * fb1);
      fl2 += cf2 * fb2; fb2 += cf2 * (n2 - fl2 - 0.1 * fb2);
      rl1 += cr * rb1; rb1 += cr * (n3 - rl1 - 0.0625 * rb1);
      rl2 += cr2 * rb2; rb2 += cr2 * (n3 - rl2 - 0.1 * rb2);
      kl1 += sk1c * kb1; kb1 += sk1c * (n1 - kl1 - 0.2 * kb1);
      kl2 += sk2c * kb2; kb2 += sk2c * (n1 - kl2 - 0.25 * kb2);
      const qf = fb1 + fb2 * 0.3, qr = rb1 + rb2 * 0.3, sk = (kb1 + kb2 * 0.6) * kg;
      mL[i] += cb * gL + qf * fL + qr * rL + sk; mR[i] += cb * gR + qf * fR + qr * rR + sk;
    }
    seed = sd; scLo = cl; scBd = cb; sfLo = fl1; sfBd = fb1; sf2Lo = fl2; sf2Bd = fb2; srLo = rl1; srBd = rb1; sr2Lo = rl2; sr2Bd = rb2;
    sk1lo = kl1; sk1bd = kb1; sk2lo = kl2; sk2bd = kb2;
  }

  // grandstand murmur and a distant public-address voice (glottal buzz through two wandering formants, no words)
  function crowdBlock(m) {
    let sd = seed, l0 = crLo[0], b0 = crBd[0], l1 = crLo[1], b1 = crBd[1], l2 = crLo[2], b2 = crBd[2];
    let ph = paPh, p1l = pa1lo, p1b = pa1bd, p2l = pa2lo, p2b = pa2bd, plp = paLp;
    const c0 = crC[0], c1 = crC[1], c2 = crC[2], e0 = crE[0] * crG, e1 = crE[1] * crG, e2 = crE[2] * crG;
    const pi = paInc, pe = paEnv, pc1 = paC1, pc2 = paC2, pg = paG;
    for (let i = 0; i < m; i++) {
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n1 = sd * NZ;
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n2 = sd * NZ;
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n3 = sd * NZ;
      l0 += c0 * b0; b0 += c0 * (n1 - l0 - 0.66 * b0);
      l1 += c1 * b1; b1 += c1 * (n2 - l1 - 0.66 * b1);
      l2 += c2 * b2; b2 += c2 * (n3 - l2 - 0.66 * b2);
      const cw = b0 * e0, cx = b1 * e1, cy = b2 * e2;
      ph += pi; ph -= ph | 0;
      const src = (1 - 2 * ph) * pe;
      p1l += pc1 * p1b; p1b += pc1 * (src - p1l - 0.25 * p1b);
      p2l += pc2 * p2b; p2b += pc2 * (src - p2l - 0.25 * p2b);
      plp += (p1b + p2b * 0.6 - plp) * paLpC;
      const pv = plp * pg;
      mL[i] += cw + cx * 0.4 + cy + pv * 0.35; mR[i] += cw * 0.4 + cx + cy + pv * 0.35;
      mS[i] += pv * 0.9 + (cw + cx + cy) * 0.3;
    }
    seed = sd; crLo[0] = l0; crBd[0] = b0; crLo[1] = l1; crBd[1] = b1; crLo[2] = l2; crBd[2] = b2;
    paPh = ph; pa1lo = p1l; pa1bd = p1b; pa2lo = p2l; pa2bd = p2b; paLp = plp;
  }

  // One rival: firing events with per-car trims and scatter, blowdown pulses, one pipe, jet noise,
  // formant), wind noise, then the propagation delay (Doppler), air absorption, pan, distance
  function rivalBlock(r, m) {
    let sd = seed, t = rT[r], nx = rNx[r], ev = rEv[r], w = rW[r], lp = rLp[r], lo = rLo[r], bd = rBd[r], dl = rDl[r], tl = rTl[r], wl = rWl[r];
    let xd = rXd[r], xr = rXr[r], del = rDel[r], dw = rDW;
    const inc = rInc[r], kd = rKd[r], kr = rKr[r], gz = rGz[r], ld = rLd[r], amp = rAmp[r], jet = rJet[r], wh = rWh[r], c = rC[r], tilt = rTilt[r];
    const gl = rGL[r], gr = rGR[r], gs = rGS[r], fc = rFc[r], cv = rCov[r], cut = rCut[r], ddi = rDInc[r], co = r * 10;
    const buf = rBuf[r], D = rD[r], db = rDB[r];
    const cylinders = P[RIV0 + r * RS + L.R_CYLINDERS] === 8 ? 8 : 10;
    for (let i = 0; i < m; i++) {
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const nn = sd * NZ;
      t += inc;
      if (t >= nx) {
        sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const g1 = sd * U;
        sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const g2 = sd * U;
        const bankGain = cylinders === 8 ? (ev & 1 ? 0.93 : 1.07) : 1;
        const a = (cut ? 0.08 : 0.1 + 0.9 * ld) * rCyl[co + ev] * (1 + cv * 1.7 * (g1 + g2)) * bankGain;
        xd += a * 1.6; xr += a * 1.6;
        if (++ev >= cylinders) ev = 0;
        nx += 1 / cylinders;
      }
      const p = xd - xr; xd *= kd; xr *= kr;
      lp += (buf[(w - D) & 1023] - lp) * cLoopR;
      let y = p * (1 + gz * nn) - 0.55 * lp; buf[w] = y; w = (w + 1) & 1023;
      const yl = y > 2.5 ? 2.5 : y < -2.5 ? -2.5 : y, yp = yl > 0 ? yl : 0;
      lo += fc * bd; bd += fc * (y - lo - 0.5 * bd);
      wl += (nn * yp * yp - wl) * cSideLp;
      let s = (y * 0.45 + bd * 0.4 + 0.35 * yl * yl + wl * jet) * amp;
      tl += (s - tl) * cTiltR; s = tl + (s - tl) * tilt;
      s += nn * wh;
      // propagation: write at the source, read at the retarded distance
      db[dw] = s;
      const rp = dw + RDM + 1 - del, ip = rp | 0, fr = rp - ip;
      const x0 = db[ip & RDM], x1 = db[(ip + 1) & RDM];
      dw = (dw + 1) & RDM; del += ddi;
      dl += (x0 + (x1 - x0) * fr - dl) * c;
      mL[i] += dl * gl; mR[i] += dl * gr; mS[i] += dl * gs;
    }
    if (t >= 1024) { t -= 1024; nx -= 1024; }
    seed = sd; rT[r] = t; rNx[r] = nx; rEv[r] = ev; rW[r] = w; rLp[r] = lp; rLo[r] = lo; rBd[r] = bd; rDl[r] = dl; rTl[r] = tl; rWl[r] = wl;
    rXd[r] = xd; rXr[r] = xr; rDel[r] = del;
  }
  const cLoopR = ks(3400);

  // one impact / interface / bird voice
  function shotBlock(k, m) {
    let i = 0;
    if (osDelay[k] > 0) { if (osDelay[k] >= m) { osDelay[k] -= m; return; } i = osDelay[k]; osDelay[k] = 0; }
    let sd = seed, a = osAtk[k], env = osEnv[k], f = osF[k], p1 = osPh[k], p2 = osPh2[k], lo = osLo[k], bd = osBd[k];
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
        sd = (Math.imul(sd, 1664525) + 1013904223) | 0;
        lo += fc * bd; bd += fc * (sd * NZ - lo - q * bd);
        s += bd * nz;
      }
      s *= env * a; env *= dec;
      mL[i] += s * gL; mR[i] += s * gR; mS[i] += s * gS;
    }
    seed = sd; osAtk[k] = a; osEnv[k] = env; osF[k] = f; osPh[k] = p1; osPh2[k] = p2; osLo[k] = lo; osBd[k] = bd;
    if (env < 1e-4 && a >= 1) { osAct[k] = 0; osN--; }
  }

  // early reflections of the car off the barriers beside it (one per side plus the wall-to-wall bounce), armco posts
  function reflectBlock(m) {
    let w = erW, dL = erD[0], dR = erD[1], dX = erD[2], lL = erLpL, lR = erLpR, lX = erLpX, pL = postPhL, pR = postPhR;
    const iL = erI[0], iR = erI[1], iX = erI[2], gL = erGL, gR = erGR, gX = erGX, pi = postInc, kL = postL, kR = postR, on = erOn;
    let fL = erF[0], fR = erF[1], fX = erF[2];
    const tL = erT[0], tR = erT[1], tX = erT[2];
    for (let i = 0; i < m; i++) {
      erBuf[w] = mE[i];
      if (on) {
        let rp = w + ERM + 1 - dL, ip = rp | 0, fr = rp - ip, a = erBuf[ip & ERM];
        const yl = a + (erBuf[(ip + 1) & ERM] - a) * fr;
        rp = w + ERM + 1 - dR; ip = rp | 0; fr = rp - ip; a = erBuf[ip & ERM];
        const yr = a + (erBuf[(ip + 1) & ERM] - a) * fr;
        rp = w + ERM + 1 - dX; ip = rp | 0; fr = rp - ip; a = erBuf[ip & ERM];
        const yx = a + (erBuf[(ip + 1) & ERM] - a) * fr;
        pL += pi; pL -= pL | 0; pR += pi * 1.07; pR -= pR | 0;
        lL += (yl - lL) * erC; lR += (yr - lR) * erC; lX += (yx - lX) * erC * 0.6;
        const ml = 1 - kL + kL * 2 * SIN[(pL * 4096) | 0] * SIN[(pL * 4096) | 0], mr = 1 - kR + kR * 2 * SIN[(pR * 4096) | 0] * SIN[(pR * 4096) | 0];
        fL += (tL - fL) * kErFade; fR += (tR - fR) * kErFade; fX += (tX - fX) * kErFade;
        const sl = lL * gL * ml * fL, srr = lR * gR * mr * fR, sx = lX * gX * fX;
        mL[i] += sl + 0.25 * srr + sx * 0.7; mR[i] += srr + 0.25 * sl + sx * 0.7; mS[i] += (sl + srr) * 0.2;
      }
      w = (w + 1) & ERM; dL += iL; dR += iR; dX += iX;
    }
    erF[0] = fL; erF[1] = fR; erF[2] = fX;
    erW = w; erD[0] = dL; erD[1] = dR; erD[2] = dX; erLpL = lL; erLpR = lR; erLpX = lX; postPhL = pL; postPhR = pR;
  }

  function rainBlock(m) {
    let sd = seed, hlL = rhLoL, hbL = rhBdL, hlR = rhLoR, hbR = rhBdR, wlo = wtLo, wbd = wtBd, wl1 = wtLp, wl2 = wtLp2;
    const hc = rhC, hq = rhQ, hg = rhG, tp = rtP, tg = rtG, wc = wtC, wg = wtG, wlg = wtLG, wlc = wtLC;
    const c0 = rtC[0], c1 = rtC[1], c2 = rtC[2], q0 = rtQ[0], q1 = rtQ[1], q2 = rtQ[2];
    let l0 = rtLo[0], l1 = rtLo[1], l2 = rtLo[2], l3 = rtLo[3], l4 = rtLo[4], l5 = rtLo[5];
    let b0 = rtBd[0], b1 = rtBd[1], b2 = rtBd[2], b3 = rtBd[3], b4 = rtBd[4], b5 = rtBd[5];
    for (let i = 0; i < m; i++) {
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n1 = sd * NZ;
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n2 = sd * NZ;
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const u = (sd >>> 0) * U01;
      hlL += hc * hbL; hbL += hc * (n1 - hlL - hq * hbL);
      hlR += hc * hbR; hbR += hc * (n2 - hlR - hq * hbR);
      // a drop strikes: its size (most small, a few large) into one resonance on one side
      let x0 = 0, x1 = 0, x2 = 0, x3 = 0, x4 = 0, x5 = 0;
      if (u < tp) {
        sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const u2 = (sd >>> 0) * U01;
        // (an impulse a / c into a band rings at about a)
        const a = (u2 < 0.08 ? 3 : 1) * (0.3 + u / tp) * tg, band = ((u2 * 6) | 0) % 3;
        if (u2 * 37 % 1 < 0.5) { if (band === 0) x0 = a / c0; else if (band === 1) x1 = a / c1; else x2 = a / c2; }
        else if (band === 0) x3 = a / c0; else if (band === 1) x4 = a / c1; else x5 = a / c2;
      }
      l0 += c0 * b0; b0 += c0 * (x0 - l0 - q0 * b0); l1 += c1 * b1; b1 += c1 * (x1 - l1 - q1 * b1); l2 += c2 * b2; b2 += c2 * (x2 - l2 - q2 * b2);
      l3 += c0 * b3; b3 += c0 * (x3 - l3 - q0 * b3); l4 += c1 * b4; b4 += c1 * (x4 - l4 - q1 * b4); l5 += c2 * b5; b5 += c2 * (x5 - l5 - q2 * b5);
      const tL = b0 + b1 + b2, tR = b3 + b4 + b5;
      // wet tyres: the tread's hiss, and the spray drumming low in the arches and on the floor
      wlo += wc * wbd; wbd += wc * ((n1 + n2) * 0.7 - wlo - 1.2 * wbd);
      wl1 += (n2 - wl1) * wlc; wl2 += (wl1 - wl2) * wlc;
      const w = wbd * wg + wl2 * wlg * 3;
      const sl = hbL * hg + tL + w, sr = hbR * hg + tR + w;
      mL[i] += sl; mR[i] += sr; mS[i] += (hbL + hbR) * hg * 0.3 + w * 0.15;
    }
    seed = sd; rhLoL = hlL; rhBdL = hbL; rhLoR = hlR; rhBdR = hbR; wtLo = wlo; wtBd = wbd; wtLp = wl1; wtLp2 = wl2;
    rtLo[0] = l0; rtLo[1] = l1; rtLo[2] = l2; rtLo[3] = l3; rtLo[4] = l4; rtLo[5] = l5;
    rtBd[0] = b0; rtBd[1] = b1; rtBd[2] = b2; rtBd[3] = b3; rtBd[4] = b4; rtBd[5] = b5;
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
    let sd = seed, e = tvEnv[k], p1 = tvLp1[k], p2 = tvLp2[k], p3 = tvLp3[k], cr = tvCr[k], hp = tvHp[k];
    const de = (target - e) / (m - i), crd = tvCrD[k], norm = 2.2 / Math.sqrt(c);
    for (; i < m; i++) {
      sd = (Math.imul(sd, 1664525) + 1013904223) | 0; const n = sd * NZ;
      p1 += (n - p1) * c; p2 += (p1 - p2) * c; p3 += (p2 - p3) * c * 0.5;
      e += de;
      hp += (n - hp) * 0.25;
      let s = (p2 * 0.7 + p3 * 1.6) * e * norm;
      if (cr > 1e-4) { s += (n - hp) * cr * (1 - 0.6 * cab); cr *= crd; }
      mL[i] += s * gL; mR[i] += s * gR; mS[i] += s * g * 0.5;
    }
    seed = sd; tvEnv[k] = e; tvLp1[k] = p1; tvLp2[k] = p2; tvLp3[k] = p3; tvCr[k] = cr; tvHp[k] = hp;
    tvT[k] = t + m * isr;
    if (tvT[k] > tvDur[k] + 3 && e < 1e-3) { tvOn[k] = 0; tvN--; }
  }

  const softClip = (x) => {
    if (x > 0.855) { const u = (x - 0.855) * 10; return 0.855 + 0.065 * u / (1 + u); }
    if (x < -0.855) { const u = (-x - 0.855) * 10; return -0.855 - 0.065 * u / (1 + u); }
    return x;
  };
  // reverb (diffused 4-line FDN), valley echo, master low cut, bus compressor, true-peak limiter
  function outputBlock(outL, outR, i0, m) {
    let w = rvW, aw = apW, d0 = rvD0, d1 = rvD1, d2 = rvD2, d3 = rvD3, vw = vaW, vl = vaLp;
    let a1L = h1L, a1Lx = h1Lx, a2L = h2L, a2Lx = h2Lx, a1R = h1R, a1Rx = h1Rx, a2R = h2R, a2Rx = h2Rx;
    let ce = cpEnv, cg = cpG, lw = laW, le = lmEnv, lh = lmHold, lg = lmG, q1L = tp1L, q2L = tp2L, q3L = tp3L, q1R = tp1R, q2R = tp2R, q3R = tp3R;
    const L0 = RVLEN[0], L1 = RVLEN[1], L2 = RVLEN[2], L3 = RVLEN[3], g0 = rvG[0], g1_ = rvG[1], g2_ = rvG[2], g3_ = rvG[3];
    const vg = vaG, ms = master, dnn = dn, dmp = rvDamp, ro = rvOut;
    const cgi = (cpGT - cg) / m;
    for (let i = 0; i < m; i++) {
      // diffusion: two allpasses, then the feedback network
      let x = mS[i];
      const z1 = ap1[(aw - APL1) & APM], u1 = x + 0.6 * z1; ap1[aw] = u1; x = z1 - 0.6 * u1;
      const z2 = ap2[(aw - APL2) & APM], u2 = x + 0.55 * z2; ap2[aw] = u2; x = z2 - 0.55 * u2;
      aw = (aw + 1) & APM;
      d0 += (rv0[(w - L0) & RVM] - d0) * dmp; d1 += (rv1[(w - L1) & RVM] - d1) * dmp;
      d2 += (rv2[(w - L2) & RVM] - d2) * dmp; d3 += (rv3[(w - L3) & RVM] - d3) * dmp;
      const hs = (d0 + d1 + d2 + d3) * 0.5;
      rv0[w] = x + (d0 - hs) * g0; rv1[w] = x + (d1 - hs) * g1_; rv2[w] = x + (d2 - hs) * g2_; rv3[w] = x + (d3 - hs) * g3_;
      w = (w + 1) & RVM;
      // the valley: a late, dull, diffuse return
      const v1 = vaBuf[(vw - vaD1) & VAM], v2 = vaBuf[(vw - vaD2) & VAM];
      vl += (v1 * 0.7 + v2 * 0.5 - vl) * vaC;
      vaBuf[vw] = mS[i] + mE[i] * 0.4; vw = (vw + 1) & VAM;
      let xl = (mL[i] + (d0 + d2) * ro + vl * vg) * ms, xr = (mR[i] + (d1 + d3) * ro + vl * vg * 0.8) * ms;
      // low cut: two one-pole high-passes (24 Hz)
      a1L = hpK * (a1L + xl - a1Lx); a1Lx = xl; a2L = hpK * (a2L + a1L - a2Lx); a2Lx = a1L;
      a1R = hpK * (a1R + xr - a1Rx); a1Rx = xr; a2R = hpK * (a2R + a1R - a2Rx); a2Rx = a1R;
      xl = a2L + dnn; xr = a2R + dnn;
      // bus compressor (gain computed per block, ramped here)
      ce += ((xl * xl + xr * xr) * 0.5 - ce) * cpK;
      cg += cgi;
      xl *= cg; xr *= cg;
      // look-ahead limiter on the inter-sample peak estimate (half-sample cubic interpolation)
      const mlp = (-q3L + 9 * q2L + 9 * q1L - xl) * 0.0625, mrp = (-q3R + 9 * q2R + 9 * q1R - xr) * 0.0625;
      q3L = q2L; q2L = q1L; q1L = xl; q3R = q2R; q2R = q1R; q1R = xr;
      let pk = xl < 0 ? -xl : xl;
      const b1 = xr < 0 ? -xr : xr, b2 = mlp < 0 ? -mlp : mlp, b3 = mrp < 0 ? -mrp : mrp;
      if (b1 > pk) pk = b1; if (b2 > pk) pk = b2; if (b3 > pk) pk = b3;
      if (pk >= le) { le = pk; lh = LA; } else if (lh > 0) lh--; else le = pk + (le - pk) * lmRel;
      const gt = le > CEIL ? CEIL / le : 1;
      lg += (gt - lg) * (gt < lg ? lmAtt : lmRelG);
      laL[lw] = xl; laR[lw] = xr;
      let l = laL[(lw - LA) & LAM] * lg, r = laR[(lw - LA) & LAM] * lg;
      lw = (lw + 1) & LAM;
      outL[i0 + i] = softClip(l); outR[i0 + i] = softClip(r);
    }
    rvW = w; apW = aw; rvD0 = d0; rvD1 = d1; rvD2 = d2; rvD3 = d3; vaW = vw; vaLp = vl;
    h1L = a1L; h1Lx = a1Lx; h2L = a2L; h2Lx = a2Lx; h1R = a1R; h1Rx = a1Rx; h2R = a2R; h2Rx = a2Rx;
    cpEnv = ce; cpG = cg; laW = lw; lmEnv = le; lmHold = lh; lmG = lg; tp1L = q1L; tp2L = q2L; tp3L = q3L; tp1R = q1R; tp2R = q2R; tp3R = q3R;
    // compressor gain for the next block: 2.2:1 above -17 dBFS RMS, at most 7 dB of reduction
    const lvl = 10 * Math.log10(ce + 1e-12), over = lvl + 17;
    const tgt = over > 0 ? Math.pow(10, -Math.min(7, over * (1 - 1 / 2.2)) / 20) : 1;
    cpGT = cpG + (tgt - cpG) * (tgt < cpG ? cpAtt : cpRel);
  }

  function run(outL, outR, i0, m) {
    for (let i = 0; i < m; i++) { mL[i] = 0; mR[i] = 0; mS[i] = 0; mE[i] = 0; }
    if (engOn) engineBlock(m);
    worldBlock(m);
    if (gvG > 1e-4) gravelBlock(m);
    if (slipOn) slipBlock(m);
    if (crG > 1e-5) crowdBlock(m);
    if (rnOn) rainBlock(m);
    if (tvN > 0) for (let k = 0; k < TV; k++) if (tvOn[k]) thunderBlock(k, m);
    for (let r = 0; r < NR; r++) if (rOn[r]) rivalBlock(r, m);
    rDW = (rDW + m) & RDM;
    if (osN > 0) for (let k = 0; k < NS; k++) if (osAct[k]) shotBlock(k, m);
    reflectBlock(m);
    outputBlock(outL, outR, i0, m);
  }

  return {
    setParams(p) {
      const n = Math.min(p.length, L.COUNT);
      for (let i = 0; i < n; i++) { const x = p[i]; if (x === x) P[i] = x; }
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
      else if (code === L.EV_SHIFT) { const up = a > 0.5; shiftEvDir = up ? 1 : -1; shiftCutT = up ? 0.024 : 0.036; if (S[L.RUN] > 0.01) clunk(up); }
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

export { paramLayout, createKernel };
