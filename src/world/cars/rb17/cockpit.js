// Procedural RB17 two-seat cockpit interior, monocoque structural tub, tactile rotary switch spine,
// dual CFRP seats with cushions/harnesses, and rigged butterfly steering wheel with live OLED & shift LEDs.
import { ZONE } from '../../carslot.js';
import { TAU, clamp, lerp, sstep5, vAdd, vSub, vScale, vLerp, vNorm, linspace, analyticSurface, emitSurface, emitSweep, emitRevolve, emitThickSurface } from './cad.js';
import { PKG, greenhouseEdge } from './package.js';

// Emit an oriented box in Car Frame [s, w, h] (hard edges for crisp interior mechanical parts)
function addBox(mesh, s0, s1, w0, w1, h0, h1, zone, ao = 0.7, part = 0) {
  const face = (pts, n) => {
    const a = mesh.v(pts[0], n, zone, ao, 0, 0, part);
    const b = mesh.v(pts[1], n, zone, ao, 0, 0, part);
    const c = mesh.v(pts[2], n, zone, ao, 0, 0, part);
    const d = mesh.v(pts[3], n, zone, ao, 0, 0, part);
    mesh.quad(a, b, c, d);
  };
  face([[s0, w0, h1], [s1, w0, h1], [s1, w1, h1], [s0, w1, h1]], [0, 0, 1]);
  face([[s0, w0, h0], [s0, w1, h0], [s1, w1, h0], [s1, w0, h0]], [0, 0, -1]);
  face([[s0, w1, h0], [s0, w1, h1], [s1, w1, h1], [s1, w1, h0]], [0, 1, 0]);
  face([[s0, w0, h0], [s1, w0, h0], [s1, w0, h1], [s0, w0, h1]], [0, -1, 0]);
  face([[s1, w0, h0], [s1, w1, h0], [s1, w1, h1], [s1, w0, h1]], [1, 0, 0]);
  face([[s0, w0, h0], [s0, w0, h1], [s0, w1, h1], [s0, w1, h0]], [-1, 0, 0]);
}

// Structural nose box, cockpit floor, sills, firewall and rear drivetrain housing.
function addMonocoqueAndTub(mesh) {
  // 1. Nose crash box, chassis core and the gearbox tail ahead of the tow fixture.
  const gearboxShoulder = PKG.sRear + .085, gearboxTip = PKG.sRear + .365;
  const coreSurf = analyticSurface((s, v) => {
    // Half-width of structural carbon tub: narrow nose box, wider cockpit tub, slim V10/gearbox spine
    let wMax;
    if (s < -1.10) wMax = lerp(0.15, 0.34, sstep5(-2.02, -1.10, s));
    else if (s < 0.25) wMax = lerp(0.34, 0.45, Math.sin(Math.PI * clamp((s + 1.10) / 1.35, 0, 1)));
    else if (s < 1.05) wMax = lerp(0.42, 0.20, sstep5(0.25, 1.05, s));
    else wMax = lerp(0.20, 0.14, sstep5(1.05, 2.28, s));

    // The gearbox closes around the drivetrain forward of the open space in
    // 007 and 009. Its underside clears the rising tunnel roof.
    const tail = clamp((s - gearboxShoulder) / (gearboxTip - gearboxShoulder), 0, 1);
    const radius = Math.sqrt(Math.max(0, 1 - tail * tail));
    const neck = sstep5(0, 1, tail);
    wMax = lerp(wMax, .060, neck) * radius;
    const hBot = (s < -1.45 ? lerp(0.22, 0.14, sstep5(-2.02, -1.45, s)) : lerp(.14, .26, sstep5(1.35, 2.28, s)))
      + .055 * neck;
    const hTop = s < -1.10 ? lerp(0.46, 0.56, sstep5(-2.02, -1.10, s))
      : (s < 0.25 ? 0.52 : lerp(0.56, 0.48, sstep5(0.25, 2.28, s)));

    // Wrap v in [0, 1] from bottom centre (0) -> side wall (0.5) -> top centre (1)
    const ang = -Math.PI * 0.5 + Math.PI * v;
    const c = Math.cos(ang), sn = Math.sin(ang);
    const exp = 0.62;
    const w = wMax * Math.pow(Math.max(0, c), exp);
    const centreH = lerp(.5 * (hBot + hTop), .386, neck);
    const h = centreH + .5 * (hTop - hBot) * radius * Math.sign(sn) * Math.pow(Math.abs(sn), exp);
    return [s, w, h];
  });
  // Emit only outside cockpit cabin (fore nose box & aft engine/gearbox casing) so cockpit interior stays open
  const section = linspace(0, 1, 16);
  const nose = linspace(-2.02, -1.117, 18);
  const gearbox = [...linspace(.302, gearboxShoulder, 28).slice(0, -1),
    ...linspace(0, Math.PI / 2, 21).map(t => lerp(gearboxShoulder, gearboxTip, Math.sin(t)))];
  for (const [stations, ao] of [[nose, .40], [gearbox, .38]]) {
    emitSurface(mesh, coreSurf, stations, section, { zone: ZONE.CARBON, ao });
    const faces = [[stations[0], -1]];
    if (stations === nose) faces.push([stations.at(-1), 1]);
    for (const [s, sign] of faces) {
      const start = mesh.vertexCount, first = mesh.i.length, n = [sign, 0, 0];
      const rim = section.map(v => coreSurf.frame(s, v).p);
      const center = mesh.v(vLerp(rim[0], rim.at(-1), .5), n, ZONE.CARBON, ao);
      const ring = rim.map(p => mesh.v(p, n, ZONE.CARBON, ao));
      for (let i = 1; i < ring.length; i++) {
        if (sign > 0) mesh.tri(center, ring[i - 1], ring[i]);
        else mesh.tri(center, ring[i], ring[i - 1]);
      }
      mesh.mirrorRange(start, first);
    }
  }

  // 2. Stepped lower cockpit inner tub (floor + inner sills + curved bulkhead)
  const floorSurf = analyticSurface((u, v) => {
    const s = lerp(-1.42, 0.22, u);
    const wEdge = Math.max(0.18, greenhouseEdge(s).w - 0.03);
    const hFloor = 0.21 + 0.04 * sstep5(-0.85, -1.42, s);
    // v in [0..0.65] = flat tub floor, [0.65..1] = curving inner sill rising to beltline
    if (v <= 0.65) {
      const t = v / 0.65;
      const w = wEdge * 0.85 * t;
      return [s, w, hFloor];
    }
    const t = (v - 0.65) / 0.35;
    const w = lerp(wEdge * 0.85, wEdge, sstep5(0, 1, t));
    const h = lerp(hFloor, greenhouseEdge(s).h - 0.02, t);
    return [s, w, h];
  });
  const flipFloor = floorSurf.frame(0.5, 0.2).n[2] < 0;
  emitSurface(mesh, floorSurf, linspace(0, 1, 22), linspace(0, 1, 16), { zone: ZONE.CARBON, ao: 0.45, mirror: true, flip: flipFloor });

  // 3. Upholstered rear engine firewall bulkhead (s = 0.20)
  const fwSurf = analyticSurface((u, v) => {
    const h = lerp(0.21, 0.90, u);
    const wMax = lerp(0.45, 0.28, sstep5(0.50, 0.90, h));
    const s = 0.22 - 0.04 * sstep5(0.21, 0.85, h);
    return [s, wMax * v, h];
  });
  const flipFw = fwSurf.frame(0.5, 0.5).n[0] > 0; // face forward (-s) toward driver
  emitSurface(mesh, fwSurf, linspace(0, 1, 14), linspace(0, 1, 14), { zone: ZONE.TRIM, ao: 0.42, mirror: true, flip: flipFw });

  // 4. Anti-glare dash scuttle & twin shaded instrument brows (s = -1.42 to -0.68)
  const dashSurf = analyticSurface((u, v) => {
    const s = lerp(-1.40, -0.70, u);
    const ge = greenhouseEdge(s);
    const wMax = Math.max(0.12, ge.w - 0.03);
    const w = wMax * v;
    const hBase = lerp(0.56, 0.665, sstep5(0, 1, u));
    // Twin subtle brow arches over driver & passenger
    const brow = 0.028 * sstep5(0.65, 1.0, u) * Math.exp(-Math.pow((w - 0.203) / 0.12, 2));
    return [s, w, hBase + brow];
  });
  const flipDash = dashSurf.frame(0.5, 0.5).n[2] < 0;
  emitSurface(mesh, dashSurf, linspace(0, 1, 16), linspace(0, 1, 16), { zone: ZONE.TRIM, ao: 0.55, mirror: true, flip: flipDash });
  // Vertical dash knee face dropping down at s = -0.70
  addBox(mesh, -0.73, -0.70, -0.42, 0.42, 0.48, 0.66, ZONE.TRIM, 0.45);

  // 5. Iconic central tactile aluminium rotary switch spine (Top Gear 014 & 015!)
  const spinePts = linspace(0, 1, 8).map((t) => [lerp(-0.655, -0.705, t), -0.008, lerp(0.525, 0.688, t)]);
  emitSweep(mesh, spinePts, (_, phi) => [0.018 * Math.cos(phi), 0.024 * Math.sin(phi)], {
    nSect: 14, zone: ZONE.METAL, ao: 0.78, mirror: false,
  });
  // 5 stacked machined rotary dials with knurled bezels
  for (let k = 0; k < 5; k++) {
    const t = (k + 0.5) / 5;
    const c = [lerp(-0.650, -0.695, t), -0.008, lerp(0.545, 0.672, t)];
    const r = k === 4 ? 0.013 : 0.010;
    emitRevolve(mesh, c, 's', [
      { r: 0.001, a: 0.0, sharp: true },
      { r: r * 1.18, a: 0.0, sharp: true },
      { r: r * 1.18, a: 0.009, sharp: true },
      { r: r * 0.85, a: 0.010, sharp: true },
      { r: r * 0.85, a: 0.017, sharp: true },
      { r: 0.001, a: 0.017, sharp: true },
    ], 16, { zone: k === 4 ? ZONE.ALLOY : ZONE.TRIM, ao: 0.85, mirror: false });
  }
}

// Sculpted CFRP bucket seat + Alcantara cushions + 4-point shoulder harness (centered at wCenter)
function addBucketSeat(mesh, wCenter) {
  // Parametric bucket shell: u in [0, 1] from front knee bolster -> seat pan -> reclined backrest -> headrest
  const seatSurf = analyticSurface((u, v) => {
    // Side profile (s, h) along u
    let s, h;
    if (u < 0.45) {
      const t = u / 0.45;
      s = lerp(-0.74, -0.32, t);
      h = 0.255 + 0.075 * Math.sin(Math.PI * Math.pow(1 - t, 1.3)) * (1 - 0.4 * t);
    } else {
      const t = (u - 0.45) / 0.55;
      s = lerp(-0.32, 0.06, t);
      h = lerp(0.265, 0.84, Math.pow(t, 0.92));
    }
    // Cross-section bolster curve: v in [-1, 1]
    const halfW = lerp(0.165, 0.145, sstep5(0.45, 0.90, u)) * (1 - 0.35 * sstep5(0.84, 1.0, u));
    const bolsterDepth = lerp(0.065, 0.085, Math.sin(Math.PI * u)) * (1 - 0.65 * sstep5(0.85, 1.0, u));
    const w = wCenter + halfW * v;
    const cup = bolsterDepth * v * v;
    // Cup forward on backrest, upward on pan
    const sOut = s - cup * sstep5(0.35, 0.65, u);
    const hOut = h + cup * (1 - sstep5(0.35, 0.65, u));
    return [sOut, w, hOut];
  });
  const flipSeat = seatSurf.frame(0.2, 0).n[2] < 0;
  emitThickSurface(mesh, seatSurf, linspace(0, 1, 22), linspace(-1, 1, 16), 0.008, {
    zone: (u, v) => (Math.abs(v) < 0.72 && u > 0.08 && u < 0.94 ? ZONE.TRIM : ZONE.CARBON),
    ao: (u) => lerp(0.42, 0.68, u),
    mirror: false, flip: flipSeat,
  });

  // Shoulder harness straps (two clean dark webbing strips)
  for (const dw of [-0.068, 0.068]) {
    const strap = linspace(0, 1, 10).map((t) => [
      lerp(-0.36, -0.04, t) - 0.015,
      wCenter + dw * lerp(0.55, 1.0, t),
      lerp(0.31, 0.70, t) + 0.012,
    ]);
    emitSweep(mesh, strap, (_, phi) => [0.004 * Math.cos(phi), 0.022 * Math.sin(phi)], {
      nSect: 8, zone: ZONE.TRIM, ao: 0.62, mirror: false,
    });
  }
  // Harness cam-lock buckle
  emitRevolve(mesh, [-0.37, wCenter, 0.31], 'h', [
    { r: 0.001, a: 0.008, sharp: true }, { r: 0.024, a: 0.008, sharp: true },
    { r: 0.024, a: -0.008, sharp: true }, { r: 0.001, a: -0.008, sharp: true },
  ], 14, { zone: ZONE.METAL, ao: 0.75, mirror: false });
}

// Sculpted F1/RB17 butterfly steering wheel (rigged as PART.STEER_WHEEL) with OLED display & 17-LED shift arc
function addSteeringWheel(mesh) {
  const part = PKG.PART.STEER_WHEEL;
  // Driver sits left (w = -0.203), wheel tilted 18 deg back to face driver's eyes
  const hubS = -0.585, hubW = -0.203, hubH = 0.630;
  const tilt = 18 * Math.PI / 180;
  const ct = Math.cos(tilt), st = Math.sin(tilt);
  // Local wheel coords (lw = right across wheel, lh = up face, ld = toward driver +s) -> Car Frame [s, w, h]
  const toCar = (lw, lh, ld) => [
    hubS - lh * st + ld * ct,
    hubW + lw,
    hubH + lh * ct + ld * st,
  ];
  const dirCar = (lw, lh, ld) => [
    -lh * st + ld * ct,
    lw,
    lh * ct + ld * st,
  ];

  // 1. Sculpted closed carbon handgrip & upper/lower bridge (swept ergonomic rim loop!)
  const rimPts = [];
  const N = 48;
  for (let i = 0; i <= N; i++) {
    const a = (i / N) * TAU;
    const c = Math.cos(a), s = Math.sin(a);
    // Butterfly rectangle-oval profile: 296 mm wide (+/-0.148), 178 mm tall (-0.088..+0.090)
    const exp = 0.58;
    const lw = 0.144 * Math.sign(c) * Math.pow(Math.abs(c), exp);
    let lh = 0.084 * Math.sign(s) * Math.pow(Math.abs(s), exp);
    // Slight inward pinch on upper/lower horizontal bridges
    if (Math.abs(c) < 0.5) lh *= 0.94;
    rimPts.push(toCar(lw, lh, 0));
  }
  emitSweep(mesh, rimPts, (t, phi) => {
    const a = t * TAU;
    // Thicker ergonomic rubberized side grips, flatter carbon top/bottom bridges
    const isGrip = Math.pow(Math.abs(Math.cos(a)), 1.5);
    const rw = lerp(0.011, 0.016, isGrip);
    const rd = lerp(0.012, 0.019, isGrip);
    return [rd * Math.cos(phi), rw * Math.sin(phi)];
  }, { nSect: 14, zone: ZONE.TRIM, ao: 0.72, part, mirror: false, capStart: false, capEnd: false });

  // 2. Central carbon face plate & button wings
  const plateSurf = analyticSurface((u, v) => {
    const lw = lerp(-0.118, 0.118, u);
    const lh = lerp(-0.062, 0.072, v) * (1 - 0.18 * Math.pow(lw / 0.118, 2));
    return toCar(lw, lh, 0);
  });
  emitThickSurface(mesh, plateSurf, linspace(0, 1, 10), linspace(0, 1, 8), 0.018, {
    zone: ZONE.CARBON, ao: 0.72, part, mirror: false,
  });

  // 3. Flush OLED live display quad (ZONE.DISPLAY -> live telemetry texture in Alpenglow!)
  const nFace = vNorm(dirCar(0, 0, 1));
  const dw = 0.046, dh = 0.042, dOff = 0.0105, dCenterH = 0.006;
  const da = mesh.v(toCar(-dw, dCenterH - dh, dOff), nFace, ZONE.DISPLAY, 1, 0, 1, part);
  const db = mesh.v(toCar( dw, dCenterH - dh, dOff), nFace, ZONE.DISPLAY, 1, 1, 1, part);
  const dc = mesh.v(toCar( dw, dCenterH + dh, dOff), nFace, ZONE.DISPLAY, 1, 1, 0, part);
  const dd = mesh.v(toCar(-dw, dCenterH + dh, dOff), nFace, ZONE.DISPLAY, 1, 0, 0, part);
  mesh.quad(da, db, dc, dd);

  // 4. Top-bridge arched shift light strip (ZONE.SHIFTLED -> live RPM LED bar in Alpenglow!)
  const ledN = 17;
  const ledW0 = -0.056, ledW1 = 0.056;
  for (let k = 0; k < ledN; k++) {
    const t0 = k / ledN, t1 = (k + 0.72) / ledN;
    const x0 = lerp(ledW0, ledW1, t0), x1 = lerp(ledW0, ledW1, t1);
    const y0 = 0.077 + 0.004 * (1 - Math.pow(x0 / 0.056, 2));
    const y1 = 0.077 + 0.004 * (1 - Math.pow(x1 / 0.056, 2));
    const la = mesh.v(toCar(x0, y0 - 0.003, dOff + 0.001), nFace, ZONE.SHIFTLED, 1, 0, 0, part);
    const lb = mesh.v(toCar(x1, y1 - 0.003, dOff + 0.001), nFace, ZONE.SHIFTLED, 1, 0, 0, part);
    const lc = mesh.v(toCar(x1, y1 + 0.003, dOff + 0.001), nFace, ZONE.SHIFTLED, 1, 0, 0, part);
    const ld = mesh.v(toCar(x0, y0 + 0.003, dOff + 0.001), nFace, ZONE.SHIFTLED, 1, 0, 0, part);
    mesh.quad(la, lb, lc, ld);
  }

  // 5. Sealed thumb switches, rotary dials, shift paddles, and telescopic steering column
  for (const sgn of [-1, 1]) {
    for (const [bx, by, z] of [[0.088, 0.030, ZONE.ACCENT], [0.098, 0.008, ZONE.PAINT], [0.086, -0.016, ZONE.METAL], [0.068, 0.048, ZONE.METAL]]) {
      const p0 = toCar(sgn * bx, by, 0.009), p1 = toCar(sgn * bx, by, 0.015);
      emitSweep(mesh, [p0, p1], (_, phi) => [0.0055 * Math.cos(phi), 0.0055 * Math.sin(phi)], {
        nSect: 8, zone: z, ao: 0.85, part, mirror: false,
      });
    }
    // Carbon shift paddle behind wheel
    const padSurf = analyticSurface((u, v) => toCar(sgn * lerp(0.055, 0.118, u), lerp(-0.025, 0.038, v), -0.032));
    emitThickSurface(mesh, padSurf, [0, 0.5, 1], [0, 0.5, 1], 0.004, { zone: ZONE.CARBON, ao: 0.6, part, mirror: false });
  }
  // Quick-release hub & steering column (stationary column + rotating QR hub)
  emitSweep(mesh, [toCar(0, 0, -0.045), toCar(0, 0, -0.009)], (_, phi) => [0.028 * Math.cos(phi), 0.028 * Math.sin(phi)], {
    nSect: 14, zone: ZONE.METAL, ao: 0.65, part, mirror: false,
  });
  emitSweep(mesh, [toCar(0, 0, -0.22), toCar(0, 0, -0.045)], (_, phi) => [0.018 * Math.cos(phi), 0.018 * Math.sin(phi)], {
    nSect: 12, zone: ZONE.METAL, ao: 0.5, part: PKG.PART.BODY, mirror: false,
  });

  // Return MODEL-frame anchors [x=w, y=h, z=s] for Alpenglow's steering rig & live wheel display!
  const toModel = (p) => [p[1], p[2], p[0]];
  const cDisp = toModel(toCar(0, dCenterH, dOff));
  const rDisp = toModel(dirCar(dw, 0, 0));
  const uDisp = toModel(dirCar(0, dh, 0));
  const colAxis = toModel(vNorm(dirCar(0, 0, -1)));
  return {
    hub: toModel([hubS, hubW, hubH]),
    column: colAxis,
    display: { centre: cDisp, right: rDisp, up: uDisp },
    shiftLights: [hubW + ledW0, hubW + ledW1],
  };
}

function addCockpit(mesh) {
  addMonocoqueAndTub(mesh);
  addBucketSeat(mesh, -0.203);  // Driver (left)
  addBucketSeat(mesh,  0.203);  // Passenger (right)
  return addSteeringWheel(mesh);
}

export { addCockpit };
