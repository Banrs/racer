// CAR SLOT — where the real car model plugs in.
//
// Each car is drawn from a CarModel picked from the catalog (main.js initCars: the imported models of
// world/carassets.js, when the build has them, then the prototype). Until the real model is ready, the simple stand-in
// built by buildStandInCar() is the prototype.
//
// CarModel — lengths in metres, MODEL frame: origin at the midpoint of the wheelbase, on the ground at static ride
// height; +X right, +Y up, -Z forward (the same frame the physics uses, see src/sim/params.js):
// {
//   body:  { positions: Float32Array [x,y,z, ...], normals: Float32Array [x,y,z, ...], zones: Uint8Array (one ZONE per
//            vertex; a triangle takes the zone of its FIRST vertex), ao: Float32Array (0..1 per vertex, optional),
//            indices: Uint32Array, uvs: Float32Array [u,v, ...] (optional) },
//   wheel: { ...same fields... }   one wheel, centred on its axle: axle along X, outer face toward +X. The renderer
//                                  turns it around for the left side and spins/steers it.
//   wheelRear: { ...same fields... } OPTIONAL rear wheel; defaults to wheel
//   dims:  { wheelbase, trackF, trackR, wheelRadius, wheelRadiusR, length, width, height }
//          Set dims.useForPhysics to take the simulation's wheelbase, tracks and tyre radii from these dimensions.
//          Optional camberF / camberR in radians (negative = top inboard). For an unloaded tyre mesh, set
//          tyreContact to form the footprint at wheelRadius / wheelRadiusR below the hub after spin and camber.
//   anchors: {
//     headlights: [[x,y,z], ...],      lamp positions (light is cast along -Z); empty on F1
//     taillights: [[x,y,z], [x,y,z]],
//     exhausts:   [[x,y,z], ...],       backfire flashes
//     chase:  [x,y,z],                  point the chase camera looks at
//     bonnet: [x,y,z],                  eye point of the bonnet camera (optional: without it the view is skipped)
//     tcam:   [x,y,z],                  OPTIONAL eye point on the F1 centreline roll-hoop pod or the Le Mans roof;
//                                       tcamPitch (rad), tcamFov (deg)
//     wingcam: [x,y,z],                 OPTIONAL F1 nose/front-wing mount, ahead of the front axle;
//                                       wingcamPitch (rad), wingcamFov (deg)
//     driverEye: [x,y,z],               OPTIONAL fitted neutral eye shared by the camera and driver.
//                                       cockpitPitch (rad) and cockpitFov (deg) apply directly.
//     cockpit: [x,y,z],                 Legacy seat reference with a class-specific sightline offset.
//     neck: [x,y,z],                    OPTIONAL F1 driver's head rotation pivot at the top of the neck
//     wheelDisplay: { centre, right, up }   OPTIONAL the steering wheel's screen: its centre and its half extents to
//                                       the right and up (vectors, metres). Triangles of ZONE.DISPLAY inside that
//                                       rectangle show the live display image (ui/onboard.js draws it).
//     shiftLights: [x0, x1],            OPTIONAL span of the ZONE.SHIFTLED strip along X (they fill left to right)
//   }
//   articulations: [ ... ]              OPTIONAL rigged parts driven by the active aero or the rig channels, see below
//   interiorHide: [partId, ...]         OPTIONAL parts hidden from the cockpit camera
//   headPart, haloPart                  OPTIONAL F1 part ids (4 = head, 5 = halo)
//   textures: { livery, detail }       OPTIONAL ImageBitmaps: linear RGBA weights and sRGB detail albedo
//   interiorCut: true                   OPTIONAL closed-cockpit model: for the car the cockpit camera sits in, ZONE.GLASS
//                                       is not drawn and the shell is shaded from the inside (dark trim)
// }
// ZONE picks the material of a triangle; the two livery colours of each team are applied to PAINT and ACCENT.
//
// AERO CHANNELS — the car's active aerodynamics, published per car every frame (the sim's Car.aero, interpolated into
// the render state as rs.aero by Car.sampleRender(); the renderer copies them into each car's instance data):
//   frontFlap  0..1  front wing flap angle. 1 = maximum attack (high downforce: rest, cornering, braking),
//                    0 = fully trimmed flat. Above 240 km/h it falls progressively so the downforce stays at 1,700 kg.
//   rearWing   0..1  rear wing flap angle, same meaning (1 = maximum attack, 0 = flat / low drag).
//   airBrake   0..1  rear flap swung up past maximum attack to its stall angle under heavy braking at speed
//                    (1 = fully deployed). Add it on top of rearWing for the rear flap's angle.
//   lowDrag    0..1  how much of the current trim is the straight-line low-drag mode (flat out on a straight above
//                    200 km/h). For an indicator or a DRS-style slot gap; the flap angles above already include it.
//   (also in rs.aero: trim 0..1, the common wing trim, = 1 - frontFlap.)
// The actuators are rate-limited in the sim (full travel in ~0.35 s), so the channels are smooth; map them linearly.
//
// RIGGED PARTS: tag the vertices of each moving part in body.parts (Uint8Array, one PART ID per vertex: 0 = rigid
// body, 1..255 = a part), and describe how each part moves:
//   articulations: [{ part, channel, pivot: [x,y,z], axis: [x,y,z], angle: [atZero, atOne] }, ...]
// The renderer rotates the part's vertices (and normals) about `axis` through `pivot` (MODEL frame, metres) by
//   mix(angle[0], angle[1], channel value)  radians, right-handed about the axis;
// several entries on the same part are applied in order (their angles add when they share an axis). `channel` is one of
// AERO_CHANNELS or RIG_CHANNELS (below). Rotation about +X (axis [1,0,0]) by a positive angle lowers a point that lies behind the pivot (+Z).
// Example (the stand-in below: rear wing element pivoting at mid-chord, flattening by 0.16 rad when trimmed and
// swinging its trailing edge up 0.55 rad as an air brake):
//   body.parts: 1 on the wing element's vertices, 0 elsewhere
//   articulations: [
//     { part: 1, channel: 'rearWing', pivot: [0, 0.98, 2.2], axis: [1, 0, 0], angle: [0.16, 0] },
//     { part: 1, channel: 'airBrake', pivot: [0, 0.98, 2.2], axis: [1, 0, 0], angle: [0, -0.55] },
//   ]
// A front flap would be the same with channel 'frontFlap' and its own part id and pivot. Without articulations the
// body is drawn rigid, as before.
// SLIDES (the suspension rig): an entry with `offset` instead of pivot/axis/angle moves the part's vertices by
//   offset * channel value   (offset per unit of the channel; with power: 2 by offset * value^2)
// and, given `from` and `to` (MODEL frame), only by that times w = saturate(dot(p - from, to - from) / |to - from|^2):
// 0 at the inboard mounting, 1 at the outboard joint, a straight shear in between (normals corrected). The wheel
// is drawn rising straight up by comp and turning about the vertical through its centre, so each corner's upright
// group slides by [0, 1, 0] * compXX (and turns by angle [0, -1] about [0, 1, 0] through the hub with steer), and
// every member is sheared so its outboard joint follows the upright exactly while its chassis end stays put:
//   { part, channel: 'compFR', offset: [0, 1, 0], from: [inboard pivot or hinge foot], to: [outboard joint] }
//   { part, channel: 'steer', offset: [-rz, 0, rx], from, to }  and  { ..., power: 2, offset: [-rx / 2, 0, -rz / 2] }
// with r = joint - hub, the first two terms of the wheel's turn at the joint.

const AERO_CHANNELS = ['frontFlap', 'rearWing', 'airBrake', 'lowDrag'];

// RIG CHANNELS — per-car values beside the aero channels, for parts that follow the driver, the engine and the
// suspension (three vectors in each car's instance data, see render/cars.js):
//   steer     road-wheel angle (rad, + right): a steering wheel turns by a ratio of it (angle: [0, ratio])
//   rpm       rs.rpmN: engine speed / redline (shift lights); Car.sampleRender sets the shift point rs.rpmShiftN
//             (shiftUpRpm / redline) on this scale
//   interior  1 on the car the cockpit camera sits in, else 0
//   lamp      rs.lamp: 0 off, 1 steady, 3 one flash every second, 4 two flashes every second
//   compFL, compFR, compRL, compRR   suspension compression from static (m, + = wheel up toward the body); used
//             unscaled in metres (a slide's offset is per metre)
//   passengerDoor   rs.passengerDoor: right door 0 shut .. 1 open
//   mode      rs.mode, or signed sweep [-1,1] on a car with a windscreen wiper
//   wiper     windscreen wiper phase (rad), integrated by Cars.prepare; not for model rigs
//   x0        rs.hazard: 0 mirror lights off, 1 amber flash (~2 Hz)
//   door      rs.door: 0 shut .. 1 fully open (the driver's door in the Le Mans start, see race.doorOpen)
const RIG_CHANNELS = ['steer', 'rpm', 'interior', 'lamp', 'compFL', 'compFR', 'compRL', 'compRR', 'passengerDoor', 'wiper', 'x0', 'door'];

function partBounds(mesh, part) {
  if (!(part > 0) || !mesh?.parts) return null;
  const { positions, parts } = mesh;
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < parts.length; i++) {
    if (parts[i] !== part) continue;
    for (let k = 0; k < 3; k++) {
      const x = positions[i * 3 + k];
      min[k] = Math.min(min[k], x); max[k] = Math.max(max[k], x);
    }
  }
  return min[0] < Infinity ? { min, max } : null;
}

function driverHeadRig(model) {
  if (model.class !== 'f1') return null;
  const part = model.headPart ?? 4, neck = model.anchors?.neck;
  if (part > 0 && neck) return { part, neck };
  // The first F1 imports tag the helmet but have no neck anchor. Use the base of that helmet.
  const bounds = partBounds(model.body, part);
  if (!bounds) return null;
  const { min, max } = bounds;
  return { part, neck: [(min[0] + max[0]) * 0.5, min[1], (min[2] + max[2]) * 0.5] };
}

const ZONE = {
  PAINT: 0,       // main body colour (clear-coated; the livery pattern may tint parts of it with the accent colour)
  ACCENT: 1,      // secondary livery colour (clear-coated)
  CARBON: 2,      // bare carbon: splitter, floor, wing
  GLASS: 3,       // dark canopy glazing
  HEADLIGHT: 4,   // emissive white
  TAILLIGHT: 5,   // emissive red, brightens under braking
  TYRE: 6,
  RIM: 7,         // wheel face: spokes are drawn procedurally between radius 0.07 and 0.21 m, brake glow shows through
  METAL: 8,       // dark anodised metal
  DISC: 9,        // 3D carbon-ceramic brake rotor behind real wheel spokes (glows incandescent orange under braking)
  ALLOY: 10,      // real 3D forged alloy wheel rim & spokes
  TRIM: 12,       // matte black interior trim (dash, grips)
  DISPLAY: 13,    // steering-wheel screen: shows the live display image inside anchors.wheelDisplay, dim elsewhere
  SHIFTLED: 14,   // shift lights: a strip that fills left to right with rpm (green, red, blue), flashing at the limiter
  TEX: 15,        // detail atlas, dielectric
  TEXMETAL: 16,   // detail atlas, metallic
  RAINLIGHT: 17,  // red rear safety LED
  STATUSLED: 18,  // green marshal status LED
  CHROME: 19,
  HELMET: 20,     // primary livery colour modulated by the detail atlas
  MIRRORLIGHT: 21, // amber lateral safety LED
  LENS: 22,        // clear optical cover, submitted in the forward transparent pass
  TOWSTRAP: 23,    // dyed red recovery webbing
  MACHINED: 24,    // unpainted machined aluminium
  MIRROR: 11,      // the reflective face of a rear-view mirror: silvered glass (render/mirrors.js renders what it shows)
  REARVIEW: 25,    // the screen of a rear-view camera (render/mirrors.js shows the camera's picture on it)
  SUEDE: 26,       // blue-grey seat pads
  WEBBING: 27,     // woven restraint straps
  SWITCH_BLUE: 28,
  SWITCH_YELLOW: 29,
  SWITCH_GREEN: 30,
  SWITCH_CYAN: 31,
  SWITCH_RED: 32,
  DRL: 33,         // diffuse running-light guide, separate from the projection LEDs
};
// The optics of a model's mirrors (CarModel.mirrorOptics, OPTIONAL; without it every ZONE.MIRROR face is flat):
//   [{ box: [[x0,y0,z0], [x1,y1,z1]], turn: [across, up], camera }]  the entry whose MODEL-frame box holds a mirror
//   face's centre gives that face its convexity: `turn`, the radians its normal turns across its width and up its
//   height. Alternatively radius (m) specifies spherical glass. Optional aim (model-space point in metres)
//   adjusts the centre ray for the driving position. A REARVIEW face takes a camera: { pos: [x,y,z], hfov (deg), lcd: [w, h] (pixels), active: [w, h] (m), nits (peak cd/m2), contrast }.

const TAU = Math.PI * 2;
const sstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

class Geo {
  constructor() { this.p = []; this.zone = []; this.ao = []; this.i = []; this.parts = []; this.part = 0; }
  get count() { return this.zone.length; }
  v(x, y, z, zone, ao = 1) { this.p.push(x, y, z); this.zone.push(zone); this.ao.push(ao); this.parts.push(this.part); return this.zone.length - 1; }
  quad(a, b, c, d) { this.i.push(a, b, c, a, c, d); }
  tri(a, b, c) { this.i.push(a, b, c); }
  // Flip the triangles added since `from` if they face toward the reference point `c` (parts are built convex-ish).
  orient(from, c) {
    const p = this.p, ix = this.i;
    let s = 0;
    for (let t = from; t < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, d = ix[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[d] - p[a], vy = p[d + 1] - p[a + 1], vz = p[d + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      s += nx * ((p[a] + p[b] + p[d]) / 3 - c[0]) + ny * ((p[a + 1] + p[b + 1] + p[d + 1]) / 3 - c[1]) + nz * ((p[a + 2] + p[b + 2] + p[d + 2]) / 3 - c[2]);
    }
    if (s < 0) for (let t = from; t < ix.length; t += 3) { const k = ix[t + 1]; ix[t + 1] = ix[t + 2]; ix[t + 2] = k; }
  }
  // Area-weighted smooth normals; vertices are shared only where the surface should be smooth.
  build() {
    const p = this.p, ix = this.i, n = new Float32Array(p.length);
    for (let t = 0; t < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, d = ix[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[d] - p[a], vy = p[d + 1] - p[a + 1], vz = p[d + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const k of [a, b, d]) { n[k] += nx; n[k + 1] += ny; n[k + 2] += nz; }
    }
    for (let k = 0; k < n.length; k += 3) {
      const l = Math.hypot(n[k], n[k + 1], n[k + 2]) || 1;
      n[k] /= l; n[k + 1] /= l; n[k + 2] /= l;
    }
    const out = { positions: new Float32Array(p), normals: n, zones: new Uint8Array(this.zone), ao: new Float32Array(this.ao), indices: new Uint32Array(ix) };
    if (this.parts.some((x) => x)) out.parts = new Uint8Array(this.parts);
    return out;
  }
}

// Loft of super-elliptic rings along Z. st: [{ z, cx, w, y0, y1, n }] (half-width w, bottom y0, top y1, exponent n).
// zoneOf(x, y, z) picks the zone of the quad whose first corner sits there.
function loft(g, st, K, zoneOf, split = 0.36) {
  const from = g.i.length, base = g.count;
  let ax = 0, ay = 0, az = 0;
  for (const S of st) {
    const cy = S.y0 + (S.y1 - S.y0) * split, e = 2 / S.n;
    for (let k = 0; k < K; k++) {
      const a = (k / K) * TAU, c = Math.cos(a), s = Math.sin(a);
      const x = S.cx + S.w * Math.sign(c) * Math.pow(Math.abs(c), e);
      const y = cy + (s > 0 ? S.y1 - cy : cy - S.y0) * Math.sign(s) * Math.pow(Math.abs(s), e);
      g.v(x, y, S.z, zoneOf(x, y, S.z), 0.45 + 0.55 * sstep(0.06, 0.42, y));
    }
    ax += S.cx; ay += cy; az += S.z;
  }
  for (let s = 0; s + 1 < st.length; s++) for (let k = 0; k < K; k++) {
    const a = base + s * K + k, b = base + s * K + (k + 1) % K;
    g.quad(a, b, b + K, a + K);
  }
  g.orient(from, [ax / st.length, ay / st.length, az / st.length]);
  // end caps oriented individually against their neighbouring ring centre
  for (const s of [0, st.length - 1]) {
    const S = st[s], N = st[s === 0 ? 1 : s - 1], cy = S.y0 + (S.y1 - S.y0) * split, ny = N.y0 + (N.y1 - N.y0) * split;
    const fCap = g.i.length, c = g.v(S.cx, cy, S.z, zoneOf(S.cx, cy, S.z), 0.6);
    for (let k = 0; k < K; k++) g.tri(c, base + s * K + k, base + s * K + (k + 1) % K);
    g.orient(fCap, [N.cx, ny, N.z]);
  }
}

// Convex prism: a polygon poly ([[a, b], ...]) extruded from e0 to e1, at(p, e) placing polygon point p at extrusion
// e. Hard edges. prismX: polygon in the (z, y) plane extruded along X; prismZ: in the (x, y) plane along Z.
function prism(g, poly, e0, e1, zone, ao, at) {
  const n = poly.length;
  let ca = 0, cb = 0;
  for (const q of poly) { ca += q[0] / n; cb += q[1] / n; }
  const ctr = at([ca, cb], (e0 + e1) / 2);
  for (const e of [e0, e1]) {
    const fCap = g.i.length, c = g.v(...at([ca, cb], e), zone, ao), b = g.count;
    for (const q of poly) g.v(...at(q, e), zone, ao);
    for (let k = 0; k < n; k++) g.tri(c, b + k, b + (k + 1) % n);
    g.orient(fCap, ctr);
  }
  const fSide = g.i.length;
  for (let k = 0; k < n; k++) {
    const q = poly[k], r = poly[(k + 1) % n];
    g.quad(g.v(...at(q, e0), zone, ao), g.v(...at(q, e1), zone, ao), g.v(...at(r, e1), zone, ao), g.v(...at(r, e0), zone, ao));
  }
  g.orient(fSide, ctr);
}
const prismX = (g, poly, x0, x1, zone, ao = 1) => prism(g, poly, x0, x1, zone, ao, (q, x) => [x, q[1], q[0]]);
const prismZ = (g, poly, z0, z1, zone, ao = 1) => prism(g, poly, z0, z1, zone, ao, (q, z) => [q[0], q[1], z]);
const box = (g, x0, x1, y0, y1, z0, z1, zone, ao = 1) => prismX(g, [[z0, y0], [z0, y1], [z1, y1], [z1, y0]], x0, x1, zone, ao);

// Surface of revolution about the X axis. prof: [[x, r], ...]; smooth along the profile.
function lathe(g, prof, seg, zone, ao = 1) {
  const from = g.i.length, base = g.count, m = prof.length;
  for (let s = 0; s <= seg; s++) {
    const a = (s / seg) * TAU, c = Math.cos(a), sn = Math.sin(a);
    for (const q of prof) g.v(q[0], q[1] * c, q[1] * sn, zone, ao);
  }
  for (let s = 0; s < seg; s++) for (let k = 0; k + 1 < m; k++) {
    const a = base + s * m + k;
    g.quad(a, a + 1, a + m + 1, a + m);
  }
  return from;
}

const interp = (pts, x) => {       // piecewise-linear table lookup with smooth ends: pts [[x, v], ...]
  if (x <= pts[0][0]) return pts[0][1];
  for (let i = 1; i < pts.length; i++) if (x <= pts[i][0]) {
    const t = (x - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0]);
    const s = t * t * (3 - 2 * t);
    return pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * (0.5 * t + 0.5 * s);
  }
  return pts[pts.length - 1][1];
};

const ngon = (x, y, r, n = 10) => Array.from({ length: n }, (_, k) => [x + r * Math.cos(k / n * TAU), y + r * Math.sin(k / n * TAU)]);

// Steering wheel, display and dash of the stand-in. The wheel is built in its own frame (x right, y up the wheel's
// face, z toward the driver) and laid back by `tilt` so the display faces the driver's eyes. Returns what the rig and
// the anchors need: the hub, the column axis (pointing forward) and the display rectangle, all in the MODEL frame.
function addCockpit(g, Z) {
  const hub = [0, 0.70, -0.50], tilt = 20 * Math.PI / 180, ct = Math.cos(tilt), st = Math.sin(tilt);
  const place = (x, y, z) => [hub[0] + x, hub[1] + y * ct + z * st, hub[2] - y * st + z * ct];
  // ---- dash: a carbon cowl rising toward the driver under the windscreen base (it follows the canopy's plan), with
  // a switch panel on the face behind the wheel
  {
    const from = g.i.length, sec = [[-0.93, 0.19, 0.6], [-0.76, 0.31, 0.632], [-0.6, 0.365, 0.662]];     // [z, half width, top]
    for (let k = 0; k + 1 < sec.length; k++) {
      const a = sec[k], b = sec[k + 1];
      g.quad(g.v(-a[1], a[2], a[0], Z.CARBON, 0.85), g.v(a[1], a[2], a[0], Z.CARBON, 0.85), g.v(b[1], b[2], b[0], Z.CARBON, 0.85), g.v(-b[1], b[2], b[0], Z.CARBON, 0.85));
    }
    // the face toward the driver: a short lip, then the panel falling away under it
    const e = sec[sec.length - 1], lip = [e[0] + 0.012, e[2] - 0.03], foot = [e[0] - 0.05, 0.5];
    g.quad(g.v(-e[1], e[2], e[0], Z.TRIM, 0.7), g.v(e[1], e[2], e[0], Z.TRIM, 0.7), g.v(e[1], lip[1], lip[0], Z.TRIM, 0.6), g.v(-e[1], lip[1], lip[0], Z.TRIM, 0.6));
    g.quad(g.v(-e[1], lip[1], lip[0], Z.TRIM, 0.55), g.v(e[1], lip[1], lip[0], Z.TRIM, 0.55), g.v(e[1], foot[1], foot[0], Z.TRIM, 0.3), g.v(-e[1], foot[1], foot[0], Z.TRIM, 0.3));
    g.orient(from, [0, 0.5, -0.9]);
    // switches either side of the column: paired toggles and a master switch, in the team's colours
    for (const s of [-1, 1]) for (let k = 0; k < 4; k++) {
      const x = s * (0.17 + k * 0.042), y = 0.585, z = e[0] - 0.012;
      box(g, x - 0.011, x + 0.011, y - 0.011, y + 0.011, z, z + 0.012, k === 3 ? Z.ACCENT : k === 1 ? Z.PAINT : Z.METAL, 0.8);
    }
  }
  // ---- wheel: a butterfly yoke with the screen in its centre
  const w = new Geo();
  prismZ(w, [[-0.07, -0.062], [0.07, -0.062], [0.078, -0.052], [0.078, 0.064], [0.068, 0.076], [-0.068, 0.076], [-0.078, 0.064], [-0.078, -0.052]], -0.012, 0.011, Z.CARBON);
  prismZ(w, ngon(0, 0, 0.04, 12), -0.034, -0.012, Z.METAL, 0.7);                                 // hub boss
  box(w, -0.02, 0.02, -0.02, 0.02, -0.34, -0.034, Z.METAL, 0.6);                                 // column
  for (const s of [-1, 1]) {
    const X = (x) => s * x, grip = [[0.104, -0.092], [0.128, -0.092], [0.137, -0.08], [0.137, 0.052], [0.128, 0.066], [0.104, 0.066], [0.097, 0.054], [0.097, -0.08]];
    prismZ(w, grip.map((q) => [X(q[0]), q[1]]), -0.018, 0.017, Z.TRIM);                                           // grip
    prismZ(w, grip.map((q) => [X(0.117 + (q[0] - 0.117) * 0.72), -0.013 + (q[1] + 0.013) * 0.93]), 0.017, 0.0225, Z.TRIM);   // its rounded face
    box(w, Math.min(X(0.076), X(0.1)), Math.max(X(0.076), X(0.1)), 0.036, 0.058, -0.009, 0.009, Z.CARBON);      // upper spoke
    box(w, Math.min(X(0.076), X(0.1)), Math.max(X(0.076), X(0.1)), -0.062, -0.04, -0.009, 0.009, Z.CARBON);     // lower spoke
    box(w, Math.min(X(0.034), X(0.131)), Math.max(X(0.034), X(0.131)), -0.03, 0.04, -0.047, -0.042, Z.METAL, 0.7);   // shift paddle
    for (const [y, zone] of [[0.049, Z.ACCENT], [0.023, Z.PAINT], [-0.003, Z.ACCENT]]) prismZ(w, ngon(X(0.0685), y, 0.0062, 8), 0.011, 0.0152, zone);   // thumb buttons
  }
  for (const x of [-0.048, 0, 0.048]) {                                                        // rotary switches
    prismZ(w, ngon(x, -0.04, 0.0125, 10), 0.011, 0.0165, Z.METAL);
    prismZ(w, ngon(x, -0.04, 0.0085, 10), 0.0165, 0.0225, x ? Z.TRIM : Z.ACCENT);
  }
  // display and shift lights, flush on the driver's side of the plate
  const face = (x0, x1, y0, y1, zone) => {
    const z = 0.0118, a = w.v(x0, y0, z, zone), b = w.v(x1, y0, z, zone), c = w.v(x1, y1, z, zone), d = w.v(x0, y1, z, zone);
    w.quad(a, b, c, d);
  };
  face(-0.059, 0.059, -0.014, 0.056, Z.DISPLAY);
  face(-0.056, 0.056, 0.0615, 0.0695, Z.SHIFTLED);
  // into the model frame as part 2 (rigged: turns with the steering)
  const base = g.count;
  g.part = 2;
  for (let k = 0; k < w.count; k++) { const q = place(w.p[k * 3], w.p[k * 3 + 1], w.p[k * 3 + 2]); g.v(q[0], q[1], q[2], w.zone[k], w.ao[k]); }
  g.part = 0;
  for (const k of w.i) g.i.push(base + k);
  const c = place(0, 0.021, 0.0118), o = place(0, 0, 0);
  const vec = (x, y, z) => { const q = place(x, y, z); return [q[0] - o[0], q[1] - o[1], q[2] - o[2]]; };
  return {
    hub, column: vec(0, 0, -1),
    display: { centre: c, right: vec(0.059, 0, 0), up: vec(0, 0.035, 0) },
    leds: [-0.056, 0.056],
  };
}

// A deliberately simple LMH-shaped stand-in: waisted hull, four wheel pods, bubble canopy, fin and full-width wing.
function buildStandInCar() {
  const dims = { wheelbase: 3.10, trackF: 1.66, trackR: 1.62, wheelRadius: 0.355, length: 4.9, width: 2.0, height: 1.15 };
  const Z = ZONE, g = new Geo();
  const zf = -dims.wheelbase / 2, zr = dims.wheelbase / 2;

  // ---- hull: waisted in plan so the wheel pods stand proud, low nose, engine cover falling to the tail
  const hullW = [[-2.45, 0.30], [-2.25, 0.56], [-1.55, 0.585], [-1.0, 0.70], [-0.55, 0.965], [0, 0.985], [0.55, 0.965], [1.0, 0.70], [1.55, 0.585], [2.15, 0.60], [2.42, 0.52]];
  const hullT = [[-2.45, 0.17], [-2.2, 0.30], [-1.55, 0.44], [-0.95, 0.52], [0, 0.565], [0.7, 0.58], [1.3, 0.55], [1.9, 0.48], [2.3, 0.40], [2.42, 0.33]];
  const hullB = [[-2.45, 0.10], [-2.2, 0.065], [1.9, 0.065], [2.42, 0.2]];
  const hs = [];
  for (let k = 0; k <= 44; k++) {
    const z = -2.45 + 4.87 * (k / 44);
    hs.push({ z, cx: 0, w: interp(hullW, z), y0: interp(hullB, z), y1: interp(hullT, z), n: 3.4 - 1.1 * sstep(1.9, 2.45, Math.abs(z)) });
  }
  loft(g, hs, 30, (x, y, z) => (y < 0.115 ? Z.CARBON : Z.PAINT), 0.3);

  // ---- wheel pods: arches over each wheel with the lower edge cut to the tyre
  const pod = (side, front) => {
    const zw = front ? zf : zr, x0 = side * (front ? dims.trackF : dims.trackR) / 2;
    const Ra = dims.wheelRadius + 0.05, us = [];
    // u: metres from the wheel centre along the car, negative toward the car's end, positive toward the cabin
    for (let k = 0; k <= 40; k++) us.push(-0.89 + (k / 40) * 1.89);
    us.push(-Ra - 0.004, -Ra + 0.004, Ra - 0.004, Ra + 0.004);
    us.sort((a, b) => a - b);
    const st = us.map((u) => {
      const rise = front ? 0.27 + (0.815 - 0.27) * sstep(-0.89, -0.3, u) : 0.6 + (0.815 - 0.6) * sstep(-0.89, -0.25, u);
      const top = u < 0.25 ? rise : 0.815 - (0.815 - 0.53) * sstep(0.25, 1.0, u);
      let bot = 0.09;
      if (Math.abs(u) < Ra) bot = Math.min(top - 0.045, dims.wheelRadius + Math.sqrt(Ra * Ra - u * u));
      const w = 0.2 * (0.35 + 0.65 * sstep(-0.9, -0.62, u)) * (0.55 + 0.45 * sstep(1.02, 0.7, u));
      return { z: front ? zw + u : zw - u, cx: x0, w, y0: bot, y1: top, n: 2.7 };
    });
    loft(g, st, 18, (x, y, z) => {
      if (front && z < -2.19 && z > -2.37 && y > 0.27 && Math.abs(x - x0) < 0.105) return Z.HEADLIGHT;
      return y < 0.13 ? Z.CARBON : Z.PAINT;
    }, 0.4);
  };
  for (const s of [-1, 1]) { pod(s, true); pod(s, false); }

  // ---- canopy
  const canW = [[-1.12, 0.04], [-0.95, 0.22], [-0.7, 0.36], [-0.4, 0.44], [-0.1, 0.47], [0.3, 0.45], [0.65, 0.36], [0.9, 0.22], [1.05, 0.05]];
  const canT = [[-1.12, 0.5], [-0.95, 0.66], [-0.7, 0.88], [-0.4, 1.035], [-0.1, 1.1], [0.3, 1.085], [0.65, 0.98], [0.9, 0.82], [1.05, 0.6]];
  const cs = [];
  for (let k = 0; k <= 24; k++) { const z = -1.12 + 2.17 * (k / 24); cs.push({ z, cx: 0, w: interp(canW, z), y0: 0.42, y1: interp(canT, z), n: 2.4 }); }
  loft(g, cs, 22, (x, y, z) => (z < 0.1 && y > 0.6 && !(Math.abs(x) < 0.07 && z > -0.55) ? Z.GLASS : Z.PAINT), 0.2);

  // ---- fin, wing, end plates, splitter, floor, tail
  prismX(g, [[0.5, 0.5], [0.62, 1.04], [2.16, 0.995], [2.16, 0.42]], -0.014, 0.014, Z.ACCENT);
  g.part = 1;                                                                     // rear wing element: rigged (part 1)
  prismX(g, [[2.0, 0.95], [2.02, 0.968], [2.41, 1.012], [2.42, 0.995], [2.2, 0.955]], -0.925, 0.925, Z.CARBON);
  g.part = 0;
  for (const s of [-1, 1]) {
    prismX(g, [[1.86, 0.64], [1.96, 1.05], [2.47, 1.05], [2.47, 0.6]], s * 0.915, s * 0.94, Z.ACCENT);
    box(g, s * 0.912, s * 0.943, 0.62, 1.04, 2.47, 2.482, Z.TAILLIGHT);
    box(g, s * 0.3, s * 0.34, 0.5, 0.97, 2.12, 2.2, Z.CARBON);                    // wing pylons
  }
  box(g, -0.5, 0.5, 0.345, 0.375, 2.425, 2.44, Z.TAILLIGHT);
  box(g, -0.995, 0.995, 0.045, 0.072, -2.53, -1.95, Z.CARBON, 0.6);
  box(g, -0.97, 0.97, 0.05, 0.085, -1.95, 2.3, Z.CARBON, 0.45);
  box(g, -0.72, 0.72, 0.09, 0.3, 2.3, 2.435, Z.CARBON, 0.5);

  // ---- cockpit, for the driver's-eye camera: a dash under the windscreen and a steering wheel with its display
  // (inside the canopy: from outside the glass hides it)
  const cockpit = addCockpit(g, Z);

  // ---- wheel
  const w = new Geo();
  const R = dims.wheelRadius;
  w.orient(lathe(w, [[-0.15, 0.236], [-0.162, 0.272], [-0.156, 0.325], [-0.126, R - 0.003], [0, R], [0.126, R - 0.003], [0.156, 0.325], [0.162, 0.272], [0.15, 0.236]], 36, Z.TYRE), [0, 0, 0]);
  w.orient(lathe(w, [[0.15, 0.236], [0.136, 0.226], [0.1, 0.212], [0.082, 0.07], [0.1, 0.046], [0.104, 0.0]], 36, Z.RIM), [0, 0, 0]);
  w.orient(lathe(w, [[-0.11, 0.0], [-0.11, 0.2], [-0.15, 0.236]], 36, Z.METAL, 0.5), [0, 0, 0]);

  return {
    body: g.build(), wheel: w.build(), dims,
    articulations: [
      { part: 1, channel: 'rearWing', pivot: [0, 0.98, 2.2], axis: [1, 0, 0], angle: [0.16, 0] },
      { part: 1, channel: 'airBrake', pivot: [0, 0.98, 2.2], axis: [1, 0, 0], angle: [0, -0.55] },
      // steering wheel: 8 : 1 on the road-wheel angle, about the column
      { part: 2, channel: 'steer', pivot: cockpit.hub, axis: cockpit.column, angle: [0, 8] },
    ],
    interiorCut: true,
    anchors: {
      headlights: [[-0.8, 0.36, -2.3], [0.8, 0.36, -2.3]],
      taillights: [[-0.928, 0.83, 2.48], [0.928, 0.83, 2.48]],
      exhausts: [[-0.22, 0.2, 2.44], [0.22, 0.2, 2.44]],
      chase: [0, 0.75, 0], bonnet: [0, 0.98, -1.25],
      tcam: [0, 1.185, -0.06], tcamPitch: -0.085,             // on the crown of the canopy
      cockpit: [0, 0.865, 0.0], driverEye: [0, 0.95, -0.01], seatEye: [0, 0.89, -0.01], cockpitPitch: -0.075,   // on the centreline
      wheelDisplay: cockpit.display, shiftLights: cockpit.leds,
    },
  };
}

let standIn = null;
// The procedural stand-in as a selectable car.
const PROTOTYPE = { id: 'prototype', name: 'Alpenglow Prototype', shortName: 'Prototype', primary: '#d8d2c4', accent: '#ff8a5b', pattern: 1 };
function prototypeCar() {
  if (!standIn) standIn = buildStandInCar();
  for (const k in PROTOTYPE) if (k === 'id' || standIn[k] === undefined) standIn[k] = PROTOTYPE[k];
  return standIn;
}

export { AERO_CHANNELS, RIG_CHANNELS, partBounds, driverHeadRig, ZONE, PROTOTYPE, prototypeCar };
