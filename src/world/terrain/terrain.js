// Terrain renderer: one CDLOD quadtree over the far and near height maps, with a procedural land-cover material:
// bedded rock with runnels, scree, alpine and valley meadow, forest canopy and snow, placed by slope, altitude,
// aspect, curvature and the erosion's drainage and talus maps.
import { gpu, shader, renderPipeline, vertexBuffer, indexBuffer, uniformBuffer, buffer } from '../../gpu/device.js';
import { WGSL_WET, WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, WGSL_LAYERS, RELIEF_SHADE, WGSL_PUDDLES, frameBindGroupLayout, gbufferTargets, DEPTH_MAIN } from '../../render/common.js';
import { TERRAIN, WGSL_FIELDS, WGSL_TEX_BIL } from './terraingen.js';
import { MAT, MAT_M, wildAt, deepAt, MAT_LOD_SHIFT } from '../../render/textures.js';
import { inPieces } from '../../core/pieces.js';
import { aabbInFrustum, clamp, smoothstep } from '../../core/math.js';

const NODE_FLOATS = 4;
const MAX_NODES = 1400 * 4;   // up to four visible quadrants per selected node
// Leaf samples are closer together than the actual height texels (1.5 m alpine, 2–4 m surveyed).
// Extend the finest bands further on the craggy alpine skyline. Feed the same range to the CPU
// split decision and the GPU morph, and band-limit the 24 m height pyramid at the new grid pitch.
const ALPINE = { grid: 40, boost: 1.2 };
const COUNTRY = { grid: 32, boost: 0.2 };
const profile = env => env.kind === 'country' ? COUNTRY : ALPINE;
const lodRange = (r0, level, boost) => r0 * (1 << level) * (1 + boost * smoothstep(2, 5, level));

const WGSL_TERRAIN_SAMPLING = /* wgsl */`
struct TerrainU {
  nearOrigin: vec2f, nearSize: f32, farSize: f32,
  farOrigin: vec2f, gridN: f32, r0: f32,
  nearRes: f32, farRes: f32, snowLine: f32, treeLine: f32,
}
${WGSL_TEX_BIL}
fn loadH(t: texture_2d<f32>, uv: vec2f, res: f32) -> f32 { return texBil(t, uv * res).r; }
fn nearWeight(uvN: vec2f) -> f32 {
  let m = min(min(uvN.x, uvN.y), min(1.0 - uvN.x, 1.0 - uvN.y));
  return smoothstep(0.0, 0.07, m);
}`;

// env: the circuit's environment. The countryside adds field crops and paints forest canopy on the near map
// beyond the planted corridor (env.trees.reach).
const TERRAIN_WGSL = (env, surveyed) => {
  // painted canopy: spruce crowns at 6 m spacing in the valley, broader and lighter broadleaf crowns in the country
  const country = env.kind === 'country';
  const { grid, boost } = profile(env);
  const filterD = 4400 * grid / 48 * (1 + boost) / 2.2;
  // (pointed cones from the cellular channel; the rounded, overlapping lumps of broadleaf woods from the fbm)
  const CROWN_TILE = country ? '64.0' : '150.0', CROWN_H = country ? '2.6' : '8.0', CROWN_AO = country ? '0.14' : '0.45';
  const CROWN = country ? 'sat(0.5 + (cr.r - 0.5) * 2.4)' : 'sat(1.0 - cr.g * 1.9)';
  const CANOPY_DARK = country ? 'vec3f(0.04, 0.064, 0.025)' : 'vec3f(0.012, 0.022, 0.011)';
  const CANOPY_LIT = country ? 'vec3f(0.064, 0.096, 0.036)' : 'vec3f(0.034, 0.052, 0.022)';
  return /* wgsl */`
diagnostic(off, derivative_uniformity);
${country ? WGSL_FIELDS : ''}
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
${WGSL_FRAME_BINDINGS}
${WGSL_WET}
${WGSL_PUDDLES}
${WGSL_LAYERS}
${WGSL_TERRAIN_SAMPLING}
@group(1) @binding(0) var<uniform> tu: TerrainU;
@group(1) @binding(1) var heightNear: texture_2d<f32>;
@group(1) @binding(2) var heightFar: texture_2d<f32>;
@group(1) @binding(3) var normalNear: texture_2d<f32>;
@group(1) @binding(4) var normalFar: texture_2d<f32>;
@group(1) @binding(5) var nearInfo: texture_2d<f32>;
@group(1) @binding(6) var forestTex: texture_2d<f32>;
@group(1) @binding(7) var farMat: texture_2d<f32>;       // r drainage, g talus, b sky visibility, a erosion mask
@group(1) @binding(8) var farPyr: texture_2d<f32>;       // far heights, mip 0 = 24 m texels
@group(1) @binding(9) var paving: texture_2d<f32>;       // share paved (one half on the edge), 1 where with slabs (grounds.js)

fn terrainHeight(xz: vec2f) -> f32 {
  let uvN = (xz - tu.nearOrigin) / tu.nearSize;
  let w = nearWeight(uvN);
  if (w >= 1.0) { return loadH(heightNear, uvN, tu.nearRes); }
  let uvF = (xz - tu.farOrigin) / tu.farSize;
  // a function of position only, so neighbouring LOD levels agree along their shared edges
  let lf = log2(max(distance(xz, view.camPos.xz), 1.0) / ${filterD.toFixed(1)});
  var hF: f32;
  if (lf >= 0.0) { hF = textureSampleLevel(farPyr, sampClamp, uvF, lf).r; }
  else {
    hF = loadH(heightFar, uvF, tu.farRes);
    if (lf > -1.0) { hF = mix(hF, textureSampleLevel(farPyr, sampClamp, uvF, 0.0).r, lf + 1.0); }
  }
  if (w <= 0.0) { return hF; }
  return mix(hF, loadH(heightNear, uvN, tu.nearRes), w);
}

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) prev: vec3f,
}
@vertex fn vs(@location(0) corner: vec2f, @location(1) node: vec4f) -> VOut {
  // Retain the original origin and full integer grid. Adjacent quadrants
  // evaluate identical floating point positions along their shared edge.
  let tag = u32(node.w);
  let grid = corner + vec2f(vec2u(tag & 1u, (tag >> 1u) & 1u)) * (tu.gridN * 0.5);
  let size = node.z; let level = f32(tag >> 2u);
  var xz = node.xy + grid / tu.gridN * size;
  var h = terrainHeight(xz);
  // CDLOD morph: slide odd vertices onto the parent grid as this node nears the end of its LOD range
  let range = tu.r0 * exp2(level) * (1.0 + ${boost.toFixed(2)} * smoothstep(2.0, 5.0, level));
  let dist = distance(vec3f(xz.x, h, xz.y), view.camPos.xyz);
  let k = sat((dist - range * 0.72) / (range * 0.24));
  let odd = fract(grid * 0.5) * 2.0;
  if (k > 0.0 && (odd.x > 0.5 || odd.y > 0.5)) {
    xz = node.xy + (grid - odd * k) / tu.gridN * size;
    h = terrainHeight(xz);
  }
  var o: VOut;
  let wp = vec4f(xz.x, h, xz.y, 1.0);
  o.world = wp.xyz;
  o.pos = view.viewProj * wp;
  o.prev = (view.prevViewProjNJ * wp).xyw;
  return o;
}

// Perturbs N by a height field h (metres) defined over the surface, from screen-space derivatives (Mikkelsen).
// sx, sy: dpdx / dpdy of the world position; hx, hy: of the height. The tilt is limited to about 70 degrees.
fn bumpH(N: vec3f, sx: vec3f, sy: vec3f, hx: f32, hy: f32) -> vec3f {
  let r1 = cross(sy, N); let r2 = cross(N, sx);
  let det = dot(sx, r1);
  var g = (hx * r1 + hy * r2) * sign(det);
  let gl = length(g); let lim = 2.8 * abs(det);
  if (gl > lim) { g *= lim / gl; }
  let v = abs(det) * N - g;
  let vl = dot(v, v);
  // edge-on to the eye (the horizon of flat country) the screen derivatives carry no surface gradient
  if (!(vl > 1e-18) || !(vl < 1e30)) { return N; }
  return v * inverseSqrt(vl);
}
// A material layer's average (its smallest mip): what the tiling detail converges to in the distance.
fn layAvg(layer: i32) -> Lay {
  let a = textureSampleLevel(matAlbedo, sampAniso, vec2f(0.5), layer, ${(9 + MAT_LOD_SHIFT).toFixed(1)});
  let b = textureSampleLevel(matNormal, sampAniso, vec2f(0.5), layer, ${(9 + MAT_LOD_SHIFT).toFixed(1)});
  var l: Lay; l.c = a.rgb; l.h = a.a; l.n = vec2f(0.0); l.r = b.b; l.ao = b.a; l.s = 0.0;
  return l;
}

// Coverage of lines of half-width w, one to each period of x; fw: x's change over a pixel.
fn fieldLine(x: f32, period: f32, w: f32, fw: f32) -> f32 {
  let d = abs(fract(x / period + 0.5) - 0.5) * period;
  return sat((w - d) / max(fw, 1e-4) + 0.5) * min(1.0, 2.0 * w / max(fw, 1e-4) + step(fw, 2.0 * w));
}

@fragment fn fs_gbuffer(in: VOut) -> GOut {
  let p = in.world;
  let uvN = (p.xz - tu.nearOrigin) / tu.nearSize;
  let uvF = (p.xz - tu.farOrigin) / tu.farSize;
  let wN = nearWeight(uvN);
  let nF = textureSampleBias(normalFar, sampClamp, uvF, -0.6);
  var nN = vec4f(0.5, 0.5, 0.5, 1.0);
  var nI = vec4f(0.0);
  var fD = 0.0;
  let nux = dpdx(uvN); let nuy = dpdy(uvN);
  if (wN > 0.0) {
    nN = textureSampleGrad(normalNear, sampClamp, uvN, nux, nuy);
    nI = textureSampleLevel(nearInfo, sampClamp, uvN, 0.0);
    fD = textureSampleLevel(forestTex, sampClamp, uvN, 0.0).r;
  }
 let fM = textureSample(farMat, sampClamp, uvF);
  let sx = dpdx(p); let sy = dpdy(p);
  let gx = sx.xz; let gy = sy.xz;
  let dist = distance(p, view.camPos.xyz);

  let nm = mix(nF, nN, wN);
  let nxz = nm.xy * 2.0 - 1.0;
  let N = normalize(vec3f(nxz.x, sqrt(max(1.0 - dot(nxz, nxz), 0.0)), nxz.y));
  let cav = (nm.z - 0.5) * 2.0;
  let beyond = mix(250.0, nI.y, wN);

  // macro variation at three scales
  let mac = macroNoise(p.xz, gx, gy);
  let m400 = mac.m400; let m60 = mac.m60; let m9 = mac.m9;

  let slope = 1.0 - N.y;
  let alt = p.y;
  let nearK = 1.0 - smoothstep(450.0, 1000.0, dist);       // weight of the tiling material detail
  let talus = fM.g * fM.a;
  let skyVis = mix(fM.b, 1.0, wN * 0.6);

  // ---- zones
  // (the tree line stands about 150 m higher on sunny south faces than on north ones: Koerner, Alpine Plant Life, 2003)
  let treeLine = tu.treeLine + (m400.r - 0.5) * 420.0 + N.z * 150.0;
  let alpine = smoothstep(treeLine - 160.0, treeLine + 160.0, alt);
  // above the tree line the turf breaks up (Koerner 2003): closed swards on gentle ground for the first few hundred
  // metres, then patches among bare soil and stones, thinning to scattered cushions some 900 m higher; on steep
  // ground, where soil does not hold, it gives out sooner
  let cover = 1.0 - smoothstep(-100.0, 900.0, alt - treeLine) * 0.85 - alpine * smoothstep(0.12, 0.3, slope) * 0.5;
  // (the countryside's banks and cuttings are sown and hold their turf up to some 50 degrees: soil shows only on the
  // steepest of them)
  let turf = ${country ? '1.0 - smoothstep(0.34, 0.46, slope + (m9.r - 0.5) * 0.1)' : 'smoothstep(-0.12, 0.12, cover - 0.5 + (m60.g - 0.5) * 0.7 + (m9.r - 0.5) * 0.4)'};
  // soft beds weather back into ledges that hold scree, grass and snow; hard beds stand as walls
  let steep = smoothstep(0.1, 0.3, slope);
  let slopeE0 = slope + (m60.r - 0.5) * 0.12;
  // (rock stands out of the wild slopes; the banks dug and heaped up for the circuit are earth under turf)
  let wall = alpine * 0.15 - 0.22 * (1.0 - smoothstep(40.0, 110.0, beyond));
  let wRockPre0 = smoothstep(0.25, 0.42, slopeE0 + wall);
  let wScreeBase = sat(smoothstep(0.05, 0.3, talus) + (1.0 - turf) * smoothstep(0.06, 0.18, slope) * (0.4 + 0.6 * m60.g));
  ${env.lake ? `let lowBank = smoothstep(120.0, 200.0, beyond) * (1.0 - smoothstep(50.0, 230.0, alt - ${(env.lake.level || 0).toFixed(2)}));` : 'let lowBank = 0.0;'}
  var hard = 0.5;
  var gu = vec4f(0.5, 0.5, 0.5, 0.5);
  var runnel = 0.0;
  var joint = 0.0;
  var parting = 0.0;
  var seam = 0.0;
  var st = vec4f(0.0);
  var slopeE = slopeE0;
  var wRock = 0.0;
  var wScree = 0.0;
  var partRes = 1.0;
  if (steep > 0.0 || wRockPre0 > 0.0 || wScreeBase > 0.0) {
    // ---- rock structure the height maps are too coarse for
    // bedding: beds of harder and softer rock dip gently south-east (as the erosion's hardness model has them), and the
    // pile is folded, as in any range thrust up out of a sedimentary basin (Jura, Dolomites, Canadian Rockies): a train
    // of anticlines and synclines about 6 km apart with axes along the range, and a weaker cross-train 2.6 km apart.
    // The dip (amplitude x 2 pi / wavelength) runs from level at the hinges to 15-40 degrees on the limbs; the fold
    // amplitude swells and dies away along the axes, so it changes from one massif to the next. Each bed is a lens that
    // pinches out over a few hundred metres; the profile across the beds is a line through the tiling noise.
    let foldM = textureSampleLevel(noiseTex, sampAniso, p.xz / 60000.0 + vec2f(0.41, 0.07), 4.0);
    let fold = sin(dot(p.xz, vec2f(0.00087, -0.0005)) + foldM.r * 2.0) * mix(250.0, 900.0, sat(foldM.a * 1.6 - 0.3))
      + sin(dot(p.xz, vec2f(0.0012, 0.0021)) + foldM.a * 2.0) * mix(40.0, 160.0, foldM.r);
    let bed = alt + fold + p.x * 0.05 - p.z * 0.03 + (m400.r - 0.5) * 150.0 + (m60.r - 0.5) * 24.0;
    let lat = (p.x + p.z * 0.7) / 3000.0;
      st = textureSampleGrad(noiseTex, sampAniso, vec2f(bed / 420.0, 0.137 + lat), vec2f(dpdx(bed) / 420.0, dpdx(lat)), vec2f(dpdy(bed) / 420.0, dpdy(lat)));
      hard = smoothstep(0.40, 0.60, st.r);
    // the second scale of bedding: within those units the limestone lies in banks a few metres thick, split by thin
    // partings of marl and clay a hand to half a metre thick that weather back into dark recessed seams (the bank and
    // parting rhythm of platform limestones, Fischer 1964 "The Lofer cyclothems of the Alpine Triassic"; limestone-marl
    // alternations, Einsele & Ricken 1991). Bank thickness wanders between about 3 and 12 m along the pile (a slow
    // warp of the bed coordinate, kept monotonic) and each parting has its own width. Seams finer than a pixel fade to
    // their average share of the face (the bed coordinate's screen derivative is their footprint).
    let stB = textureSampleGrad(noiseTex, sampAniso, vec2f(bed / 95.0, 0.61 + lat * 2.3), vec2f(dpdx(bed) / 95.0, dpdx(lat) * 2.3), vec2f(dpdy(bed) / 95.0, dpdy(lat) * 2.3));
    let ub = bed / 6.5 + (stB.r - 0.5) * 2.4;
    let dI = 0.5 - abs(fract(ub) - 0.5);                      // distance to the nearest parting, in banks
    let wP = 0.025 + 0.05 * stB.b;                            // half its width
    let aaB = fwidth(ub);
    partRes = 1.0 - smoothstep(0.12, 0.35, aaB);
      parting = mix(2.0 * wP, 1.0 - smoothstep(wP - aaB, wP + aaB, dI), partRes);
    // (its recess for the relief, whose slope is read over two pixels: sides one pixel wide would come out as dashes)
    seam = mix(2.0 * wP, 1.0 - smoothstep(0.0, wP + 4.0 * aaB, dI), partRes);
    // runnels and buttresses: noise stretched down the fall line, on whichever vertical plane the face looks along
    let an = abs(N.xz) + vec2f(1e-4);
    let gw = an * an / dot(an, an);
    // Fracture sets cross the inclined beds at different angles.
    // Shear their UVs and gradients together to retain the anisotropic
    // footprint across steep faces. Runnels favour the eroded valleys.
    let dip = (foldM.g - 0.39) * 0.62;
    let shear = vec2f(dip + 0.19, dip - 0.23);
    let cliff = p.zx + alt * shear + (m400.rg - vec2f(0.5, 0.39)) * 97.0;
    let cx = gx.yx + sx.y * shear; let cy = gy.yx + sy.y * shear;
    let wide = vec2f(1.0 / 387.0, 1.0 / 1030.0);
    let gA = textureSampleGrad(noiseTex, sampAniso, vec2f(cliff.x, alt) * wide, vec2f(cx.x, sx.y) * wide, vec2f(cy.x, sy.y) * wide);
    let gB = textureSampleGrad(noiseTex, sampAniso, vec2f(cliff.y, alt) * wide + vec2f(0.37, 0.41), vec2f(cx.y, sx.y) * wide, vec2f(cy.y, sy.y) * wide);
    gu = gA * gw.x + gB * gw.y;
    runnel = smoothstep(0.53, 0.92, gu.a + (fM.r - 0.4) * 0.19);
    let scale = vec2f(1.0 / 168.0, 1.0 / 324.0);
    let split = cliff - alt * shear * 2.4 + 22.0 * (gu.ra - 0.5);
    let tx = cx - 2.4 * sx.y * shear; let ty = cy - 2.4 * sy.y * shear;
    let jA = textureSampleGrad(noiseTex, sampAniso, vec2f(split.x, bed) * scale + vec2f(0.53, 0.0), vec2f(tx.x, sx.y) * scale, vec2f(ty.x, sy.y) * scale);
    let jB = textureSampleGrad(noiseTex, sampAniso, vec2f(split.y, bed) * scale + vec2f(0.19, 0.66), vec2f(tx.y, sx.y) * scale, vec2f(ty.y, sy.y) * scale);
    joint = smoothstep(0.64, 0.91, jA.a * gw.x + jB.a * gw.y);

    slopeE = slope + ((hard - 0.5) * 0.15 + (gu.r - 0.5) * 0.12) * steep + (m60.r - 0.5) * 0.12;
    wRock = smoothstep(0.25, 0.42, slopeE + wall);
    ${env.lake ? `wRock *= 1.0 - lowBank * 0.8;` : ''}
    wScree = wScreeBase * (1.0 - wRock);
  }
  // snow: lower on north faces, lingering in hollows and couloirs, shed by the walls
  let snowLine = tu.snowLine - 110.0 + (m400.a - 0.5) * 310.0 + N.z * 176.0;
  let snowH = alt + cav * 270.0 + (m60.a - 0.5) * 137.0 + (runnel - 0.35) * 134.0 * wRock;
  let drifts = (m60.r - 0.5) * 0.46 + (gu.a - 0.5) * 0.24 - joint * 0.16;
  let snow0 = smoothstep(snowLine - 75.0, snowLine + 197.0, snowH) * (1.0 - smoothstep(0.22, 0.68, slopeE - drifts));
  var wSnow = smoothstep(0.3, 0.66, snow0 + (m9.a - 0.5) * 0.28) * smoothstep(0.0, 0.08, snow0);

  // forest canopy: tree crowns as a cellular pattern at tree spacing; it gives the painted woods a ragged edge
  // of single trees and tops that catch the light
  let cr = textureSampleGrad(noiseTex, sampAniso, p.xz / ${CROWN_TILE} + vec2f(0.21, 0.63), gx / ${CROWN_TILE}, gy / ${CROWN_TILE});
  let crown = ${CROWN};
${country ? `  let canopyN = fD * smoothstep(${(env.trees.reach - 25).toFixed(1)}, ${(env.trees.reach + 20).toFixed(1)}, nI.y);
  let forest0 = mix(nF.a, canopyN, wN);`
    : `  // painted from the baked forest density (normalFar.a) wherever no trees are planted
  let forest0 = nF.a * smoothstep(${((env.trees?.ellipse ?? 0) - 30).toFixed(1)}, ${((env.trees?.ellipse ?? 0) + 20).toFixed(1)}, distance(p.xz, vec2f(${TERRAIN.center[0].toFixed(1)}, ${TERRAIN.center[1].toFixed(1)})));`}
  // (the edge of the painted wood is a band of single crowns thinning into the open, lobed at the 60 and 9 m scales
  // of the macro noise: an edge's depth of influence is some 20-60 m, Harper et al. 2005; see the forest bake)
  let farForest = smoothstep(-0.12, 0.12, forest0 - 0.5 + (crown - 0.4) * 0.55 + (m60.g - 0.5) * 0.22 + (m9.r - 0.5) * 0.18) * smoothstep(0.02, 0.12, forest0);
  // (the beach is wide on a gentle bank and a strip of stones under a steep one, and it comes and goes along the shore)
  ${env.lake ? `let shoreW = mix(0.7, 3.2, sat(m60.r * 1.6 - 0.3)) * (1.0 - 0.7 * smoothstep(0.08, 0.3, slope));
  let shore = smoothstep(shoreW, 0.2, alt - ${(env.lake.level || 0).toFixed(2)});` : 'let shore = 0.0;'}

  // ---- layers (tiling detail near the camera; its average, shaped by the structure above, in the distance)
  let slant = slantAt(p, N, max(length(gx), length(gy)));
  var ground = meadow(p.xz, gx, gy, dist, abs(dot(N, view.camPos.xyz - p)) / max(dist, 0.1), cav, beyond, mac, slant);
  // alpine turf, short sedge and grass swards (Carex curvula, Sesleria) full of last year's dead leaves, is
  // olive-brown and darker than the hay meadows below: visible albedo about 0.06-0.08 against 0.09 or so
  ground.c = mix(ground.c, ground.c * vec3f(1.0, 0.78, 0.92), alpine);
  let wild = smoothstep(7.0, 24.0, beyond);
  // forest floor
  if (nearK > 0.0 && fD * wN > 0.004) {
    var floorL = ${deepAt('FOREST_FLOOR')};
    // last year's leaves have weathered to a grey brown, darkest where they lie damp; in patches a few metres across
    // the wood's own thin grass has grown over them
    let herbs = smoothstep(0.4, 0.6, m9.g * 0.5 + m60.r * 0.3 + (1.0 - floorL.h) * 0.2);
    floorL.c = mix(floorL.c, vec3f(luma(floorL.c)) * vec3f(1.12, 0.98, 0.76), 0.45) * (0.38 + 0.5 * m9.r);
    let wood = smoothstep(0.3, 0.7, fD * wN);
    ground.c *= mix(vec3f(1.0), vec3f(0.70, 0.74, 0.66), wood);
    // (litter only under a closed canopy: toward the edge, in the light, herbs and grass take the floor over)
    ground = hblend(ground, floorL, wood * nearK * (1.0 - herbs));
  }
  // canopy: dark between the crowns, lighter on their tops
  let canopy = mix(${CANOPY_DARK}, ${CANOPY_LIT}, crown) * (0.54 + 0.66 * m60.r + 0.47 * m400.g)
      * mix(vec3f(0.87, 1.05, 0.92), vec3f(1.52, 1.33, 0.77), sat(alpine * m400.g + m60.g * 0.42));
  // the wood does not end at a line: single trees and clumps stand in the meadow beyond its edge, the clearings on
  // the mountainsides (avalanche tracks, old pasture) are dotted with young trees and green alder, and at the tree
  // line the wood gives way to a belt of krummholz, dwarf pine and alder thickets (Koerner 2003). Painted only where
  // the planted trees and the terrain's own detail no longer carry the edge; the valley floor stays open pasture.
  let edgeTrees = smoothstep(0.0, 0.25, forest0) * smoothstep(0.5, 0.75, crown);
  let clearing = (1.0 - alpine) * smoothstep(0.06, 0.16, slope) * smoothstep(0.6, 0.8, crown + (m60.g - 0.5) * 0.5 + (m9.r - 0.5) * 0.2);
  let krumm = sat(alpine * (1.0 - alpine) * 4.0) * smoothstep(0.45, 0.7, m60.g * 0.6 + m9.r * 0.4) * smoothstep(0.5, 0.75, crown);
  let shrub = max(max(edgeTrees, clearing), krumm) * (1.0 - farForest) * smoothstep(300.0, 600.0, dist);
  ground.c = mix(ground.c, canopy, max(farForest * 0.96, shrub * 0.9));
  ground.r = mix(ground.r, 0.72, max(farForest, shrub));
  // bare alpine soil
  let wDirt = sat((1.0 - turf) + smoothstep(${country ? '0.36, 0.5' : '0.2, 0.34'}, slope) * 0.6) * (1.0 - farForest);
  ${country ? '  let plot = sat((beyond - 72.0) / 76.0) * (1.0 - sat(fD * wN * 2.2)) * (1.0 - farForest);' : ''}
  var dirt = Lay(vec3f(0.0), 0.0, vec2f(0.0), 0.0, 0.0, 0.0);
  if (wDirt > 0.0 ${country ? '|| plot > 0.0' : ''}) {
    dirt = layAvg(${MAT.DIRT});
    if (nearK > 0.0) { dirt = layMix(dirt, ${deepAt('DIRT')}, nearK); }
  }
  if (wDirt > 0.0) { ground = hblend(ground, dirt, wDirt); }
${country ? `  var tended = 0.0; var inField = 0.0; var rowRelief = 0.0;
  let fq = fieldCoord(p.xz);
  let dqx = abs(dpdx(fq.x)) + abs(dpdy(fq.x));
  let dqy = abs(dpdx(fq.y)) + abs(dpdy(fq.y));
  if (plot > 0.0) {
    // ---- fields in June: pasture, standing and mown hay, wheat and barley with their tramlines, young maize, fallow.
    // The plot hash picks the crop; rows, swaths and tramlines run along one axis of the field frame.
    let fc = fieldCell(p.xz, ${env.fields.size.toFixed(1)});
    let kind = fc.x;
    let h2 = fract(fc.x * 37.31 + 0.17);
    let rowsY = h2 > 0.45;
    let rcd = select(fq.x, fq.y, rowsY);
    let fw = select(dqx, dqy, rowsY);
    // (nobody ploughs a bank: above about one in four the grass stays)
    inField = plot * smoothstep(1.8, 4.2, fc.y) * (1.0 - smoothstep(0.018, 0.035, 1.0 - N.y));
    let soil = dirt.c * vec3f(1.0, 0.92, 0.82) * (0.75 + 0.5 * m60.r);
    let tone = (0.86 + 0.28 * m60.r) * (0.9 + 0.2 * h2);
    let tram = fieldBand(rcd, 24.0, 0.45, fw * 2.0 + 0.2) + fieldBand(rcd + 1.8, 24.0, 0.45, fw * 2.0 + 0.2);
    var crop = ground.c * mix(vec3f(0.9, 1.0, 0.92), vec3f(1.1, 1.04, 0.84), h2);
    if (kind > 0.92) {
      let fur = fieldBand(rcd, 0.9, 0.45, fw);
      crop = soil * (0.8 + 0.3 * fur); rowRelief = (fur - 0.5) * 0.12;
    } else if (kind > 0.82) {
      let row = fieldBand(rcd, 0.75, 0.3, fw);
      crop = mix(soil, vec3f(0.05, 0.1, 0.03), row * 0.85); rowRelief = row * 0.22;
    } else if (kind > 0.70) {
      crop = mix(vec3f(0.21, 0.2, 0.095), vec3f(0.27, 0.235, 0.12), h2) * tone;
      crop = mix(crop, soil * 0.8, tram * 0.8);
    } else if (kind > 0.50) {
      crop = mix(vec3f(0.095, 0.125, 0.045), vec3f(0.17, 0.17, 0.07), fract(h2 * 7.3)) * tone;
      crop = mix(crop, soil * 0.75, tram * 0.8);
    } else if (kind > 0.38) {
      let sw = fieldBand(rcd, 9.0, 4.0, fw);
      crop = mix(vec3f(0.1, 0.125, 0.055), vec3f(0.19, 0.18, 0.09), sw) * tone;
      rowRelief = sw * 0.12;
    } else if (kind > 0.26) {
      crop = ground.c * vec3f(1.12, 1.12, 0.82) * tone + vec3f(0.012, 0.01, 0.004);
    }
    ground.c = mix(ground.c, crop, inField);
    tended = inField * step(0.26, kind);
    // margins: rough uncut grass along every boundary, wheel ruts of a farm track along those without a hedge
    let margin = plot * (1.0 - smoothstep(1.8, 4.2, fc.y));
    ground.c = mix(ground.c, ground.c * vec3f(0.8, 0.84, 0.7), margin * 0.6);
    let rut = plot * step(fc.z, 0.22) * smoothstep(0.45, 0.7, fc.y) * (1.0 - smoothstep(1.2, 1.5, fc.y));
    ground.c = mix(ground.c, soil * 1.25, rut * 0.85);  }` : `  let tended = 0.0; let inField = 0.0; let rowRelief = 0.0;`}
  // scree: pale, even fans with faint streaks down the slope
  let wScreeW = wScree * (1.0 - farForest);
  if (wScreeW > 0.0) {
    var scree = layAvg(${MAT.GRAVEL});
    scree.c = scree.c * vec3f(0.74, 0.74, 0.75) * (0.86 + 0.3 * gu.r) * (0.9 + 0.2 * m9.r);
    ground = hblend(ground, scree, wScreeW);
  }
  // the steep banks of the far shore carry scrub
  ground.c = mix(ground.c, canopy * 1.25, lowBank * smoothstep(0.16, 0.3, slope) * 0.85);

  // rock: triplanar on the two side projections plus the top
  var rock = Lay(vec3f(0.0), 0.0, vec2f(0.0), 0.0, 0.0, 0.0);
  var rockN = N;
  if (wRock > 0.0) {
    rock = layAvg(${MAT.ROCK});
    if (nearK > 0.0 && wRock > 0.002) {
      let aN = abs(N);
      let tw = aN / (aN.x + aN.y + aN.z);
      let rs = ${MAT_M.ROCK.toFixed(1)};
      let rx = layWild(${MAT.ROCK}, p.zy / rs, sx.zy / rs, sy.zy / rs);
      let rz = layWild(${MAT.ROCK}, p.xy / rs, sx.xy / rs, sy.xy / rs);
      let ry = layWild(${MAT.ROCK}, p.xz / rs, gx / rs, gy / rs);
      var tri: Lay;
      tri.c = rx.c * tw.x + ry.c * tw.y + rz.c * tw.z;
      tri.h = rx.h * tw.x + ry.h * tw.y + rz.h * tw.z;
      tri.r = rx.r * tw.x + ry.r * tw.y + rz.r * tw.z;
      tri.ao = rx.ao * tw.x + ry.ao * tw.y + rz.ao * tw.z;
      tri.n = ry.n;
      rock = layMix(rock, tri, nearK);
      rockN = normalize(vec3f(0.0, rx.n.y, rx.n.x) * tw.x + vec3f(ry.n.x, 0.0, ry.n.y) * tw.y + vec3f(rz.n.x, rz.n.y, 0.0) * tw.z + N * 1.4);
    }
    // light and dark beds, warm and cool provinces, water-stained runnels, dark bedding planes and joints.
    let warm = sat(m400.g * 0.9 + m60.r * 0.5 - 0.35);
    var rockTint = mix(vec3f(0.97, 0.98, 1.01), vec3f(1.2, 1.05, 0.86), warm) * mix(0.87, 1.1, sat(st.r * 2.4 - 0.7));
    rockTint *= mix(1.0, 0.7, runnel * 0.85) * mix(1.0, 0.85, smoothstep(0.7, 0.95, st.a)) * (0.88 + 0.24 * m60.a) * (1.0 - joint * 0.3);
    // marl partings: darker and browner clay-rich rock, and the seam's recess in its own shade
    rockTint = mix(rockTint, rockTint * vec3f(0.62, 0.58, 0.54), parting * 0.8);
    rock.c *= rockTint * (0.69 + 0.48 * gu.r + 0.27 * m60.g) * (1.0 - 0.3 * joint);
  }
  var s = surfaceDefault();
  var L = ground;
  if (wRock > 0.0) { L = hblend(ground, rock, wRock); }

  // shoreline pebbles
  ${env.lake ? `if (shore > 0.0) {
    let peb = ${deepAt('GRAVEL')};
    L = hblend(L, peb, shore * 0.95);
    // (wet up to the run-up of the lake's small waves and the water drawn up the gravel: a hand's breadth or two)
    let wet = smoothstep(0.25, 0.02, alt - ${(env.lake.level || 0).toFixed(2)});
    L.c *= mix(1.0, 0.45, wet);
    L.r = mix(L.r, 0.35, wet * 0.8);
    // the lake bed: clean stones where the waves work the shallows, giving way below the wave base (a few metres in a
    // lake this size) to the fine sediment that settles in still water (the coarse littoral and silty deep zones of
    // a lake; Wetzel, Limnology, 2001). In an oligotrophic glacial lake that is pale grey rock flour, not dark mud.
    let depth = ${(env.lake.level || 0).toFixed(2)} - alt;
    L.c = mix(L.c, vec3f(0.19, 0.18, 0.15) * (0.85 + 0.3 * m9.r), smoothstep(1.0, 6.0, depth + (m60.r - 0.5) * 3.0));
    L.r = mix(L.r, 0.9, smoothstep(1.0, 6.0, depth));
  }` : ''}

  // snow last
  if (wSnow > 0.0) {
    var snow = layAvg(${MAT.SNOW});
    if (nearK > 0.0 && wSnow > 0.002) { snow = layMix(snow, ${deepAt('SNOW')}, nearK); }
    L = hblend(L, snow, wSnow);
  }
  // paving: the pit apron of a surveyed circuit with its lines, and the paddocks, roads and promenades (grounds.js)
  var apronW = ${surveyed ? 'smoothstep(1.55, 1.95, nI.w)' : '0.0'};
  if (wN > 0.0) {
    let pv = textureSampleLevel(paving, sampClamp, (p.xz - tu.nearOrigin) / tu.nearSize, 0.0).rg;
    let pw = max(fwidth(pv.r), 0.05);
    // (the edge of old asphalt crumbles into the grass, and a bank is never paved)
    let edge = pv.r + ((m9.g - 0.39) * 0.14 + (ground.h - 0.5) * 0.12) * (1.0 - pv.g);
    let paveW = smoothstep(0.5 - pw, 0.5 + pw, edge) * (1.0 - smoothstep(0.028, 0.036, slope + (m9.g - 0.39) * 0.012)) * (1.0 - apronW);
    if (max(apronW, paveW) > 0.0) {
      var asp = ${wildAt('ASPHALT')};
      // service asphalt: greyer than the track, weathered in patches, relaid here and there, dusty along its edges
      let worn = 1.18 + 0.5 * (m9.r - 0.5) + 0.35 * (m60.r - 0.5) + 0.3 * (1.0 - smoothstep(0.5, 0.8, edge));
      asp.c *= mix(worn * vec3f(1.03, 1.0, 0.95), vec3f(1.0), apronW);
      ${surveyed ? `let line = min(abs(beyond - 3.6), abs(beyond - 10.4));
      // (the share of the pixel the 13 cm line covers, so it thins with distance instead of widening)
      let across = max(0.03, fwidth(beyond));
      let share = max(min(line + 0.5 * across, 0.065) - max(line - 0.5 * across, -0.065), 0.0) / across;
      asp.c = mix(asp.c, vec3f(0.7, 0.7, 0.68), apronW * share);` : ''}
      if (pv.g > 0.0) {
        // promenades: pale slabs in courses parallel to the stand, a darker band every few metres
        var slab = ${wildAt('CONCRETE')};
        let across = fwidth(beyond);
        let joint = fieldLine(beyond, 1.2, 0.012, across);
        let band = fieldLine(beyond, 7.2, 0.3, across);
        slab.c = mix(slab.c, vec3f(0.36, 0.355, 0.34), 0.45) * (0.92 + 0.16 * m9.r) * (1.0 - 0.3 * joint) * (1.0 - 0.42 * band);
        asp = layMix(asp, slab, smoothstep(0.35, 0.65, pv.g));
      }
      L = layMix(L, asp, max(apronW, paveW));
      apronW = max(apronW, paveW);
    }
  }

  // ---- normal: relief in metres (beds standing proud, buttresses and runnels, crowns, hummocks) bent onto the
  // baked normal, then the tiling detail close to the camera
  let rockK = wRock * (1.0 - wSnow * 0.85);
  // (relief finer than about four pixels cannot be drawn as a slope without aliasing into a crawling grain, the
  // Nyquist limit of the screen-space derivatives: such terms fade out as the pixel footprint passes a quarter of
  // their wavelength, and the filtered albedo carries them further off)
  let fp = max(length(sx), length(sy));
  let fine4 = 1.0 - smoothstep(0.6, 1.5, fp);
  let crownK = 1.0 - smoothstep(1.5, 4.0, fp);
  let jointK = 1.0 - smoothstep(3.0, 7.0, fp);
  // (hummocks and tussocks are read from the noise's coarse mips: its fine grain, let alone the blades' and leaves' own
  // height, taken for decimetres of relief, turned every one of them into a cliff and the ground into crumbs)
  let hummock = textureSampleLevel(noiseTex, sampAniso, p.xz / 31.0 + vec2f(0.71, 0.53), max(3.0, log2(max(fp, 1e-3) * 33.0))).r - 0.5;
  let tussock = textureSampleLevel(noiseTex, sampAniso, p.xz / 9.1 + vec2f(0.13, 0.87), max(3.5, log2(max(fp, 1e-3) * 112.0))).r - 0.5;
  let relief = rockK * ((hard - 0.5) * 4.8 + (gu.r - 0.5) * 24.0 * (0.46 + 1.33 * m60.g) - runnel * 6.0 - joint * 3.4 * jointK + (m9.a - 0.5) * 3.0 * fine4
      - seam * 0.9 * partRes * jointK)
    + wScree * (1.0 - wSnow) * (gu.r - 0.5) * 6.0
    + farForest * crown * ${CROWN_H} * crownK
    + inField * rowRelief * (1.0 - apronW)
    + wild * (1.0 - apronW) * (1.0 - farForest) * (1.0 - wRock) * (1.0 - tended)
      * (hummock * 0.5 * fine4 + tussock * 0.4 * (1.0 - smoothstep(0.1, 0.4, fp)));
  let Nr = bumpH(N, sx, sy, dpdx(relief), dpdy(relief));
  let dn = normalize(Nr + vec3f(L.n.x, 0.0, L.n.y) * 0.9);
  let rn = normalize(rockN + (Nr - N));
  s.N = normalize(mix(Nr, mix(dn, rn, wRock * (1.0 - wSnow)), nearK));
  s.albedo = L.c;
  s.roughness = L.r;
  let reliefAo = 1.0 - rockK * (runnel * 0.4 + joint * 0.3 + (1.0 - hard) * 0.12 + parting * 0.25) - farForest * (1.0 - crown) * ${CROWN_AO};
  s.ao = L.ao * sat(1.0 - cav * 1.2) * mix(1.0, 0.8, farForest) * smoothstep(0.35, 0.98, skyVis) * reliefAo;
  s.metallic = 0.0; s.param = ${RELIEF_SHADE} * L.s;
  ${surveyed ? '// Distant terrain LOD triangles can bridge across a kerb. Only the procedural corridor owns its interior.\n  if (wN > .99 && nI.z > .98) { discard; }' : ''}
  // rain water stands in the hollows of level ground (a few in ten of them hold a puddle after a downpour), on bare
  // soil, gravel and rock more than among grass (the blades stand through a shallow sheet), not on snow or the forest
  // floor (the litter soaks it up)
  let bare = max(max(max(wRock, wScree), max(wDirt, shore)), apronW);
  let pool = sat(cav * 5.0 - 0.1 + (m60.r - 0.5) * 1.6 + (m9.r - 0.5) * 0.8) * mix(0.3, 1.0, bare)
    * (1.0 - farForest) * (1.0 - sat(fD * wN * 2.0)) * (1.0 - wSnow);
  // the gusts run on past the last blades (windGust in grass.js: the same long fronts, 55 and 140 m, and the same tilt of
  // the turf's normal). They come in where the blades thin out and are gone before a front is only a few pixels long.
  let gusty = smoothstep(30.0, 110.0, dist) * (1.0 - smoothstep(250.0, 800.0, dist)) * (1.0 - smoothstep(5.0, 14.0, fp))
    * wild * (1.0 - bare) * (1.0 - wSnow) * (1.0 - alpine) * (1.0 - tended) * (1.0 - max(farForest, shrub)) * (1.0 - sat(fD * wN * 2.0));
  if (gusty > 0.0) {
    let along = dot(p.xz, view.wind.xy) - 5.0 * view.camPos.w; let across = dot(p.xz, vec2f(-view.wind.y, view.wind.x));
    let front = 0.6 * sin(along * 0.045 + 0.8 * sin(across * 0.013)) + 0.4 * sin(along * 0.11 + across * 0.03 + 1.3);
    s.N = normalize(s.N - vec3f(view.wind.x, 0.0, view.wind.y) * (0.034 * front * view.wind.z * gusty));
  }
  // (rain falling rings the puddles; filtered by the pixel's footprint, so they turn to a ruffled sheet far off)
  let wet = wettenPooled(s, in.world, L.h, pool, N, (1.0 - bare) * (1.0 - wSnow), fp);
  return packG(wet, pixelVelocity(in.pos, in.prev));
}`;
};

class Terrain {
  // env: the circuit's environment
  constructor(tex, env) {
    this.env = env;
    this.tex = tex;
    this.gridN = profile(env).grid;
    this.r0 = 150;
  }

  // The lowest and highest ground of every node, leaves first (a job: core/pieces.js)
  *_buildMinMax() {
    const T = TERRAIN, cpu = this.tex.cpu;
    const L0 = T.farSize / T.leafSize;
    const k = T.farRes / L0;
    let mn = new Float32Array(L0 * L0).fill(Infinity), mx = new Float32Array(L0 * L0).fill(-Infinity);
    const fr = T.farRes, far = cpu.farH;
    for (let z = 0; z < L0; z++, yield) for (let x = 0; x < L0; x++) {
      let a = Infinity, b = -Infinity;
      for (let dz = -1; dz <= k; dz++) {
        const tz = clamp(z * k + dz, 0, fr - 1);
        for (let dx = -1; dx <= k; dx++) {
          const v = far[tz * fr + clamp(x * k + dx, 0, fr - 1)];
          if (v < a) a = v; if (v > b) b = v;
        }
      }
      mn[z * L0 + x] = a; mx[z * L0 + x] = b;
    }
    const nr = T.nearRes, near = cpu.nearH;
    const per = nr / (T.nearSize / T.leafSize);                    // near texels per leaf
    const ox = Math.round((T.nearOrigin[0] - T.farOrigin[0]) / T.leafSize), oz = Math.round((T.nearOrigin[1] - T.farOrigin[1]) / T.leafSize);
    for (let z = 0; z < nr; z++, yield) {
      const lz = oz + Math.floor(z / per);
      for (let x = 0; x < nr; x++) {
        const i = lz * L0 + ox + Math.floor(x / per), v = near[z * nr + x];
        if (v < mn[i]) mn[i] = v; if (v > mx[i]) mx[i] = v;
      }
    }
    this.mins = [mn]; this.maxs = [mx];
    let dim = L0;
    for (let l = 1; l < T.levels; l++) {
      const nd = dim >> 1, a = new Float32Array(nd * nd), b = new Float32Array(nd * nd), pa = this.mins[l - 1], pb = this.maxs[l - 1];
      for (let z = 0; z < nd; z++) for (let x = 0; x < nd; x++) {
        const i = (z * 2) * dim + x * 2;
        a[z * nd + x] = Math.min(pa[i], pa[i + 1], pa[i + dim], pa[i + dim + 1]);
        b[z * nd + x] = Math.max(pb[i], pb[i + 1], pb[i + dim], pb[i + dim + 1]);
      }
      this.mins.push(a); this.maxs.push(b);
      dim = nd;
    }
  }

  async init() {
    await inPieces(this._buildMinMax());
    // All grids are multiples of four. Each quadrant starts on an even
    // vertex, preserving both the morph and the alternating diagonal.
    const d = gpu.device, N = this.gridN >> 1;
    const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, VF = V | F;
    const unf = { sampleType: 'unfilterable-float' };
    this.layout = d.createBindGroupLayout({
      label: 'terrain',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
        ...[1, 2].map((binding) => ({ binding, visibility: V, texture: unf })),
        ...[3, 4, 5, 6, 7, 9].map((binding) => ({ binding, visibility: F, texture: {} })),
        { binding: 8, visibility: V, texture: {} },
      ],
    });
    this.ubo = uniformBuffer('terrain', 48);
    this.uboData = new Float32Array(12);
    this._writeUbo();
    const t = this.tex;
    const views = [t.heightNear, t.heightFar, t.normalNear, t.normalFar, t.nearInfo, t.forest, t.farMat, t.farPyr, t.paving];
    this.group = d.createBindGroup({
      layout: this.layout,
      entries: [{ binding: 0, resource: { buffer: this.ubo } }, ...views.map((tx, i) => ({ binding: i + 1, resource: tx.createView() }))],
    });
    // grid mesh
    const verts = new Float32Array((N + 1) * (N + 1) * 2);
    for (let z = 0; z <= N; z++) for (let x = 0; x <= N; x++) { verts[(z * (N + 1) + x) * 2] = x; verts[(z * (N + 1) + x) * 2 + 1] = z; }
    const idx = new Uint16Array(N * N * 6);
    let q = 0;
    for (let z = 0; z < N; z++) for (let x = 0; x < N; x++) {
      const a = z * (N + 1) + x, b = a + 1, c = a + N + 1, e = c + 1;
      // alternate the diagonal so morphing pairs line up with the parent grid
      if ((x + z) & 1) { idx[q++] = a; idx[q++] = c; idx[q++] = b; idx[q++] = b; idx[q++] = c; idx[q++] = e; }
      else { idx[q++] = a; idx[q++] = c; idx[q++] = e; idx[q++] = a; idx[q++] = e; idx[q++] = b; }
    }
    this.vb = vertexBuffer('terrain-grid', verts);
    this.ib = indexBuffer('terrain-idx', idx);
    this.indexCount = idx.length;
    // Even-vertex grid for nodes whose CDLOD morph has fully collapsed onto their parent: at k = 1 every
    // odd vertex coincides with its even neighbour, so only the odd-odd cells remain (the even grid with the
    // original fixed diagonal). Exact same triangles, a quarter of them.
    const M = N >> 1, idxEven = new Uint16Array(M * M * 6);
    let qe = 0;
    for (let z = 0; z < M; z++) for (let x = 0; x < M; x++) {
      const a = (z * 2) * (N + 1) + x * 2, b = a + 2, c = a + 2 * (N + 1), e = c + 2;
      idxEven[qe++] = a; idxEven[qe++] = c; idxEven[qe++] = e; idxEven[qe++] = a; idxEven[qe++] = e; idxEven[qe++] = b;
    }
    this.ibEven = indexBuffer('terrain-idx-even', idxEven);
    this.indexCountEven = idxEven.length;
    this.nodeDataEven = new Float32Array(MAX_NODES * NODE_FLOATS);
    this.nodeBuf = buffer('terrain-nodes', MAX_NODES * NODE_FLOATS * 4, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    this.nodeData = new Float32Array(MAX_NODES * NODE_FLOATS);
    this.count = 0; this.countEven = 0;

    const module = shader('terrain', TERRAIN_WGSL(this.env, this.tex.surveyed));
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout(), this.layout] });
    const buffers = [
      { arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] },
      { arrayStride: 16, stepMode: 'instance', attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
    ];
    this.pipeGBuffer = await renderPipeline({
      label: 'terrain-gbuffer', layout,
      vertex: { module, entryPoint: 'vs', buffers },
      fragment: { module, entryPoint: 'fs_gbuffer', targets: gbufferTargets() },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: DEPTH_MAIN,
    });
  }

  _writeUbo() {
    const T = TERRAIN;
    this.uboData.set([T.nearOrigin[0], T.nearOrigin[1], T.nearSize, T.farSize, T.farOrigin[0], T.farOrigin[1], this.gridN, this.r0,
      T.nearRes, T.farRes, this.env.snowLine, this.env.treeLine]);
    gpu.device.queue.writeBuffer(this.ubo, 0, this.uboData);
  }

  // Selects quadtree nodes for the main camera view. Nodes whose every vertex lies beyond 0.96 of
  // their CDLOD morph range use the collapsed even-vertex grid (the full grid is fully degenerate
  // between even vertices there, so the rendered surface is identical with a quarter of the triangles).
  select(planes, planeCount, lodPos) {
    const T = TERRAIN, out = this.nodeData, outEven = this.nodeDataEven, r0 = this.r0, boost = profile(this.env).boost;
    let count = 0, countEven = 0;
    const cx = lodPos[0], cy = lodPos[1], cz = lodPos[2];
    const rec = (level, nx, nz) => {
      const size = T.leafSize * (1 << level), dim = (T.farSize / T.leafSize) >> level;
      const x0 = T.farOrigin[0] + nx * size, z0 = T.farOrigin[1] + nz * size;
      const mn = this.mins[level][nz * dim + nx], mx = this.maxs[level][nz * dim + nx];
      if (!aabbInFrustum(planes, planeCount, x0, mn - 1, z0, x0 + size, mx + 1, z0 + size)) return;
      let split = false;
      if (level > 0) {
        const range = lodRange(r0, level - 1, boost);
        const dx = Math.max(x0 - cx, 0, cx - (x0 + size)), dy = Math.max(mn - cy, 0, cy - mx), dz = Math.max(z0 - cz, 0, cz - (z0 + size));
        split = dx * dx + dy * dy + dz * dz < range * range;
      }
      if (!split) {
        // Test the four parts separately. Often the closest corner is
        // inside the transition but most of the tile has already reached
        // the parent surface. Both batches remain a single draw each.
        const half = size * 0.5, lim = 0.96 * lodRange(r0, level, boost) + 1;
        for (let q = 0; q < 4; q++) {
          const x = x0 + (q & 1) * half, z = z0 + (q >> 1) * half;
          if (!aabbInFrustum(planes, planeCount, x, mn - 1, z, x + half, mx + 1, z + half)) continue;
          if (count + countEven >= MAX_NODES) return;
          const dx = Math.max(x - cx, 0, cx - (x + half)), dz = Math.max(z - cz, 0, cz - (z + half));
          const even = dx * dx + dz * dz >= lim * lim;
          const dst = even ? outEven : out, i = (even ? countEven++ : count++) * NODE_FLOATS;
          dst[i] = x0; dst[i + 1] = z0; dst[i + 2] = size; dst[i + 3] = level * 4 + q;
        }
        return;
      }
      rec(level - 1, nx * 2, nz * 2); rec(level - 1, nx * 2 + 1, nz * 2);
      rec(level - 1, nx * 2, nz * 2 + 1); rec(level - 1, nx * 2 + 1, nz * 2 + 1);
    };
    rec(T.levels - 1, 0, 0);
    this.count = count; this.countEven = countEven;
    if (count) gpu.device.queue.writeBuffer(this.nodeBuf, 0, out, 0, count * NODE_FLOATS);
    if (countEven) gpu.device.queue.writeBuffer(this.nodeBuf, count * NODE_FLOATS * 4, outEven, 0, countEven * NODE_FLOATS);
  }

  prepare(renderer, view) {
    // CDLOD ranges follow projected cell size, floored at 140 m to preserve the 2:1 neighbor invariant (>= 96*sqrt(2)).
    const r0 = Math.max(140, Math.round(150 * clamp(renderer.lodScale || 1, 0.6, 1.5) / 5) * 5);
    if (r0 !== this.r0) { this.r0 = r0; this._writeUbo(); }
    this.select(view.planes, view.planeCount, view.pos);
  }

  draw(pass, kind) {
    if (kind !== 'gbuffer' || (!this.count && !this.countEven)) return;
    pass.setPipeline(this.pipeGBuffer);
    pass.setBindGroup(1, this.group);
    pass.setVertexBuffer(0, this.vb);
    if (this.count) {
      pass.setVertexBuffer(1, this.nodeBuf, 0, this.count * NODE_FLOATS * 4);
      pass.setIndexBuffer(this.ib, 'uint16');
      pass.drawIndexed(this.indexCount, this.count);
    }
    if (this.countEven) {
      pass.setVertexBuffer(1, this.nodeBuf, this.count * NODE_FLOATS * 4, this.countEven * NODE_FLOATS * 4);
      pass.setIndexBuffer(this.ibEven, 'uint16');
      pass.drawIndexed(this.indexCountEven, this.countEven);
    }
  }
}

export { Terrain };
