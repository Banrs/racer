// Terrain renderer: one CDLOD quadtree over the far and near height maps, with a procedural land-cover material:
// bedded rock with runnels, scree, alpine and valley meadow, forest canopy and snow, placed by slope, altitude,
// aspect, curvature and the erosion's drainage and talus maps.
import { bindings, tex2d, uniform } from '../../render/bindings.js';
import { layoutGroup, gpu, shader, renderPipeline, vertexBuffer, indexBuffer, uniformBuffer, buffer, bindLayout, pipelineLayout } from '../../gpu/device.js';
import { RELIEF_SHADE, frameBindGroupLayout, gbufferPipeline, depthShadow, shadowPrimitive, WGSL_TEXTURED } from '../../render/common.js';
import { MIRROR_RUNS } from '../../render/mirrors.js';
import { CASCADES } from '../../render/shadows.js';
import { TERRAIN, WGSL_FIELDS, heightSampling } from './terraingen.js';
import { MAT, MAT_M, wildAt, deepAt, MAT_LOD_SHIFT } from '../../render/textures.js';
import { inPieces } from '../../core/pieces.js';
import { aabbInFrustum, clamp, smoothstep } from '../../core/math.js';

const NODE_FLOATS = 4, NODE_BYTES = NODE_FLOATS * 4;
const MAX_NODES = 1400 * 4;   // up to four visible quadrants per selected node
// Leaf samples are closer together than the actual height texels (1.5 m alpine, 2–4 m surveyed).
// Extend the finest bands further on the craggy alpine skyline. Feed the same range to the CPU
// split decision and the GPU morph, and band-limit the 24 m height pyramid at the new grid pitch.
const ALPINE = { grid: 40, boost: 1.2 };
const COUNTRY = { grid: 32, boost: 0.2 };
const profile = env => env.kind === 'country' ? COUNTRY : ALPINE;

const WGSL_TERRAIN_SAMPLING = /* wgsl */`
struct TerrainU {
  nearOrigin: vec2f, nearSize: f32, farSize: f32,
  farOrigin: vec2f, gridN: f32, r0: f32,
  nearRes: f32, farRes: f32, treeLine: f32,
  reach: f32, fieldSize: f32,
}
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
${WGSL_TEXTURED}
${WGSL_TERRAIN_SAMPLING}
${heightSampling('sampClamp')}
${bindings({
  tu: uniform('TerrainU'), heightNear: tex2d, heightFar: tex2d, normalNear: tex2d,
  normalFar: tex2d, nearInfo: tex2d, forestTex: tex2d,
  farMat: tex2d,  // r drainage, g talus, b sky visibility, a snow mask
  farPyr: tex2d,  // far heights, mip 0 = 24 m texels
  paving: tex2d,  // share paved (one half on the edge), 1 where with slabs (grounds.js)
}, 0, 1)}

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
fn terrainVertex(corner: vec2f, node: vec4f) -> vec3f {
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
  // Distance in grid units to the nearest lower vertex of the parent.
  let odd = vec2f(vec2u(grid) & vec2u(u32(view.pad.w) | 1u));
  if (k > 0.0 && (odd.x > 0.5 || odd.y > 0.5)) {
    xz = node.xy + (grid - odd * k) / tu.gridN * size;
    h = terrainHeight(xz);
  }
  return vec3f(xz.x, h, xz.y);
}
@vertex fn vs(@location(0) corner: vec2f, @location(1) node: vec4f) -> VOut {
  let p = terrainVertex(corner, node);
  return VOut(worldClip(p), p, lastClip(p));
}
@vertex fn vs_shadow(@location(0) corner: vec2f, @location(1) node: vec4f) -> @builtin(position) vec4f {
  return view.viewProj * vec4f(terrainVertex(corner, node), 1.0);
}

// Perturbs N by a height field h (metres) defined over the surface, from screen-space derivatives (Mikkelsen).
// sx, sy: dpdx / dpdy of the world position; hx, hy: of the height. The tilt is limited to about 60 degrees.
fn bumpH(N: vec3f, sx: vec3f, sy: vec3f, hx: f32, hy: f32) -> vec3f {
  let r1 = cross(sy, N); let r2 = cross(N, sx);
  let det = dot(sx, r1);
  var g = (hx * r1 + hy * r2) * sign(det);
  // Soft slope limiter. Foreshortening must not turn a gentle layer
  // into alternating lit and black faces as the viewing angle changes.
  let lim = 1.75 * abs(det);
  g *= lim * inverseSqrt(max(lim * lim + dot(g, g), 1e-30));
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
  let sx = dpdxFine(p); let sy = dpdyFine(p);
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

  let incline = 1.0 - N.y;
  // These metres of fill are sown like the shelf they meet. The cut
  // under the measured road can be much steeper than the exposed land.
  let slope = ${surveyed ? 'incline * smoothstep(4.0, 16.0, beyond + (m9.g - 0.5) * 3.0)' : 'incline'};
  let alt = p.y;
  let nearK = 1.0 - smoothstep(450.0, 1000.0, dist);       // weight of the tiling material detail
  let talus = fM.g;
  let skyVis = mix(fM.b, 1.0, wN * 0.6);

  ${env.lake ? `// The lake floor has its own cover. Waves wash the gravel in the shallows.
  // Below wave base the bed grades into pale glacial silt (Wetzel, Limnology, 2001).
  let depth = ${(env.lake.level || 0).toFixed(2)} - alt;
  if (depth > 0.0) {
    let shelf = depth + dot(m60.rg - 0.5, vec2f(4.0, 2.0)) + (m9.g - 0.4) * 2.0;
    let silt = smoothstep(1.6, 6.8, shelf);
    var bed = surfaceDefault();
    bed.albedo = vec3f(0.19, 0.18, 0.15) * clamp(0.4 + m9.r * 0.75 + m60.g * 0.65, 0.62, 1.32);
    bed.N = N;
    bed.ao = sat(1.0 - cav * 1.2) * skyVis;
    bed.roughness = 0.9;
    if (silt < 1.0) {
      let slant = slantAt(p, N, max(length(gx), length(gy)));
      let peb = ${deepAt('GRAVEL')};
      bed.albedo = mix(peb.c * 0.45, bed.albedo, silt);
      bed.N = normalize(N + vec3f(peb.n.x, 0.0, peb.n.y) * (0.9 * (1.0 - silt) * nearK));
      bed.fine = mix(peb.ao, 1.0, silt);
    }
    return packG(bed, pixelVelocity(in.pos, in.prev));
  }` : ''}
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
    // Continue the erosion model's dipping beds through 6 and 2.6 km folds. The strata taper over hundreds of
    // metres. Quantizing the long folds produces metre-scale bands on tall cliffs.
    let axis = dot(p.xz, vec2f(0.00038, 0.00025));
    let bend = sin(axis + 1.4) * cos(dot(p.xz, vec2f(-0.0003, 0.00021)));
    let foldM = vec2f(0.54 + 0.22 * bend, 0.5 + 0.18 * cos(axis - 0.43));
    let fold = sin(dot(p.xz, vec2f(0.00087, -0.0005)) + foldM.r * 2.0) * mix(250.0, 900.0, sat(foldM.y * 1.6 - 0.3))
      + sin(dot(p.xz, vec2f(0.0012, 0.0021)) + foldM.y * 2.0) * mix(40.0, 160.0, foldM.r);
    let bed = alt + fold + p.x * 0.05 - p.z * 0.03 + (m400.r - 0.5) * 150.0 + (m60.r - 0.5) * 24.0;
    let lat = (p.x + p.z * 0.7) / 3000.0;
    st = textureSampleGrad(noiseTex, sampAniso, vec2f(bed / 420.0, 0.137 + lat), vec2f(dpdx(bed) / 420.0, dpdx(lat)), vec2f(dpdy(bed) / 420.0, dpdy(lat)));
    hard = smoothstep(0.40, 0.60, st.r);
    // Limestone banks of 3–12 m alternate with thin recessed marl seams (Fischer 1964, Einsele & Ricken 1991).
    // Keep the thickness warp monotone. Fade subpixel seams to their mean area using the screen derivative.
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
    let dip = bend * 0.23;
    let shear = vec2f(dip + 0.19, dip - 0.23);
    let cliff = p.zx + alt * shear + (m400.rg - vec2f(0.5, 0.39)) * vec2f(70.0, 34.0);
    let cx = dpdxFine(cliff); let cy = dpdyFine(cliff);
    let wide = vec2f(1.0 / 387.0, 1.0 / 1030.0);
    let gA = textureSampleGrad(noiseTex, sampAniso, vec2f(cliff.x, alt) * wide, vec2f(cx.x, sx.y) * wide, vec2f(cy.x, sy.y) * wide);
    let gB = textureSampleGrad(noiseTex, sampAniso, vec2f(cliff.y, alt) * wide + vec2f(0.37, 0.41), vec2f(cx.y, sx.y) * wide, vec2f(cy.y, sy.y) * wide);
    gu = gA * gw.x + gB * gw.y;
    runnel = smoothstep(0.53, 0.92, gu.a + (fM.r - 0.4) * 0.19);
    let scale = vec2f(1.0 / 168.0, 1.0 / 324.0);
    let split = cliff - alt * shear * 2.4 + 22.0 * (gu.ra - 0.5);
    let tx = dpdxFine(split); let ty = dpdyFine(split);
    let jA = textureSampleGrad(noiseTex, sampAniso, vec2f(split.x, bed) * scale + vec2f(0.53, 0.0), vec2f(tx.x, dpdxFine(bed)) * scale, vec2f(ty.x, dpdyFine(bed)) * scale);
    let jB = textureSampleGrad(noiseTex, sampAniso, vec2f(split.y, bed) * scale + vec2f(0.19, 0.66), vec2f(tx.y, dpdxFine(bed)) * scale, vec2f(ty.y, dpdyFine(bed)) * scale);
    joint = smoothstep(0.64, 0.91, jA.a * gw.x + jB.a * gw.y);

    slopeE = slope + ((hard - 0.5) * 0.15 + (gu.r - 0.5) * 0.12) * steep + (m60.r - 0.5) * 0.12;
    // Talus and soil carried down gullies cover part of the rock below the tree line.
    let deposits = sat(0.45 * fM.r + max(0.0, cav) * 0.46 + talus * 0.66);
    let flank = (1.0 - nearK) * (1.0 - alpine);
    wRock = smoothstep(0.25 - flank * 0.068, 0.42 + flank * 0.15,
      slopeE + wall + flank * ((gu.a - 0.5) * 0.24 - deposits * 0.13));
    ${env.lake ? `wRock *= 1.0 - lowBank * 0.8;` : ''}
    wScree = wScreeBase * (1.0 - wRock);
  }
  let fp = max(length(sx), length(sy));
  ${country ? 'let wSnow = 0.0;' : `// Resolve pockets only while we can see inside a 12 m cell.
  let snow = fM.a;
  let fringe = smoothstep(0.18, 0.72, snow + (gu.a - 0.5) * 0.61 + (m60.r - 0.5) * 0.44 + cav * 0.38 - joint * 0.23);
  let wSnow = mix(snow, fringe, (1.0 - smoothstep(8.0, 25.0, fp)) * sat(7.0 * min(snow, 1.0 - snow)));`}

  // forest canopy: tree crowns as a cellular pattern at tree spacing; it gives the painted woods a ragged edge
  // of single trees and tops that catch the light
  let cr = textureSampleGrad(noiseTex, sampAniso, p.xz / ${CROWN_TILE} + vec2f(0.21, 0.63), gx / ${CROWN_TILE}, gy / ${CROWN_TILE});
  let crownK = 1.0 - smoothstep(1.5, 4.0, fp);
  let crown = ${CROWN};
${country ? `  let canopyN = fD * smoothstep(tu.reach - 25.0, tu.reach + 20.0, nI.y);
  let forest0 = mix(nF.a, canopyN, wN);`
    : `  // painted from the baked forest density (normalFar.a) wherever no trees are planted
  let forest0 = nF.a * smoothstep(${((env.trees?.ellipse ?? 0) - 30).toFixed(1)}, ${((env.trees?.ellipse ?? 0) + 20).toFixed(1)}, distance(p.xz, vec2f(${TERRAIN.center[0].toFixed(1)}, ${TERRAIN.center[1].toFixed(1)})));`}
  // (the edge of the painted wood is a band of single crowns thinning into the open, lobed at the 60 and 9 m scales
  // of the macro noise: an edge's depth of influence is some 20-60 m, Harper et al. 2005; see the forest bake)
  let wooded = smoothstep(-0.12, 0.12, forest0 - 0.5 + (crown - 0.4) * 0.55 + (m60.g - 0.5) * 0.22 + (m9.r - 0.5) * 0.18) * smoothstep(0.02, 0.12, forest0);
  let farForest = mix(wooded, forest0, (1.0 - crownK) * 0.64);
  // (the beach is wide on a gentle bank and a strip of stones under a steep one, and it comes and goes along the shore)
  ${env.lake ? `let shoreW = mix(0.7, 3.2, sat(m60.r * 1.6 - 0.3)) * (1.0 - 0.7 * smoothstep(0.08, 0.3, slope));
  let shore = smoothstep(shoreW, 0.2, alt - ${(env.lake.level || 0).toFixed(2)});` : 'let shore = 0.0;'}

  // ---- layers (tiling detail near the camera; its average, shaped by the structure above, in the distance)
  let slant = slantAt(p, N, max(length(gx), length(gy)));
  let facing = abs(dot(N, view.camPos.xyz - p)) / max(dist, 0.1);
  var ground = meadow(p, sx, sy, N, dist, facing, cav, beyond, mac, slant);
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
    ground = hblend(ground, floorL, wood * nearK * (1.0 - herbs), nearK);
  }
  // canopy: dark between the crowns, lighter on their tops
  // Individual crowns filter to a mean at range. Keep the 20-80 m
  // clumps of uneven age that are still resolved on the hillside.
  let grove = sat(0.46 + (cr.r - 0.5) * 1.9 + (m60.r - 0.5) * 1.6 + (m400.g - 0.4) * 0.5);
  let canopy = mix(${CANOPY_DARK}, ${CANOPY_LIT}, mix(grove, crown, 0.3 + 0.48 * crownK)) * (0.46 + 0.72 * m60.r + 0.6 * m400.g)
      * mix(vec3f(0.87, 1.05, 0.92), vec3f(1.52, 1.33, 0.77), sat(alpine * m400.g + m60.g * 0.42));
  // Beyond planted detail, feather upland forest into clumps and treeline scrub (Körner 2003). The valley floor
  // stays open.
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
  if (wDirt > 0.0) { ground = hblend(ground, dirt, wDirt, nearK); }
${country ? `  var tended = 0.0; var inField = 0.0; var rowRelief = 0.0;
  let fq = fieldCoord(p.xz);
  let dqx = abs(dpdx(fq.x)) + abs(dpdy(fq.x));
  let dqy = abs(dpdx(fq.y)) + abs(dpdy(fq.y));
  if (plot > 0.0) {
    // ---- fields in June: pasture, standing and mown hay, wheat and barley with their tramlines, young maize, fallow.
    // The plot hash picks the crop; rows, swaths and tramlines run along one axis of the field frame.
    let fc = fieldCell(p.xz, tu.fieldSize);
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
    ground = hblend(ground, scree, wScreeW, nearK);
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
    let wash = sat(runnel * 0.48 + (1.0 - alpine) * (talus * 0.25 + fM.r * 0.52 + 0.24));
    rockTint *= mix(vec3f(1.0), vec3f(0.46, 0.5, 0.42), wash);
    rock.c *= rockTint * (0.69 + 0.48 * gu.r + 0.27 * m60.g) * (1.0 - 0.3 * joint);
  }
  var s = surfaceDefault();
  var L = ground;
  if (wRock > 0.0) { L = hblend(ground, rock, wRock, nearK); }

  // shoreline pebbles
  ${env.lake ? `if (shore > 0.0) {
    let peb = ${deepAt('GRAVEL')};
    L = hblend(L, peb, shore, nearK);
    // (wet up to the run-up of the lake's small waves and the water drawn up the gravel: a hand's breadth or two)
    let wet = smoothstep(0.25, 0.02, alt - ${(env.lake.level || 0).toFixed(2)});
    L.c *= mix(1.0, 0.45, wet);
    L.r = mix(L.r, 0.35, wet * 0.8);
  }` : ''}

  // snow last
  if (wSnow > 0.0) {
    var snow = layAvg(${MAT.SNOW});
    if (nearK > 0.0 && wSnow > 0.002) { snow = layMix(snow, ${deepAt('SNOW')}, nearK); }
    L = hblend(L, snow, wSnow, nearK);
  }
  // paving: the pit apron of a surveyed circuit with its lines, and the paddocks, roads and promenades (grounds.js)
  var apronW = ${surveyed ? 'smoothstep(1.55, 1.95, nI.w)' : '0.0'};
  if (wN > 0.0) {
    let pv = textureSampleLevel(paving, sampClamp, (p.xz - tu.nearOrigin) / tu.nearSize, 0.0).rg;
    let pw = max(fwidth(pv.r), 0.05);
    // (the edge of old asphalt crumbles into the grass, and a bank is never paved)
    let edge = pv.r + ((m9.g - 0.39) * 0.14 + (ground.h - 0.5) * 0.12) * (1.0 - pv.g);
    let paveW = smoothstep(0.5 - pw, 0.5 + pw, edge) * (1.0 - smoothstep(0.028, 0.036, incline + (m9.g - 0.39) * 0.012)) * (1.0 - apronW);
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
  let fine4 = 1.0 - smoothstep(0.6, 1.5, fp);
  let jointK = 1.0 - smoothstep(3.0, 7.0, fp);
  // (hummocks and tussocks are read from the noise's coarse mips: its fine grain, let alone the blades' and leaves' own
  // height, taken for decimetres of relief, turned every one of them into a cliff and the ground into crumbs)
  var grassH = 0.0;
  if (fp < 1.5) {
    let lod = log2(max(fp, 1e-3));
    let hummock = textureSampleLevel(noiseTex, sampAniso, p.xz / 31.0 + vec2f(0.71, 0.53), max(3.0, lod + 5.045)).r - 0.5;
    let tussock = textureSampleLevel(noiseTex, sampAniso, p.xz / 9.1 + vec2f(0.13, 0.87), max(3.5, lod + 6.807)).r - 0.5;
    grassH = hummock * 0.5 * fine4 + tussock * 0.4 * (1.0 - smoothstep(0.1, 0.4, fp));
  }
  // Differentiate each relief before blending it. A boundary between
  // two materials has no height of its own (especially snow on rock).
  let bedH = hard * 3.4 - runnel * 5.2 - joint * 2.9 * jointK + m9.a * 2.3 * fine4 - seam * 0.85 * partRes * jointK;
  let detail = vec3f(bedH, gu.r, crown);
  // Relief is unresolved on distant, edge-on surfaces. Their apparent
  // width varies sharply between the two triangles of a coarse terrain cell.
  let visible = mix(smoothstep(0.28, 0.67, facing), 1.0, nearK);
  let stands = visible * farForest * (1.0 - smoothstep(6.0, 16.0, fp)) * ${country ? '1.5' : '6.0'};
  let rockDetail = visible * rockK * (1.0 - smoothstep(2.0, 16.0, fp) * 0.9);
  let weight = vec3f(rockDetail, rockDetail * (9.0 + 17.0 * m60.r) + wScree * (1.0 - wSnow) * 5.0, farForest * ${CROWN_H} * crownK);
  let relief = inField * rowRelief * (1.0 - apronW)
    + wild * (1.0 - apronW) * (1.0 - farForest) * (1.0 - wRock) * (1.0 - tended) * grassH;
  let Nr = bumpH(N, sx, sy, dpdxFine(relief) + dot(dpdxFine(detail), weight) + dpdxFine(grove) * stands,
    dpdyFine(relief) + dot(dpdyFine(detail), weight) + dpdyFine(grove) * stands);
  let dn = normalize(Nr + vec3f(L.n.x, 0.0, L.n.y) * 0.9);
  let rn = normalize(rockN + (Nr - N));
  s.N = normalize(mix(Nr, mix(dn, rn, wRock * (1.0 - wSnow)), nearK));
  s.albedo = L.c;
  s.roughness = L.r;
  let reliefAo = 1.0 - rockK * (runnel * 0.4 + joint * 0.3 + (1.0 - hard) * 0.12 + parting * 0.25) - farForest * (1.0 - crown) * ${CROWN_AO};
  s.ao = sat(1.0 - cav * mix(0.62, 1.2, wN)) * mix(1.0, 0.8, farForest) * skyVis;
  s.fine = L.ao * reliefAo;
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
    let front = windFront(windAxes(p.xz, view.wind, 0.0));
    s.N = normalize(s.N - vec3f(view.wind.x, 0.0, view.wind.y) * (0.034 * front * view.wind.z * gusty));
  }
  // (rain falling rings the puddles; filtered by the pixel's footprint, so they turn to a ruffled sheet far off)
  let wet = wettenPooled(s, in.world, L.h, pool, N, (1.0 - bare) * (1.0 - wSnow), fp);
  return packG(wet, pixelVelocity(in.pos, in.prev));
}`;
};

// A short strip reuses the last row's vertices in a small batch. The
// full grid alternates diagonals. Once the CDLOD morph has collapsed the
// odd vertices onto the even ones, only the odd-odd cells survive, all
// with the same diagonal. Both grids share vertices and winding.
function gridIndices(n, step, indices = new Uint16Array((n / step) ** 2 * 6), i = 0) {
  const m = n / step, strip = Math.ceil(m / Math.ceil(m / 7));
  for (let x0 = 0; x0 < m; x0 += strip) {
    const end = Math.min(x0 + strip, m);
    for (let z = 0; z < m; z++) for (let x = x0; x < end; x++) {
      const a = (z * (n + 1) + x) * step, b = a + step, c = a + (n + 1) * step, d = c + step;
      indices.set(step === 1 && ((x + z) & 1) ? [a, c, b, b, c, d] : [a, c, d, a, d, b], i);
      i += 6;
    }
  }
  return indices;
}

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
    const L0 = T.farSize / T.leafSize, boost = profile(this.env).boost;
    this.lod = Array.from({ length: T.levels }, (_, l) => (1 << l) * (1 + boost * smoothstep(2, 5, l)));
    const mn = new Float32Array(L0 * L0).fill(Infinity), mx = new Float32Array(L0 * L0).fill(-Infinity);
    // Each map covers an integral number of leaves centred on the same
    // point. Include the far map's bilinear border in the leaf bounds.
    for (const [map, res, size, pad] of [[cpu.farH, T.farRes, T.farSize, 1], [cpu.nearH, T.nearRes, T.nearSize, 0]]) {
      const leaves = size / T.leafSize, start = Math.round((L0 - leaves) / 2), per = res / leaves;
      for (let z = 0; z < leaves; z++, yield) for (let x = 0; x < leaves; x++) {
        const i = (start + z) * L0 + start + x;
        const x0 = Math.max(0, x * per - pad), x1 = Math.min(res, (x + 1) * per + pad);
        const z0 = Math.max(0, z * per - pad), z1 = Math.min(res, (z + 1) * per + pad);
        let lo = mn[i], hi = mx[i];
        for (let j = z0; j < z1; j++) for (let k = j * res + x0; k < j * res + x1; k++) {
          const v = map[k];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        mn[i] = lo; mx[i] = hi;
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
    const N = this.gridN >> 1;
    const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, VF = V | F;
    const heights = gpu.features.has('float32-filterable') ? {} : { sampleType: 'unfilterable-float' };
    this.layout = bindLayout({
      label: 'terrain',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
        ...[1, 2].map((binding) => ({ binding, visibility: V, texture: heights })),
        ...[3, 4, 5, 6, 7, 9].map((binding) => ({ binding, visibility: F, texture: {} })),
        { binding: 8, visibility: V, texture: {} },
      ],
    });
    this.uboData = new Float32Array(16);
    this.ubo = uniformBuffer('terrain', this.uboData.byteLength);
    this._writeUbo();
    const t = this.tex;
    const views = [t.heightNear, t.heightFar, t.normalNear, t.normalFar, t.nearInfo, t.forest, t.farMat, t.farPyr, t.paving];
    this.group = layoutGroup(this.layout, [this.ubo, ...views]);
    // grid mesh
    const verts = new Float32Array((N + 1) * (N + 1) * 2);
    for (let z = 0; z <= N; z++) for (let x = 0; x <= N; x++) { verts[(z * (N + 1) + x) * 2] = x; verts[(z * (N + 1) + x) * 2 + 1] = z; }
    this.vb = vertexBuffer('terrain-grid', verts);
    // One index buffer for all three pitches. The full and collapsed
    // batches can share both vertex bindings and vary just their ranges.
    const count = N * N * 6;
    const indices = new Uint16Array(count + count / 4 + count / 16);
    this.grids = { 1: { count, first: 0 }, 2: { count: count / 4, first: count }, 4: { count: count / 16, first: count + count / 4 } };
    for (const step of [1, 2, 4]) gridIndices(N, step, indices, this.grids[step].first);
    this.ib = indexBuffer('terrain-idx', indices);
    this.nodeDataEven = new Float32Array(MAX_NODES * NODE_FLOATS);
    this.nodeBuf = buffer('terrain-nodes', (CASCADES + 1) * MAX_NODES * NODE_BYTES, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    this.nodeData = new Float32Array(MAX_NODES * NODE_FLOATS);
    this.count = 0; this.countEven = 0;
    this.sun = Array.from({ length: CASCADES }, () => ({}));

    const module = shader('terrain', TERRAIN_WGSL(this.env, this.tex.surveyed));
    const layout = pipelineLayout(frameBindGroupLayout(), this.layout);
    const buffers = [
      { arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] },
      { arrayStride: 16, stepMode: 'instance', attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
    ];
    const vertex = { module, entryPoint: 'vs', buffers };
    [this.pipeShadow, this.pipeGBuffer] = await Promise.all([renderPipeline({
      // Only a slope facing away from the sun can cast onto ground in
      // front of it. Ignore the lit side so the road doesn't shade itself.
      label: 'terrain-shadow', layout, vertex: { ...vertex, entryPoint: 'vs_shadow' },
      primitive: shadowPrimitive('front'), depthStencil: depthShadow(),
    }), gbufferPipeline('terrain-gbuffer', layout, module, { buffers, cullMode: 'back' })]);
  }

  _writeUbo() {
    const T = TERRAIN;
    this.uboData.set([T.nearOrigin[0], T.nearOrigin[1], T.nearSize, T.farSize, T.farOrigin[0], T.farOrigin[1], this.gridN, this.r0,
      T.nearRes, T.farRes, this.env.treeLine, this.env.trees?.reach || 0, this.env.fields?.size || 0]);
    gpu.device.queue.writeBuffer(this.ubo, 0, this.uboData);
  }

  // Selects quadtree nodes for the main camera view. Nodes whose every vertex lies beyond 0.96 of
  // their CDLOD morph range use the collapsed even-vertex grid (the full grid is fully degenerate
  // between even vertices there, so the rendered surface is identical with a quarter of the triangles).
  select(planes, planeCount, lodPos, layer = 0) {
    const T = TERRAIN, out = this.nodeData, outEven = this.nodeDataEven, { r0, lod } = this;
    let count = 0, countEven = 0;
    const cx = lodPos[0], cy = lodPos[1], cz = lodPos[2];
    const rec = (level, nx, nz) => {
      const size = T.leafSize * (1 << level), dim = (T.farSize / T.leafSize) >> level;
      const x0 = T.farOrigin[0] + nx * size, z0 = T.farOrigin[1] + nz * size;
      const mn = this.mins[level][nz * dim + nx], mx = this.maxs[level][nz * dim + nx];
      if (!aabbInFrustum(planes, planeCount, x0, mn - 1, z0, x0 + size, mx + 1, z0 + size)) return;
      if (level > 0) {
        const range = r0 * lod[level - 1];
        const dx = Math.max(x0 - cx, 0, cx - (x0 + size)), dy = Math.max(mn - cy, 0, cy - mx), dz = Math.max(z0 - cz, 0, cz - (z0 + size));
        if (dx * dx + dy * dy + dz * dz < range * range) {
          for (let q = 0; q < 4; q++) rec(level - 1, nx * 2 + (q & 1), nz * 2 + (q >> 1));
          return;
        }
      }
      // The closest corner may still be in transition while most of
      // the tile has already reached the parent surface.
      const half = size * 0.5, lim = 0.96 * (r0 * lod[level]) + 1;
      for (let q = 0; q < 4 && count + countEven < MAX_NODES; q++) {
        const x = x0 + (q & 1) * half, z = z0 + (q >> 1) * half;
        if (!aabbInFrustum(planes, planeCount, x, mn - 1, z, x + half, mx + 1, z + half)) continue;
        const dx = Math.max(x - cx, 0, cx - (x + half)), dz = Math.max(z - cz, 0, cz - (z + half));
        const even = dx * dx + dz * dz >= lim * lim;
        const dst = even ? outEven : out, i = (even ? countEven++ : count++) * NODE_FLOATS;
        dst[i] = x0; dst[i + 1] = z0; dst[i + 2] = size; dst[i + 3] = level * 4 + q;
      }
    };
    rec(T.levels - 1, 0, 0);
    const ranges = layer ? this.sun[layer-1] : this, base = layer * MAX_NODES * NODE_BYTES;
    ranges.count = count; ranges.countEven = countEven;
    if (count) gpu.device.queue.writeBuffer(this.nodeBuf, base, out, 0, count * NODE_FLOATS);
    if (countEven) gpu.device.queue.writeBuffer(this.nodeBuf, base + count * NODE_BYTES, outEven, 0, countEven * NODE_FLOATS);
  }

  prepare(renderer, view) {
    // A snapped distance makes whole bands jump as the lens zooms.
    // Keep the CPU and shader in step and the 2:1 neighbour bound (96√2).
    const r0 = Math.fround(clamp(150 * (renderer.lodScale || 1), 140, 225));
    if (r0 !== this.r0) { this.r0 = r0; this._writeUbo(); }
    for (const [i, shadow] of renderer.shadows.views.entries()) {
      if (renderer.shadows.refresh[i]) this.select(shadow.planes, shadow.planeCount, view.pos, i+1);
    }
    this.select(view.planes, view.planeCount, view.pos);
  }

  // The sun draws have been submitted. Use one of their four node
  // ranges per mirror, morphing around the same eye as the vertex shader.
  cullView(view, v) {
    const i = v - MIRROR_RUNS;
    this.sun[i].step = view.terrainStep;
    this.select(view.planes, view.planeCount, view.pos, i + 1);
  }

  draw(pass, kind, layer) {
    const cast = kind === 'shadow';
    if (!cast && kind !== 'gbuffer') return;
    if (!cast && layer) layer -= MIRROR_RUNS - 1;
    const { count, countEven, step } = layer ? this.sun[layer - 1] : this;
    const total = count + countEven;
    if (!total) return;
    pass.setPipeline(cast ? this.pipeShadow : this.pipeGBuffer);
    pass.setBindGroup(1, this.group);
    pass.setVertexBuffer(0, this.vb);
    pass.setVertexBuffer(1, this.nodeBuf, (layer || 0) * MAX_NODES * NODE_BYTES, total * NODE_BYTES);
    pass.setIndexBuffer(this.ib, 'uint16');
    if (!cast && step > 1) {
      const grid = this.grids[step];
      pass.drawIndexed(grid.count, total, grid.first);
    } else {
      if (count) pass.drawIndexed(this.grids[1].count, count);
      if (countEven) pass.drawIndexed(this.grids[2].count, countEven, this.grids[2].first, 0, count);
    }
  }
}

export { Terrain, gridIndices };
