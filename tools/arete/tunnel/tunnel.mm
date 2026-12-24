// The wind tunnel's host program: tunnel CONFIG.json OUT_DIR
//   { "mesh": file of mesh.mjs whose `parts` number the groups, "dx": finest cell (m), "speed": m/s, "settle": , "average": in car lengths, "length": m,
//     "domain": [x0, x1, y1, z1], "boxes": [[x0, x1, y1, z1], ...] from coarse to fine, "axles": [sFront, sRear], "half": true,
//     "wheels": [[group, s, h, radius], ...], "porous": [[x0, x1, y0, y1, z0, z1], ...], "resistance": per cell, "ride": [front, rear] (m, up), "wall": 1 | 0 }
// Car frame: s aft, w right, h up; the air moves along +s. Writes result.json, history.csv, wall.bin (cell places, pressure, force) and slices.bin.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <simd/simd.h>
#include <vector>
#include <array>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <chrono>
#include <functional>
#include <map>
using namespace std;
typedef array<double, 3> V3;
struct LevelC { simd_uint3 n; uint32_t count; float nu, u, cs2; uint32_t flags; simd_uint3 childOrigin; uint32_t childStride; simd_uint3 childN; uint32_t childCount; float porous, wallModel; simd_float2 pad; };
struct NearC { float n[3]; float area; float v[3]; float d; uint8_t q[20]; uint32_t cell; };
struct Cut { uint8_t q[18]; int8_t group; float n[3], d, area, sum; };
struct ForceC { float f[3]; float p; };
struct Grid { double dx; V3 origin; int n[3]; size_t count; vector<uint8_t> type; vector<uint32_t> nearIndex; vector<NearC> near; LevelC c{}; id<MTLBuffer> f[2], tb, ib, nb, fb, mb; int cur = 0;
  size_t at(int x, int y, int z) const { return x + (size_t)n[0] * (y + (size_t)n[1] * z); } };
static double num(NSDictionary* d, NSString* k, double other) { id x = d[k]; return x ? [x doubleValue] : other; }
static vector<double> list(id x) { vector<double> v; for (id e in (NSArray*)x) v.push_back([e doubleValue]); return v; }
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } while (0)
static const float U = 0.08f;

int main(int argc, char** argv) { @autoreleasepool {
  if (argc < 3) DIE("tunnel CONFIG.json OUT_DIR");
  NSString* out = @(argv[2]); [NSFileManager.defaultManager createDirectoryAtPath:out withIntermediateDirectories:YES attributes:nil error:nil];
  NSData* cd = [NSData dataWithContentsOfFile:@(argv[1])]; if (!cd) DIE("no config"); NSError* err = nil; NSDictionary* cfg = [NSJSONSerialization JSONObjectWithData:cd options:0 error:&err]; if (!cfg) DIE("%s", err.description.UTF8String);
  double dx = num(cfg, @"dx", .015), speed = num(cfg, @"speed", 60), length = num(cfg, @"length", 4.6), settle = num(cfg, @"settle", 5), average = num(cfg, @"average", 3); bool half = num(cfg, @"half", 1) > 0;
  auto dom = list(cfg[@"domain"]); vector<vector<double>> boxes; for (id b in cfg[@"boxes"]) boxes.push_back(list(b)); int levels = (int)boxes.size() + 1; auto axles = list(cfg[@"axles"]); auto ride = cfg[@"ride"] ? list(cfg[@"ride"]) : vector<double>{0, 0};
  // ---- grids: every box starts and ends on whole cells of the level above, with a ring of ghosts one such cell wide
  vector<Grid> G(levels);
  for (int l = 0; l < levels; l++) {
    Grid& g = G[l]; g.dx = dx * (1 << (levels - 1 - l)); auto b = l ? boxes[l - 1] : dom; double y0 = half ? 0 : -b[2];
    if (!l) { g.origin = {b[0], y0, 0}; g.n[0] = lround((b[1] - b[0]) / g.dx); g.n[1] = lround((b[2] - y0) / g.dx); g.n[2] = lround(b[3] / g.dx); }
    else { Grid& k = G[l - 1]; int lo[3], hi[3]; double A[3] = {b[0], y0, 0}, B[3] = {b[1], b[2], b[3]};
      for (int a = 0; a < 3; a++) { lo[a] = lround((A[a] - k.origin[a]) / k.dx); hi[a] = lround((B[a] - k.origin[a]) / k.dx); }
      bool plane = half; for (int a = 0; a < 3; a++) { bool wall = a == 2 || (a == 1 && plane); if (!wall) lo[a] -= 1; hi[a] += 1; g.origin[a] = k.origin[a] + lo[a] * k.dx; g.n[a] = 2 * (hi[a] - lo[a]); }
      k.c.childOrigin = simd_make_uint3(lo[0], lo[1], lo[2]); k.c.childN = simd_make_uint3(g.n[0], g.n[1], g.n[2]); }
    g.count = (size_t)g.n[0] * g.n[1] * g.n[2]; g.type.assign(g.count, 0);
  }
  for (int l = 0; l + 1 < levels; l++) G[l].c.childCount = (uint32_t)G[l + 1].count;
  for (int l = 1; l < levels; l++) { Grid &g = G[l], &k = G[l - 1];
    for (int z = 0; z < g.n[2]; z++) for (int y = 0; y < g.n[1]; y++) for (int x = 0; x < g.n[0]; x++) if (x < 2 || x >= g.n[0] - 2 || y >= g.n[1] - 2 || (!half && y < 2) || z >= g.n[2] - 2) g.type[g.at(x, y, z)] = 2;
    for (int z = 0; z < g.n[2]; z += 2) for (int y = 0; y < g.n[1]; y += 2) for (int x = 0; x < g.n[0]; x += 2) if (g.type[g.at(x, y, z)] == 0) k.type[k.at(k.c.childOrigin.x + x / 2, k.c.childOrigin.y + y / 2, k.c.childOrigin.z + z / 2)] = 3; }
  // ---- the car, on the finest level: where its sheets cut the links between cells
  Grid& F = G[levels - 1]; NSData* md = [NSData dataWithContentsOfFile:cfg[@"mesh"]]; if (!md) DIE("no mesh"); const uint8_t* raw = (const uint8_t*)md.bytes; uint32_t nv = ((uint32_t*)raw)[0], nt = ((uint32_t*)raw)[1];
  const float* P = (const float*)(raw + 8); const uint8_t* part = raw + 8 + nv * 24 + nv; size_t pad = (4 - (2 * (size_t)nv) % 4) % 4; const uint32_t* I = (const uint32_t*)(raw + 8 + nv * 24 + 2 * (size_t)nv + pad);
  vector<array<double, 4>> wheels; for (id w in cfg[@"wheels"]) { auto q = list(w); wheels.push_back({q[0], q[1], q[2], q[3]}); }
  auto isWheel = [&](int g) { for (auto& w : wheels) if ((int)w[0] == g) return true; return false; };
  static const int D18[18][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1},{1,1,0},{-1,-1,0},{1,-1,0},{-1,1,0},{1,0,1},{-1,0,-1},{1,0,-1},{-1,0,1},{0,1,1},{0,-1,-1},{0,1,-1},{0,-1,1}};
  vector<uint32_t> slot(F.count, 0); vector<Cut> cuts; size_t lost = 0; vector<uint8_t> shade((size_t)F.n[1] * F.n[2], 0); double wetted = 0, unplaced = 0; vector<array<double, 12>> skin; skin.reserve(nt);
  for (uint32_t t = 0; t < nt; t++) {
    double p[3][3], c[3], e[3], f[3]; int g = part[I[3 * t]]; bool wheel = isWheel(g);
    for (int k = 0; k < 3; k++) { uint32_t v = I[3 * t + k]; for (int a = 0; a < 3; a++) p[k][a] = P[3 * v + a]; if (!wheel) p[k][2] += ride[0] + (ride[1] - ride[0]) * (p[k][0] - axles[0]) / (axles[1] - axles[0]); for (int a = 0; a < 3; a++) p[k][a] = (p[k][a] - F.origin[a]) / F.dx - .5; }   // in cells, whole numbers at their centres
    for (int a = 0; a < 3; a++) { e[a] = p[1][a] - p[0][a]; f[a] = p[2][a] - p[0][a]; } c[0] = e[1] * f[2] - e[2] * f[1]; c[1] = e[2] * f[0] - e[0] * f[2]; c[2] = e[0] * f[1] - e[1] * f[0]; double l = sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]); if (l < 1e-12) continue; for (int a = 0; a < 3; a++) c[a] /= l;
    skin.push_back({p[0][0], p[0][1], p[0][2], p[1][0], p[1][1], p[1][2], p[2][0], p[2][1], p[2][2], l / 2, 0, 0});
    int lo[3], hi[3]; bool off = false; for (int a = 0; a < 3; a++) { double m0 = min({p[0][a], p[1][a], p[2][a]}), m1 = max({p[0][a], p[1][a], p[2][a]}); if (m1 > F.n[a] - 4 || (m0 < 3 && a == 0) || !isfinite(m0) || !isfinite(m1)) off = true; lo[a] = max(0, (int)ceil(m0 - 1)); hi[a] = min(F.n[a] - 1, (int)floor(m1 + 1)); } lost += off;
    { double D = e[1] * f[2] - e[2] * f[1]; if (fabs(D) > 1e-12) for (int z = max(0, lo[2]); z <= hi[2]; z++) for (int y = max(0, lo[1]); y <= hi[1]; y++) { double s = ((y - p[0][1]) * f[2] - (z - p[0][2]) * f[1]) / D, r = (e[1] * (z - p[0][2]) - e[2] * (y - p[0][1])) / D; if (s >= -1e-9 && r >= -1e-9 && s + r <= 1 + 1e-9) shade[y + (size_t)F.n[1] * z] = 1; } }
    for (int z = lo[2]; z <= hi[2]; z++) for (int y = lo[1]; y <= hi[1]; y++) for (int x = lo[0]; x <= hi[0]; x++) {
      double o[3] = {p[0][0] - x, p[0][1] - y, p[0][2] - z}, h = o[0] * c[0] + o[1] * c[1] + o[2] * c[2]; if (fabs(h) > 1.42) continue; size_t i = F.at(x, y, z); if (F.type[i] == 2) continue;
      for (int d = 0; d < 18; d++) { const int* D = D18[d]; double dn = D[0] * c[0] + D[1] * c[1] + D[2] * c[2]; if (fabs(dn) < 1e-9) continue; double q = h / dn; if (q < 0 || q > 1) continue;
        double b[3] = {q * D[0] - o[0], q * D[1] - o[1], q * D[2] - o[2]};      // the meeting point from the triangle's first corner; inside if both its shares fit
        double ee = e[0] * e[0] + e[1] * e[1] + e[2] * e[2], ff = f[0] * f[0] + f[1] * f[1] + f[2] * f[2], ef = e[0] * f[0] + e[1] * f[1] + e[2] * f[2], be = b[0] * e[0] + b[1] * e[1] + b[2] * e[2], bf = b[0] * f[0] + b[1] * f[1] + b[2] * f[2], det = ee * ff - ef * ef; if (det < 1e-18) continue; double spare = .12 / sqrt(det), se = spare * sqrt(ff), re = spare * sqrt(ee), sum = spare * sqrt(ee + ff - 2 * ef);      // sheets reach an eighth of a cell past their edges, which closes hairline joints
        double s = (be * ff - bf * ef) / det, r = (bf * ee - be * ef) / det; if (s < -se || r < -re || s + r > 1 + sum) continue;
        if (!slot[i]) { cuts.push_back({}); slot[i] = (uint32_t)cuts.size(); cuts.back().d = 9; } Cut& C = cuts[slot[i] - 1]; uint8_t v = (uint8_t)max(1L, lround(q * 255)); if (C.q[d] && C.q[d] <= v) continue; C.q[d] = v;
        double side = h > 0 ? -1 : 1, w = d < 6 ? 1 : .5; for (int a = 0; a < 3; a++) C.n[a] += w * side * c[a]; C.sum += w; if (fabs(h) < C.d) { C.d = fabs(h); C.group = g; } } } }
  if (lost) printf("WARNING: %zu triangles of the car lie outside the finest box\n", lost);
  { vector<uint8_t> seen(F.count, 0); vector<size_t> stack{F.at(0, F.n[1] - 1, F.n[2] - 1)}; seen[stack[0]] = 1; size_t sy = F.n[0], sz = (size_t)F.n[0] * F.n[1];       // cells that the air cannot reach
    while (!stack.empty()) { size_t i = stack.back(); stack.pop_back(); int q[3] = {(int)(i % sy), (int)((i / sy) % F.n[1]), (int)(i / sz)}; for (int d = 0; d < 6; d++) { int X = q[0] + D18[d][0], Y = q[1] + D18[d][1], Z = q[2] + D18[d][2]; if (X < 0 || Y < 0 || Z < 0 || X >= F.n[0] || Y >= F.n[1] || Z >= F.n[2]) continue; if (slot[i] && cuts[slot[i] - 1].q[d]) continue; size_t j = F.at(X, Y, Z); if (slot[j] && cuts[slot[j] - 1].q[d ^ 1]) continue; if (!seen[j]) { seen[j] = 1; stack.push_back(j); } } }
    size_t filled = 0; for (size_t i = 0; i < F.count; i++) if (!seen[i] && F.type[i] == 0) { F.type[i] = 1; filled++; } printf("filled %.4f m3 inside\n", filled * pow(F.dx, 3)); }
  for (id one in cfg[@"solid"]) {        // rooms whose air stands still: [seed s, w, h, box s0, s1, w0, w1, h0, h1]
    auto b = list(one); auto cell = [&](double v, int a) { return (int)floor((v - F.origin[a]) / F.dx); }; int lo[3] = {cell(b[3], 0), max(0, cell(b[5], 1)), max(0, cell(b[7], 2))}, hi[3] = {cell(b[4], 0), cell(b[6], 1), cell(b[8], 2)}; size_t sy = F.n[0], sz = (size_t)F.n[0] * F.n[1], first = F.at(cell(b[0], 0), cell(b[1], 1), cell(b[2], 2)), count = 0, touch = 0;
    vector<uint8_t> seen(F.count, 0); vector<size_t> stack{first}; map<size_t, size_t> from; size_t leak = 0; seen[first] = 1;
    for (size_t at = 0; at < stack.size(); at++) { size_t i = stack[at]; count++; int q[3] = {(int)(i % sy), (int)((i / sy) % F.n[1]), (int)(i / sz)}; for (int d = 0; d < 6; d++) { int X[3] = {q[0] + D18[d][0], q[1] + D18[d][1], q[2] + D18[d][2]}; bool in = true; for (int a = 0; a < 3; a++) if (X[a] < lo[a] || X[a] > hi[a]) in = false; if (slot[i] && cuts[slot[i] - 1].q[d]) continue; if (!in) { if (X[1] >= 0) { if (!touch) leak = i; touch++; } continue; } size_t j = F.at(X[0], X[1], X[2]); if (slot[j] && cuts[slot[j] - 1].q[d ^ 1]) continue; if (!seen[j]) { seen[j] = 1; from[j] = i; stack.push_back(j); } } }
    if (touch) { printf("WARNING: a room leaks; the way out:"); for (size_t was = 0; leak != first; was = leak - from[leak], leak = from[leak]) if (was != leak - from[leak]) printf(" (%.4f %.4f %.4f)", F.origin[0] + (leak % sy + .5) * F.dx, F.origin[1] + ((leak / sy) % F.n[1] + .5) * F.dx, F.origin[2] + (leak / sz + .5) * F.dx); printf("\n"); } else for (size_t i : stack) if (F.type[i] == 0) F.type[i] = 1;
    printf("room of %.3f m3 (half car), %zu cells of its box open\n", count * pow(F.dx, 3), touch); }
  for (auto& s : skin) {        // the skin's area goes to the cells of air it touches, on either side
    double e[3], f[3], c[3]; for (int a = 0; a < 3; a++) { e[a] = s[3 + a] - s[a]; f[a] = s[6 + a] - s[a]; } c[0] = e[1] * f[2] - e[2] * f[1]; c[1] = e[2] * f[0] - e[0] * f[2]; c[2] = e[0] * f[1] - e[1] * f[0]; double l = sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]), longest = max({sqrt(e[0]*e[0]+e[1]*e[1]+e[2]*e[2]), sqrt(f[0]*f[0]+f[1]*f[1]+f[2]*f[2])}); int m = max(1, (int)ceil(longest / .5)); double bit = s[9] / (m * (double)m);
    for (int i = 0; i < m; i++) for (int j = 0; j < 2 * (m - i) - 1; j++) { double r = (i + (j & 1 ? 2. / 3 : 1. / 3)) / m, q = (j / 2 + (j & 1 ? 2. / 3 : 1. / 3)) / m; for (int side = -1; side <= 1; side += 2) { bool any = false, put = false; for (double away : {.5, .25, .75}) { int x[3]; bool in = true; for (int a = 0; a < 3; a++) { x[a] = (int)lround(s[a] + r * e[a] + q * f[a] + side * away * c[a] / l); if (x[a] < 0 || x[a] >= F.n[a]) in = false; } if (!in) continue; size_t k = F.at(x[0], x[1], x[2]); if (F.type[k] == 1) break; if (F.type[k] == 2) continue; any = true; if (slot[k]) { cuts[slot[k] - 1].area += bit; wetted += bit; put = true; break; } } if (any && !put) unplaced += bit; } } }
  for (id one in cfg[@"porous"]) { auto b = list(one); for (int z = 0; z < F.n[2]; z++) for (int y = 0; y < F.n[1]; y++) for (int x = 0; x < F.n[0]; x++) { double c[3] = {F.origin[0] + (x + .5) * F.dx, F.origin[1] + (y + .5) * F.dx, (z + .5) * F.dx}; size_t i = F.at(x, y, z); if (F.type[i] == 0 && c[0] > b[0] && c[0] < b[1] && fabs(c[1]) > b[2] && fabs(c[1]) < b[3] && c[2] > b[4] && c[2] < b[5]) F.type[i] = 4; } }
  // ---- walls: every cell of air with a cut link, or beside a cell inside the car
  F.nearIndex.assign(F.count, 0); vector<uint8_t> nearGroup; double frontal = 0; for (auto s : shade) frontal += s; frontal *= F.dx * F.dx * (half ? 2 : 1);
  for (int z = 0; z < F.n[2]; z++) for (int y = 0; y < F.n[1]; y++) for (int x = 0; x < F.n[0]; x++) { size_t i = F.at(x, y, z); if ((F.type[i] & 7) == 1 || F.type[i] == 2) continue; double away[3] = {0, 0, 0}; int g = 0; bool any = slot[i] > 0;
    for (int d = 0; d < 18; d++) { int X = x + D18[d][0], Y = y + D18[d][1], Z = z + D18[d][2]; if (X < 0 || Y < 0 || Z < 0 || X >= F.n[0] || Y >= F.n[1] || Z >= F.n[2]) continue; size_t j = F.at(X, Y, Z); if ((F.type[j] & 7) != 1) continue; any = true; if (slot[j]) g = cuts[slot[j] - 1].group; for (int a = 0; a < 3; a++) away[a] -= D18[d][a]; }
    if (!any) continue; NearC w{}; double n[3] = {away[0], away[1], away[2]}; w.d = .5; if (slot[i]) { Cut& C = cuts[slot[i] - 1]; memcpy(w.q, C.q, 18); { int shut = 0; bool jaws = false; for (int d = 0; d < 18; d++) shut += C.q[d] > 0; for (int d = 0; d < 18; d += 2) jaws |= C.q[d] && C.q[d + 1]; w.q[18] = shut > 10 || jaws || sqrt(C.n[0] * C.n[0] + C.n[1] * C.n[1] + C.n[2] * C.n[2]) < .75 * C.sum; } g = C.group; w.d = min(1.5f, max(.5f, C.d)); w.area = min(3.f, C.area); if (fabs(C.n[0]) + fabs(C.n[1]) + fabs(C.n[2]) > .05) for (int a = 0; a < 3; a++) n[a] = C.n[a]; }
    double l = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]); if (l < 1e-6) { n[0] = n[1] = 0; n[2] = l = 1; } for (int k = 0; k < 3; k++) w.n[k] = n[k] / l; w.cell = (uint32_t)i;
    for (auto& W : wheels) if ((int)W[0] == g) { double cx = F.origin[0] + (x + .5) * F.dx, cz = (z + .5) * F.dx; w.v[0] = U * (W[2] - cz) / W[3]; w.v[2] = U * (cx - W[1]) / W[3]; float through = w.v[0] * w.n[0] + w.v[2] * w.n[2]; for (int k = 0; k < 3; k++) w.v[k] -= through * w.n[k]; }      // spokes stand still here, so only the slide along the surface counts
    F.nearIndex[i] = (uint32_t)F.near.size(); F.near.push_back(w); nearGroup.push_back(g); F.type[i] |= 8; }
  printf("skin %.3f m2 wetted, %.3f m2 without a cell\n", wetted * F.dx * F.dx * (half ? 2 : 1), unplaced * F.dx * F.dx * (half ? 2 : 1));
  for (int l = 0; l + 1 < levels; l++) { Grid& g = G[l]; for (size_t i = 0; i < g.count; i++) if (g.type[i] == 3) { int x = i % g.n[0], y = (i / g.n[0]) % g.n[1], z = i / ((size_t)g.n[0] * g.n[1]);
    for (int d = 0; d < 18; d++) { int X = x + D18[d][0], Y = y + D18[d][1], Z = z + D18[d][2]; if (X < 0 || Y < 0 || Z < 0 || X >= g.n[0] || Y >= g.n[1] || Z >= g.n[2]) continue; uint8_t& t = g.type[g.at(X, Y, Z)]; if (t == 0) t = 16; } } }
  // ---- GPU
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); NSString* here = [[NSString stringWithUTF8String:__FILE__] stringByDeletingLastPathComponent]; NSString* src = [NSString stringWithContentsOfFile:[here stringByAppendingPathComponent:@"tunnel.metal"] encoding:NSUTF8StringEncoding error:&err]; if (!src) DIE("no shader");
  bool fp16 = num(cfg, @"fp16", 1) > 0; if (fp16) src = [@"#define FP16 1\n" stringByAppendingString:src]; size_t word = fp16 ? 2 : 4;
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err]; if (!lib) DIE("%s", err.description.UTF8String);
  auto pipe = [&](NSString* n) { NSError* e = nil; id<MTLComputePipelineState> s = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&e]; if (!s) fprintf(stderr, "%s\n", e.description.UTF8String); return s; };
  id<MTLComputePipelineState> pStart = pipe(@"start"), pExplode = pipe(@"explode"), pStep = pipe(@"step"); id<MTLCommandQueue> queue = [dev newCommandQueue];
  size_t cells = 0; double updates = 0, bytes = 0;
  for (int l = 0; l < levels; l++) { Grid& g = G[l]; double dt = U * g.dx / speed; g.c.n = simd_make_uint3(g.n[0], g.n[1], g.n[2]); g.c.count = (uint32_t)g.count; g.c.nu = 1.5e-5 * dt / (g.dx * g.dx); g.c.u = U; double cs = num(cfg, @"smagorinsky", .1); g.c.cs2 = cs * cs; g.c.flags = (half ? 2 : 0) | (l ? 0 : 4); g.c.porous = num(cfg, @"resistance", .05); g.c.wallModel = num(cfg, @"wall", 1); g.c.pad = simd_make_float2(num(cfg, @"calm", 0), num(cfg, @"nearest", .25));
    for (int k = 0; k < 2; k++) { g.f[k] = [dev newBufferWithLength:g.count * 19 * word options:MTLResourceStorageModePrivate]; if (!g.f[k]) DIE("out of memory"); } bytes += g.count * 38.0 * word;
    g.tb = [dev newBufferWithBytes:g.type.data() length:g.count options:MTLResourceStorageModeShared]; if (g.near.empty()) { g.near.push_back({}); g.nearIndex.assign(1, 0); }
    g.ib = [dev newBufferWithBytes:g.nearIndex.data() length:g.nearIndex.size() * 4 options:MTLResourceStorageModeShared]; g.nb = [dev newBufferWithBytes:g.near.data() length:g.near.size() * sizeof(NearC) options:MTLResourceStorageModeShared]; g.fb = [dev newBufferWithLength:g.near.size() * sizeof(ForceC) options:MTLResourceStorageModeShared];
    g.mb = [dev newBufferWithLength:g.count * 16 options:MTLResourceStorageModeShared]; cells += g.count; updates += g.count * (double)(1 << l);
    printf("level %d: %d x %d x %d cells of %.1f mm\n", l, g.n[0], g.n[1], g.n[2], g.dx * 1000); }
  printf("%.1f M cells, %.2f GB, %zu wall cells, frontal area %.3f m2\n", cells / 1e6, bytes / 1e9, F.near.size(), frontal); fflush(stdout); if (num(cfg, @"look", 0)) return 0;
  auto run = [&](id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> s, Grid& g) { [e setComputePipelineState:s]; NSUInteger w = s.threadExecutionWidth; [e dispatchThreads:MTLSizeMake(g.n[0], g.n[1], g.n[2]) threadsPerThreadgroup:MTLSizeMake(w, max<NSUInteger>(1, min<NSUInteger>(8, s.maxTotalThreadsPerThreadgroup / w)), 1)]; };
  { id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; for (auto& g : G) for (int k = 0; k < 2; k++) { [e setBuffer:g.f[k] offset:0 atIndex:0]; [e setBytes:&g.c length:sizeof(LevelC) atIndex:1]; [e setBuffer:g.tb offset:0 atIndex:2]; run(e, pStart, g); } [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) DIE("%s", cb.error.description.UTF8String); }
  function<void(id<MTLComputeCommandEncoder>, int, uint32_t)> advance = [&](id<MTLComputeCommandEncoder> e, int l, uint32_t gather) { Grid& g = G[l];
    if (l + 1 < levels) for (int s = 0; s < 2; s++) { Grid& c = G[l + 1]; if (!s) { [e setBuffer:c.f[c.cur] offset:0 atIndex:0]; [e setBytes:&c.c length:sizeof(LevelC) atIndex:1]; [e setBuffer:c.tb offset:0 atIndex:2]; [e setBuffer:g.f[g.cur] offset:0 atIndex:3]; [e setBytes:&g.c length:sizeof(LevelC) atIndex:4]; run(e, pExplode, c); } advance(e, l + 1, gather); }
    [e setBuffer:g.f[g.cur] offset:0 atIndex:0]; [e setBytes:&g.c length:sizeof(LevelC) atIndex:1]; [e setBuffer:g.tb offset:0 atIndex:2]; [e setBuffer:g.f[1 - g.cur] offset:0 atIndex:3]; [e setBuffer:g.ib offset:0 atIndex:4]; [e setBuffer:g.nb offset:0 atIndex:5]; [e setBuffer:g.fb offset:0 atIndex:6];
    Grid& c = G[min(l + 1, levels - 1)]; [e setBuffer:c.f[c.cur] offset:0 atIndex:7]; [e setBuffer:g.mb offset:0 atIndex:8]; [e setBytes:&gather length:4 atIndex:9]; run(e, pStep, g); g.cur = 1 - g.cur; };
  int fine = 1 << (levels - 1); double perLength = length / (U * G[0].dx); int block = max(1, (int)lround(perLength / 20)), total = lround((settle + average) * perLength / block) * block, from = lround(settle * perLength / block) * block; long gathered = 0;
  double q = .5 * U * U, areaUnit = F.dx * F.dx * (half ? 2 : 1), wb = axles[1] - axles[0]; map<int, array<double, 6>> sum; vector<ForceC> kept(F.near.size(), ForceC{}); FILE* h = fopen([out stringByAppendingPathComponent:@"history.csv"].UTF8String, "w"); fprintf(h, "lengths,drag,lift,front,rear\n");
  auto t0 = chrono::steady_clock::now(); vector<array<double, 4>> hist; ForceC* fp = (ForceC*)F.fb.contents;
  for (int s = 0; s < total; s += block) { @autoreleasepool { memset(fp, 0, F.near.size() * sizeof(ForceC)); bool avg = s >= from;
      for (int left = block; left > 0;) { int take = min(left, max(1, 48 / fine)); id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; for (int k = 0; k < take; k++) { uint32_t gather = avg && left - k == 1; advance(e, 0, gather); if (gather) gathered++; } [e endEncoding]; [cb commit]; left -= take; if (left <= 0) { [cb waitUntilCompleted]; if (cb.error) DIE("%s", cb.error.description.UTF8String); } }
      double tot[4] = {0, 0, 0, 0}, k = areaUnit / (q * block * fine); for (size_t i = 0; i < F.near.size(); i++) { const NearC& w = F.near[i]; size_t c = w.cell; double x = F.origin[0] + (c % F.n[0] + .5) * F.dx, z = (c / ((size_t)F.n[0] * F.n[1]) + .5) * F.dx, fx = fp[i].f[0] * k, fz = fp[i].f[2] * k; double a = (fz * (axles[1] - x) + fx * z) / wb; tot[0] += fx; tot[1] += fz; tot[2] += a; tot[3] += fz - a;
        if (avg) { auto& g = sum[nearGroup[i]]; g[0] += fx; g[1] += fz; g[2] += fz * (axles[1] - x) / wb; g[3] += fx * z; g[4] += 1; kept[i].p += fp[i].p / (block * fine); for (int d = 0; d < 3; d++) kept[i].f[d] += fp[i].f[d] * k; } }
      hist.push_back({tot[0], tot[1], tot[2], tot[3]}); fprintf(h, "%.3f,%.4f,%.4f,%.4f,%.4f\n", (s + block) / perLength, tot[0], tot[1], tot[2], tot[3]); fflush(h); if (!isfinite(tot[0])) DIE("the flow blew up at %.2f lengths", s / perLength); } }
  fclose(h); double secs = chrono::duration<double>(chrono::steady_clock::now() - t0).count(); int blocks = (total - from) / block;
  double all[4] = {0, 0, 0, 0}, dev2[2] = {0, 0}; int nb = blocks; for (int i = (int)hist.size() - nb; i < (int)hist.size(); i++) for (int k = 0; k < 4; k++) all[k] += hist[i][k] / nb; for (int i = (int)hist.size() - nb; i < (int)hist.size(); i++) for (int k = 0; k < 2; k++) dev2[k] += pow(hist[i][k] - all[k], 2) / nb;
  FILE* r = fopen([out stringByAppendingPathComponent:@"result.json"].UTF8String, "w"); fprintf(r, "{\"CdA\":%.4f,\"ClA\":%.4f,\"front\":%.4f,\"rear\":%.4f,\"frontal\":%.4f,\"sdDrag\":%.4f,\"sdLift\":%.4f,\"seconds\":%.0f,\"gups\":%.2f,\"groups\":{", all[0], all[1], all[2], all[3], frontal, sqrt(dev2[0]), sqrt(dev2[1]), secs, updates * total / secs / 1e9);
  bool first = true; for (auto& [g, v] : sum) { fprintf(r, "%s\"%d\":[%.4f,%.4f,%.4f,%.4f]", first ? "" : ",", g, v[0] / blocks, v[1] / blocks, v[2] / blocks, v[3] / blocks); first = false; } fprintf(r, "}}\n"); fclose(r);
  printf("CdA %.3f  ClA %.3f (front %.3f, rear %.3f)  Cd %.3f  in %.0f s, %.2f G updates/s\n", all[0], all[1], all[2], all[3], all[0] / frontal, secs, updates * total / secs / 1e9);
  FILE* wf = fopen([out stringByAppendingPathComponent:@"wall.bin"].UTF8String, "wb"); for (size_t i = 0; i < F.near.size(); i++) { size_t c = F.near[i].cell; float v[11] = {(float)(F.origin[0] + (c % F.n[0] + .5) * F.dx), (float)(F.origin[1] + ((c / F.n[0]) % F.n[1] + .5) * F.dx), (float)((c / ((size_t)F.n[0] * F.n[1]) + .5) * F.dx), F.near[i].n[0], F.near[i].n[1], F.near[i].n[2], (float)(kept[i].p / blocks / q), (float)(kept[i].f[0] / blocks), (float)(kept[i].f[1] / blocks), (float)(kept[i].f[2] / blocks), (float)nearGroup[i]}; fwrite(v, 4, 11, wf); } fclose(wf);
  FILE* sf = fopen([out stringByAppendingPathComponent:@"slices.bin"].UTF8String, "wb"); auto planes = cfg[@"slices"] ? list(cfg[@"slices"]) : vector<double>{.01, .5};      // planes w = constant, on every level: mean speed along s, up, and pressure
  for (auto& g : G) for (double w : planes) { int y = (w - g.origin[1]) / g.dx; if (y < 0 || y >= g.n[1]) continue; float head[7] = {(float)w, (float)g.dx, (float)g.origin[0], (float)g.origin[2], (float)g.n[0], (float)g.n[2], 0}; fwrite(head, 4, 7, sf); simd_float4* m = (simd_float4*)g.mb.contents; for (int z = 0; z < g.n[2]; z++) for (int x = 0; x < g.n[0]; x++) { size_t c = g.at(x, y, z); int t = g.type[c] & 7; double k = 1. / max(1L, gathered * (long)1); int per = 1 << (&g - &G[0]); float v[4] = {(float)(m[c].x * k / per / U), (float)(m[c].z * k / per / U), (float)(m[c].w * k / per / q), (float)t}; fwrite(v, 4, 4, sf); } }
  fclose(sf); return 0; } }
