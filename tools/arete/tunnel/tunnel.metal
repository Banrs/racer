// A lattice-Boltzmann wind tunnel (D3Q19). Each level holds the populations after collision, less their weights at rest.
// A step pulls them from the neighbours and collides: regularised, with a Smagorinsky eddy viscosity.
#include <metal_stdlib>
using namespace metal;
#ifdef FP16
typedef half store; constant float SCALE = 4096.0f;
#else
typedef float store; constant float SCALE = 1.0f;
#endif
constant int Q = 19;
constant int3 C[19] = { int3(0), int3(1,0,0), int3(-1,0,0), int3(0,1,0), int3(0,-1,0), int3(0,0,1), int3(0,0,-1), int3(1,1,0), int3(-1,-1,0), int3(1,-1,0), int3(-1,1,0),
  int3(1,0,1), int3(-1,0,-1), int3(1,0,-1), int3(-1,0,1), int3(0,1,1), int3(0,-1,-1), int3(0,1,-1), int3(0,-1,1) };
constant float W[19] = { 1.0f/3, 1.0f/18,1.0f/18,1.0f/18,1.0f/18,1.0f/18,1.0f/18, 1.0f/36,1.0f/36,1.0f/36,1.0f/36,1.0f/36,1.0f/36,1.0f/36,1.0f/36,1.0f/36,1.0f/36,1.0f/36,1.0f/36 };
constant int MIRROR_Y[19] = { 0,1,2,4,3,5,6, 9,10,7,8, 11,12,13,14, 18,17,16,15 };
constant int MIRROR_Z[19] = { 0,1,2,3,4,6,5, 7,8,9,10, 13,14,11,12, 17,18,15,16 };
inline int opp(int i) { return i == 0 ? 0 : ((i - 1) ^ 1) + 1; }
// Cells: 0 air, 1 solid, 2 ghost (streams only), 3 covered by a finer level, 4 porous. +8: beside a solid, +16: beside a covered cell.
struct Level { uint3 n; uint count; float nu; float u; float cs2; uint flags; uint3 childOrigin; uint childStride; uint3 childN; uint childCount; float porous; float wallModel; float2 pad; };
// The wall beside a cell: its normal, its area in cell faces, its own velocity, how far away it is, and where it cuts each of the 18 links (255 = a whole link, 0 = not).
struct Near { packed_float3 n; float area; packed_float3 v; float d; uchar q[20]; uint cell; };
struct Force { packed_float3 f; float p; };
inline uint at(uint3 p, constant Level& L) { return p.x + L.n.x * (p.y + L.n.y * p.z); }
inline float feq(int i, float r, float3 u) { float cu = 3.0f * dot(float3(C[i]), u), uu = 1.5f * dot(u, u); return W[i] * (r + (1.0f + r) * (cu + 0.5f * cu * cu - uu)); }   // less W[i]

kernel void start(device store* f [[buffer(0)]], constant Level& L [[buffer(1)]], device const uchar* type [[buffer(2)]], uint3 p [[thread_position_in_grid]]) {
  uint c = at(p, L); bool solid = (type[c] & 7) == 1;
  for (int i = 0; i < Q; i++) f[i * L.count + c] = store(SCALE * feq(i, 0.0f, solid ? float3(0) : float3(L.u, 0, 0)));
}

// Ghost cells of a fine level take the populations of the coarse cell they lie in.
kernel void explode(device store* fine [[buffer(0)]], constant Level& L [[buffer(1)]], device const uchar* type [[buffer(2)]], device const store* coarse [[buffer(3)]], constant Level& K [[buffer(4)]], uint3 p [[thread_position_in_grid]]) {
  uint c = at(p, L); if ((type[c] & 7) != 2) return;
  uint k = at(K.childOrigin + p / 2, K);
  for (int i = 0; i < Q; i++) fine[i * L.count + c] = coarse[i * K.count + k];
}

kernel void step(device const store* a [[buffer(0)]], constant Level& L [[buffer(1)]], device const uchar* type [[buffer(2)]], device store* b [[buffer(3)]], device const uint* nearIndex [[buffer(4)]],
    device const Near* near [[buffer(5)]], device Force* force [[buffer(6)]], device const store* child [[buffer(7)]], device float4* mean [[buffer(8)]], constant uint& gather [[buffer(9)]], uint3 p [[thread_position_in_grid]]) {
  uint c = at(p, L), N = L.count; uchar t = type[c]; uint kind = t & 7;
  if (kind == 1 || kind == 3) return;
  int3 q = int3(p), n = int3(L.n);
  float g[19]; bool beside = t & 8; Near w; float3 uw = 0; float r0 = 0; float3 u0 = 0;
  if (beside) {        // the wall slides with the air beside it; friction comes from the law of the wall below
    w = near[nearIndex[c]];
    for (int i = 0; i < Q; i++) { float x = float(a[i * N + c]) / SCALE; r0 += x; u0 += x * float3(C[i]); }
    u0 /= 1.0f + r0; float3 d = u0 - float3(w.v), nn = float3(w.n); uw = float3(w.v) + (w.q[18] ? 0.0f : L.wallModel) * (d - dot(d, nn) * nn);      // in a cramped corner the air sticks
  }
  float3 push = 0;
  const bool open = t == 0 && all(q > 0) && all(q < n - 1);      // most cells have only air about them
  if (open) for (int i = 0; i < Q; i++) g[i] = float(a[i * N + uint(int(c) - C[i].x - n.x * (C[i].y + n.y * C[i].z))]) / SCALE;
  else for (int i = 0; i < Q; i++) {
    int3 s = q - C[i]; int j = i;
    if (kind == 2) { if (s.x < 0 || s.x >= n.x || s.y >= n.y || s.z >= n.z || (s.y < 0 && !(L.flags & 2))) { g[i] = float(a[i * N + c]) / SCALE; continue; } }
    if (s.z < 0) { j = MIRROR_Z[j]; s.z = 0; }                                                                // the road: smooth to the air, with its friction added below
    if (s.y < 0) { j = MIRROR_Y[j]; s.y = 0; }                                                                // middle plane of the car, or side of the tunnel
    if (s.y >= n.y) { j = MIRROR_Y[j]; s.y = n.y - 1; }
    if (s.z >= n.z) { j = MIRROR_Z[j]; s.z = n.z - 1; }
    if (s.x < 0) { g[i] = feq(i, 0.0f, float3(L.u, 0, 0)); continue; }
    if (s.x >= n.x) { float r = 0; float3 u = 0; for (int k = 0; k < Q; k++) { float x = float(a[k * N + c]) / SCALE; r += x; u += x * float3(C[k]); } g[i] = feq(i, 0.0f, u / (1.0f + r)); continue; }
    uint k = at(uint3(s), L); uchar tk = type[k]; float cut = beside ? w.q[opp(i) - (i > 0)] / 255.0f : 0.0f; if (i == 0) cut = 0;
    if (cut > 0 || (tk & 7) == 1) {              // Bouzidi's rule: the wall is met where it is, not at a cell's face
      int o = opp(i); float out = float(a[o * N + c]) / SCALE, slide = 6.0f * W[i] * dot(float3(C[i]), uw); cut = cut > 0 ? max(cut, L.pad.y) : 0.5f;
      if (w.q[18]) cut = 0.5f;
      if (cut < 0.5f) { int3 e = q + C[i]; bool free = all(e >= 0) && all(e < n) && w.q[i - 1] == 0; uint ke = free ? at(uint3(e), L) : 0; free = free && ((type[ke] & 7) == 0 || (type[ke] & 7) == 4);
        g[i] = free ? 2.0f * cut * out + (1.0f - 2.0f * cut) * float(a[o * N + ke]) / SCALE + slide : out + slide; }
      else g[i] = (out + slide) / (2.0f * cut) + (1.0f - 0.5f / cut) * float(a[i * N + c]) / SCALE;
      push -= (float3(C[i]) - uw) * (g[i] + W[i]) + (float3(C[i]) + uw) * (out + W[i]) - 2.0f * W[i] * float3(C[i]);        // what the air gives to the solid
    } else if ((tk & 7) == 3) {
      // from the finer level: the mean of the eight ghost cells inside this cell
      uint3 o = 2 * (p - L.childOrigin); float x = 0;
      for (uint m = 0; m < 8; m++) { uint3 e = o + uint3(m & 1, (m >> 1) & 1, m >> 2); x += float(child[i * L.childCount + e.x + L.childN.x * (e.y + L.childN.y * e.z)]); }
      g[i] = x / (8.0f * SCALE);
    } else g[i] = float(a[j * N + k]) / SCALE;
  }
  if (kind == 2) { for (int i = 0; i < Q; i++) b[i * N + c] = store(SCALE * g[i]); return; }
  float r = 0; float3 u = 0; for (int i = 0; i < Q; i++) { r += g[i]; u += g[i] * float3(C[i]); }
  // Where a cramped cell runs wild (a pressure of ten times the wind's, three times its speed) it is brought back and calmed.
  if (!isfinite(r) || !all(isfinite(u))) { r = 0; u = 0; for (int i = 0; i < Q; i++) g[i] = 0; }
  float wild = smoothstep(0.05f, 0.10f, abs(r)); r = clamp(r, -0.10f, 0.10f);
  float rho = 1.0f + r; u /= rho;
  float3 F = 0;
  if (beside && L.wallModel > 0) {               // Werner and Wengle's power law
    float3 d = u - float3(w.v), nn = float3(w.n), tan = d - dot(d, nn) * nn; float speed = length(tan);
    if (speed > 1e-7f) { float ut = pow(speed / (8.3f * pow(w.d / L.nu, 1.0f / 7.0f)), 7.0f / 8.0f); float3 drag = -tan / speed * min(rho * ut * ut * w.area, 0.4f * rho * speed); F += drag; push -= drag; }
  }
  if (p.z == 0 && L.wallModel > 0) {             // the road moves with the air
    float3 d = u - float3(L.u, 0, 0), tan = float3(d.x, d.y, 0); float speed = length(tan);
    if (speed > 1e-7f) { float ut = pow(speed / (8.3f * pow(0.5f / L.nu, 1.0f / 7.0f)), 7.0f / 8.0f); F -= tan / speed * min(rho * ut * ut, 0.4f * rho * speed); }
  }
  if (kind == 4) F -= L.porous * rho * length(u) * u;
  float3 v = u + 0.5f * F / rho; float vv = length(v); if (vv > 0.28f) v *= 0.28f / vv; wild = max(wild, smoothstep(0.18f, 0.26f, vv));
  float xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
  for (int i = 1; i < Q; i++) { float e = g[i] - feq(i, r, v); float3 z = float3(C[i]); xx += e * z.x * z.x; yy += e * z.y * z.y; zz += e * z.z * z.z; xy += e * z.x * z.y; xz += e * z.x * z.z; yz += e * z.y * z.z; }
  float size = sqrt(xx * xx + yy * yy + zz * zz + 2 * (xy * xy + xz * xz + yz * yz)), t0 = 3.0f * L.nu + 0.5f;
  float tau = 0.5f * (t0 + sqrt(t0 * t0 + 18.0f * M_SQRT2_F * L.cs2 * size / rho)); if (beside) tau = max(tau, 0.5f + L.pad.x); tau = mix(tau, max(tau, 1.0f), wild);
  float keep = 1.0f - 1.0f / tau, tr = (xx + yy + zz) / 3.0f;
  for (int i = 0; i < Q; i++) {
    float3 z = float3(C[i]); float h = z.x * z.x * xx + z.y * z.y * yy + z.z * z.z * zz + 2 * (z.x * z.y * xy + z.x * z.z * xz + z.y * z.z * yz) - tr;
    float push3 = (1.0f - 0.5f / tau) * W[i] * (3.0f * dot(z - v, F) + 9.0f * dot(z, v) * dot(z, F));
    b[i * N + c] = store(SCALE * (feq(i, r, v) + keep * 4.5f * W[i] * h + push3));
  }
  if (L.flags & 4) {                             // the outer level swallows sound near the tunnel's ends, sides and roof; the wake may leave
    float edge = min(min(float(p.x), 2.0f * (L.n.y - 1 - p.y)), 2.0f * (L.n.z - 1 - p.z)), tail = float(L.n.x - 1 - p.x), depth = 0.16f * L.n.x;
    float a = saturate(1.0f - edge / depth), z = saturate(1.0f - tail / depth), k = 0.12f * max(a * a, z * z);
    if (k > 0) { float3 goal = a * a > z * z ? float3(L.u, 0, 0) : v; for (int i = 0; i < Q; i++) { float x = float(b[i * N + c]) / SCALE; b[i * N + c] = store(SCALE * (x + k * (feq(i, 0.0f, goal) - x))); } }
  }
  if (beside) { device Force& s = force[nearIndex[c]]; s.f = packed_float3(float3(s.f) + push); s.p += r / 3.0f; }
  if (gather) mean[c] += float4(v, r / 3.0f);
}
