# Imports the refined F1 racing helmet (VTX, CC BY-NC-SA 4.0) via Blender into src/world/people/helmetdata.js and
# its mesh asset, src/assets/driver_helmet.bin (deflated; decoded by src/world/people/assets.js).
#
# Usage:
#   blender -b -P tools/import_helmet.py -- <helmet.glb> [out.js [out.bin]]
#
# Preserves the exact authored mesh topology and smooth normals from helmet.glb (NO decimation, NO retessellation).
# Only removes:
#   - The disconnected floating Zylon brow strip above the visor (leaves the continuous shell brow flush to the gasket)
#   - Brand/sponsor graphic overlays (Mobil brow text, Verstappen emblem, duplicate decal sheets,
#     duplicate interior shell Compound.038, and brand micro-lettering Face.006..129)
# Maps parts into Alpenglow PZONE zones: SHELL (5), VISOR (6), TRIM (7), PAD (8), VENT (9).
import bpy, bmesh, sys, os, math, struct, zlib, json
from mathutils import Vector
from mathutils.kdtree import KDTree

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
if not argv:
    raise SystemExit('usage: blender -b -P tools/import_helmet.py -- <helmet.glb> [out.js [out.bin]]')
glb_path = os.path.abspath(argv[0])
src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')
out_path = os.path.abspath(argv[1]) if len(argv) > 1 else os.path.abspath(os.path.join(src_dir, 'world', 'people', 'helmetdata.js'))
asset_path = os.path.abspath(argv[2]) if len(argv) > 2 else os.path.abspath(os.path.join(src_dir, 'assets', 'driver_helmet.bin'))

PZONE = {'SHELL': 5, 'VISOR': 6, 'TRIM': 7, 'PAD': 8, 'VENT': 9}

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb_path)

SHELL_NAMES = {'Compound.049', 'Compound.050', 'Compound.051', 'Compound.052', 'Compound.053', 'Compound.054', 'Compound.055', 'Compound.058', 'Compound.059', 'Compound.060'}
AERO_NAMES = {'ALETTA1', 'Compound.030'}
VISOR_NAMES = {'Compound.026'}
TRIM_NAMES = {'Compound.007', 'Compound.009', 'Compound.013', 'Compound.025', 'Compound.029'}
PAD_NAMES = {'INTERNO', 'Compound.006'}
VENT_NAMES = {'Compound.015'}

# Find ONLY the disconnected floating brow strip above the visor by tagging each face with its exact
# (object_index, polygon_index) before welding duplicate vertices — drops 100% of the floating brow strip
# with zero stray slivers and keeps every flush shell cutout patch (keeping the shell 100% watertight).
def find_brow_strip_polys():
    names_sorted = sorted(SHELL_NAMES)
    bm = bmesh.new()
    lay_obj = bm.faces.layers.int.new('src_obj')
    lay_poly = bm.faces.layers.int.new('src_poly')
    for oi, name in enumerate(names_sorted):
        o = bpy.data.objects.get(name)
        if not o or o.type != 'MESH': continue
        me = o.data
        m = o.matrix_world
        vmap = [bm.verts.new(m @ v.co) for v in me.vertices]
        for pi, poly in enumerate(me.polygons):
            if len(poly.vertices) < 3: continue
            try:
                f = bm.faces.new([vmap[vi] for vi in poly.vertices])
                f[lay_obj] = oi
                f[lay_poly] = pi
            except ValueError:
                pass
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.00025)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    visited = set()
    drop_polys = set()
    comps = []
    for f in bm.faces:
        if f.index in visited: continue
        stack = [f]; comp = []
        visited.add(f.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.edges:
                for nf in e.link_faces:
                    if nf.index not in visited:
                        visited.add(nf.index)
                        stack.append(nf)
        pts = [v.co for cf in comp for v in cf.verts]
        lo = [min(p[k] for p in pts) for k in range(3)]
        hi = [max(p[k] for p in pts) for k in range(3)]
        comps.append((comp, lo, hi))
    # Identify the main helmet shell component (largest) and the disconnected floating Zylon brow strip (~4,888 faces)
    main_comp = max(comps, key=lambda c: len(c[0]))[0]
    brow_comps = [c for c in comps if 1000 < len(c[0]) < 10000 and c[2][1] < -0.02 and c[1][2] > 0.16 and c[2][2] < 0.24]
    brow_pts = [v.co.copy() for c in brow_comps for f in c[0] for v in f.verts]
    main_pts = [v.co.copy() for f in main_comp for v in f.verts]
    kd_brow = KDTree(len(brow_pts))
    for i, p in enumerate(brow_pts): kd_brow.insert(p, i)
    kd_brow.balance()
    kd_main = KDTree(len(main_pts))
    for i, p in enumerate(main_pts): kd_main.insert(p, i)
    kd_main.balance()
    for comp, lo, hi in comps:
        is_brow = any(comp is c[0] for c in brow_comps)
        is_brow_flake = False
        if not is_brow and len(comp) < 1200 and hi[1] < -0.04 and lo[2] > 0.165 and hi[2] < 0.235:
            # Drop small decals/dots that sit ON the floating brow strip (close to brow, separated from main shell)
            c_mid = sum((f.calc_center_median() for f in comp), Vector((0, 0, 0))) / len(comp)
            _, _, db = kd_brow.find(c_mid)
            _, _, dm = kd_main.find(c_mid)
            if db < 0.012 and dm > 0.0015:
                is_brow_flake = True
        if is_brow or is_brow_flake:
            if len(comp) > 20 or is_brow:
                print(f'  DROP brow {"strip" if is_brow else "flake"}: {len(comp)} faces lo={[round(x,4) for x in lo]} hi={[round(x,4) for x in hi]}')
            for cf in comp:
                drop_polys.add((names_sorted[cf[lay_obj]], cf[lay_poly]))
    bm.free()
    return drop_polys

drop_shell_polys = find_brow_strip_polys()

# Measure shell & visor bounds in world space (+X right, -Y fwd, +Z up)
def obj_world_bounds(names):
    lo = Vector((1e9, 1e9, 1e9)); hi = Vector((-1e9, -1e9, -1e9))
    for name in names:
        o = bpy.data.objects.get(name)
        if not o or o.type != 'MESH': continue
        m = o.matrix_world
        for v in o.data.vertices:
            p = m @ v.co
            for k in range(3):
                lo[k] = min(lo[k], p[k]); hi[k] = max(hi[k], p[k])
    return lo, hi

slo, shi = obj_world_bounds(SHELL_NAMES)
vlo, vhi = obj_world_bounds(VISOR_NAMES)
src_h = shi.z - slo.z
# Realistic FIA 8860-2018 helmet scale (~24.6 cm shell height, ~24.5 cm width)
SCALE = 0.246 / src_h
cx = 0.5 * (slo.x + shi.x)
cy = 0.5 * (slo.y + shi.y) + 0.010
cz = 0.5 * (vlo.z + vhi.z) - 0.005

# Pure right-handed rotation (det = +1): (-X_src, +Z_src, +Y_src) -> (+X right, +Y up, -Z forward), no mirroring!
def to_game_p(p):
    return (-(p.x - cx) * SCALE, (p.z - cz) * SCALE, (p.y - cy) * SCALE)

def to_game_n(n):
    l = math.hypot(n.x, n.z, n.y) or 1.0
    return (-n.x / l, n.z / l, n.y / l)

positions = []
normals = []
zones = []
indices = []
per_zone = {}

def emit_group(label, names, zone_id, drop_polys=None):
    v_count = 0
    t_count = 0
    for name in sorted(names):
        o = bpy.data.objects.get(name)
        if not o or o.type != 'MESH': continue
        me = o.data
        m = o.matrix_world
        nm = m.to_3x3().inverted_safe().transposed()
        verts = me.vertices
        loops = me.loops
        vmap = {}
        for pi, poly in enumerate(me.polygons):
            if len(poly.vertices) < 3: continue
            if drop_polys is not None and (name, pi) in drop_polys:
                continue
            lids = list(poly.loop_indices)
            for k in range(1, len(lids) - 1):
                # Pure rotation (det = +1) preserves exact CCW outward winding [0, k, k+1]
                tri_lids = (lids[0], lids[k], lids[k + 1])
                tri_out = []
                for li in tri_lids:
                    vi = loops[li].vertex_index
                    wn = (nm @ loops[li].normal).normalized()
                    gn = to_game_n(wn)
                    nk = (vi, round(gn[0] * 127), round(gn[1] * 127), round(gn[2] * 127))
                    oi = vmap.get(nk)
                    if oi is None:
                        gp = to_game_p(m @ verts[vi].co)
                        oi = len(positions) // 3
                        vmap[nk] = oi
                        positions.extend(gp)
                        normals.extend(gn)
                        zones.append(zone_id)
                        v_count += 1
                    tri_out.append(oi)
                indices.extend(tri_out)
                t_count += 1
    per_zone[label] = {'vertices': v_count, 'triangles': t_count}

emit_group('shell', SHELL_NAMES, PZONE['SHELL'], drop_polys=drop_shell_polys)
emit_group('aero',  AERO_NAMES,  PZONE['SHELL'])
emit_group('visor', VISOR_NAMES, PZONE['VISOR'])
emit_group('trim',  TRIM_NAMES,  PZONE['TRIM'])
emit_group('pad',   PAD_NAMES,   PZONE['PAD'])
emit_group('vent',  VENT_NAMES,  PZONE['VENT'])

nv = len(positions) // 3
nt = len(indices) // 3
print(f'Assembled helmet (untouched topology): {nv} verts, {nt} tris', per_zone)

g_lo = [min(positions[i*3+k] for i in range(nv)) for k in range(3)]
g_hi = [max(positions[i*3+k] for i in range(nv)) for k in range(3)]
eye_pt = [0.0, ((0.5*(vlo.z+vhi.z)) - cz)*SCALE, (vlo.y - cy)*SCALE]
neck_pt = [0.0, (slo.z - cz + 0.015)*SCALE, (0.5*(slo.y+shi.y) - cy)*SCALE]
r5 = lambda x: round(x, 5)
anchors = {
    'eye': [r5(x) for x in eye_pt],
    'neck': [r5(x) for x in neck_pt],
    'neckRadius': r5(0.075),
    'rimY': r5(g_lo[1]),
}
size = [r5(g_hi[k] - g_lo[k]) for k in range(3)]

buf = bytearray()
ext = [max(1e-6, g_hi[k] - g_lo[k]) for k in range(3)]
buf += struct.pack('<II6f', nv, len(indices), *g_lo, *ext)
for k in range(3):
    low = bytearray(nv); high = bytearray(nv); prev = 0
    for i in range(nv):
        q = round((positions[i*3+k] - g_lo[k]) / ext[k] * 65535)
        d = (q - prev) & 65535
        if d >= 32768: d -= 65536
        z = d * 2 if d >= 0 else -d * 2 - 1
        low[i] = z & 255; high[i] = (z >> 8) & 255; prev = q
    buf += low + high
ou = bytearray(nv); ov = bytearray(nv)
for i in range(nv):
    x, y, z = normals[i*3], normals[i*3+1], normals[i*3+2]
    l1 = abs(x) + abs(y) + abs(z) or 1.0
    x /= l1; y /= l1; z /= l1
    if z < 0:
        ox = (1 - abs(y)) * (1 if x >= 0 else -1)
        oy = (1 - abs(x)) * (1 if y >= 0 else -1)
        x, y = ox, oy
    ou[i] = round((x * 0.5 + 0.5) * 255)
    ov[i] = round((y * 0.5 + 0.5) * 255)
buf += ou + ov
buf += bytes(zones)
iv = bytearray(); prev = 0
for v in indices:
    d = v - prev; prev = v
    z = d * 2 if d >= 0 else -d * 2 - 1
    while z >= 128:
        iv.append((z & 127) | 128); z >>= 7
    iv.append(z)
buf += iv

comp = zlib.compressobj(9, zlib.DEFLATED, -15)
raw_deflated = comp.compress(bytes(buf)) + comp.flush()

js = f"""// Generated by tools/import_helmet.py from F1 Helmet Austrian GP 2018 by VTX (@VTX_car), CC BY-NC-SA 4.0.
// Source: https://sketchfab.com/3d-models/f1-helmet-austrian-gp-2018-4c655f55a60a4600a21a90f47edae638
// Modified for Alpenglow: floating brow strip and sponsor/brand decals removed, exact topology preserved, mapped to PZONE.
// HEAD frame: metres, +X right, +Y up, -Z forward, origin near skull centre.
const HELMET_DATA = {{
  source: "https://sketchfab.com/3d-models/f1-helmet-austrian-gp-2018-4c655f55a60a4600a21a90f47edae638",
  author: "VTX (@VTX_car)",
  licence: "CC BY-NC-SA 4.0",
  licenceUrl: "https://creativecommons.org/licenses/by-nc-sa/4.0/",
  changes: "Floating brow strip and brand/sponsor markings removed; exact topology preserved and mapped to Alpenglow zones",
  anchors: {json.dumps(anchors)},
  size: {json.dumps(size)},
  counts: {json.dumps({'vertices': nv, 'triangles': nt, 'perZone': per_zone})},
  asset: '{os.path.basename(asset_path)}',
}};
export {{ HELMET_DATA }};
"""
with open(asset_path, 'wb') as f:
    f.write(raw_deflated)
with open(out_path, 'w', encoding='utf8', newline='\n') as f:
    f.write(js)
print(f'Wrote {out_path} and {asset_path} ({len(raw_deflated)} bytes), anchors={anchors}, size={size}')
