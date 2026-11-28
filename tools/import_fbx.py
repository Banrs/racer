# Imports a car from an FBX into Alpenglow's embedded car format (decoded by src/world/carassets.js), with Blender.
#
#   blender -b --factory-startup --python tools/import_fbx.py -- <car.fbx> <existing car .js> <out .js> [NEW_CONST new_id]
#
# The existing car file gives the metadata (dims, anchors, articulations, credits) and the two textures: the FBX must be
# the same car, and is brought into the same frame by its wheels (origin mid-wheelbase on the ground, +X right, +Y up,
# -Z forward, scaled to the existing wheelbase). Written for the Ferrari 499P by MattDoesBlender (CC BY-SA 4.0), an
# Assetto Corsa style scene: WHEEL_LF/RF/LR/RR, COCKPIT_HR (with STEER_HR), materials named EXT_CARPAINT,
# CHASSIS_CARBON, EXT_RIMS, EXT_TYRES and so on.
#
# What it does: every mesh not under a WHEEL_* node becomes the body (low-detail COCKPIT_LR / STEER_LR copies are
# dropped), the right front and right rear wheels become the two wheel meshes, materials map to ZONEs by name
# (zone_of below), and the steering wheel is tagged as part 2 (the existing steer articulation turns it).
# What it does not do yet: UVs and the livery / detail textures (the paint is one colour; the old textures ride along
# unused), the suspension and rear-wing parts (11..28 and 1: those articulations find no vertices), lamps (dark glass).
import bpy, sys, re, zlib, base64, struct
import numpy as np

ZONE = {"PAINT": 0, "CARBON": 2, "GLASS": 3, "TYRE": 6, "METAL": 8, "DISC": 9, "ALLOY": 10, "TRIM": 12}
def zone_of(mat, obj, interior):
    m = mat.lower(); o = obj.lower()
    if "tyre" in m or "tire" in m: return ZONE["TYRE"]
    if "rim" in m: return ZONE["ALLOY"]
    if "disc" in m or "disk" in m: return ZONE["DISC"]
    if ("glass" in m and "display" not in m) or "ligth" in o or "light" in o or "light" in m: return ZONE["GLASS"]
    if "carbon" in m: return ZONE["CARBON"]
    if "paint" in m: return ZONE["PAINT"]
    return ZONE["TRIM"] if interior else ZONE["METAL"]

args = sys.argv[sys.argv.index("--") + 1:]
fbx, old_js, out_js = args[0], args[1], args[2]
new_const, new_id = (args[3], args[4]) if len(args) > 4 else (None, None)
bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    bpy.ops.wm.fbx_import(filepath=fbx)
except Exception:
    bpy.ops.import_scene.fbx(filepath=fbx)

def chain(o):
    names = []
    while o:
        names.append(o.name); o = o.parent
    return names

# One object's triangles in world space: corner positions and normals (3 per triangle) and a material name per triangle.
def arrays(o):
    me = o.data; me.calc_loop_triangles(); nt = len(me.loop_triangles)
    if not nt: return None
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", lv)
    ln = np.empty(len(me.loops) * 3, np.float32)
    try: me.corner_normals.foreach_get("vector", ln)
    except Exception: me.loops.foreach_get("normal", ln)
    ln = ln.reshape(-1, 3)
    tl = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get("loops", tl)
    tm = np.empty(nt, np.int32); me.loop_triangles.foreach_get("material_index", tm)
    M = np.array(o.matrix_world, np.float64); R = M[:3, :3]
    if np.linalg.det(R) < 0: tl = tl.reshape(-1, 3)[:, ::-1].reshape(-1)       # a mirrored object: keep the winding
    P = co[lv[tl]].astype(np.float64) @ R.T + M[:3, 3]
    N = ln[tl].astype(np.float64) @ np.linalg.inv(R)
    names = [m.name if m else "none" for m in me.materials] or ["none"]
    return P, N, [names[min(i, len(names) - 1)] for i in tm.tolist()]

wheels = {}; body = []; inventory = {}
for o in bpy.context.scene.objects:
    if o.type != "MESH": continue
    ch = chain(o); a = arrays(o)
    if a is None: continue
    w = next((n[:8] for n in ch if re.match(r"WHEEL_(LF|RF|LR|RR)", n)), None)
    if w: wheels.setdefault(w, []).append((o.name, ch, a)); continue
    if any(re.match(r"(COCKPIT|STEER)_LR", n) for n in ch): continue
    body.append((o.name, ch, a))
if len(wheels) != 4: raise SystemExit("expected four WHEEL_* nodes, found " + str(sorted(wheels)))

# the car frame, from the wheels
pts = {k: np.concatenate([a[0] for _, _, a in v]) for k, v in wheels.items()}
centre = {k: (p.min(0) + p.max(0)) / 2 for k, p in pts.items()}
ground = min(p[:, 2].min() for p in pts.values())
F = (centre["WHEEL_LF"] + centre["WHEEL_RF"]) / 2; B = (centre["WHEEL_LR"] + centre["WHEEL_RR"]) / 2
f = F - B; f[2] = 0; wb = np.linalg.norm(f); f /= wb
r = np.cross(f, [0.0, 0.0, 1.0]); O = (F + B) / 2
old = open(old_js, encoding="utf-8").read()
s = float(re.search(r"\"wheelbase\":([0-9.]+)", old).group(1)) / wb
def to_model(P):
    rel = P - O
    return np.stack([rel @ r, P[:, 2] - ground, -(rel @ f)], 1) * s
def to_model_n(N):
    n = np.stack([N @ r, N[:, 2], -(N @ f)], 1)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
mc = {k: to_model(c[None])[0] for k, c in centre.items()}
print("RES scale", round(s, 4), "wheel centres (model)", {k: [round(float(x), 3) for x in v] for k, v in mc.items()},
      "RF is right of LF by", round(float((centre["WHEEL_RF"] - centre["WHEEL_LF"]) @ r) * s, 3))

def gather(items, origin=None):
    P = []; N = []; Z = []; T = []
    for name, ch, (p, n, mats) in items:
        interior = "COCKPIT_HR" in ch; part = 2 if "STEER_HR" in ch else 0
        z = [zone_of(m, name, interior) for m in mats]
        for m, zz in zip(mats, z): inventory[(m, zz)] = inventory.get((m, zz), 0) + 1
        P.append(to_model(p)); N.append(to_model_n(n)); Z.append(np.repeat(np.array(z, np.int64), 3)); T.append(np.full(len(p), part, np.int64))
    P = np.concatenate(P); N = np.concatenate(N); Z = np.concatenate(Z); T = np.concatenate(T)
    if origin is not None: P = P - origin
    return P, N, Z, T

# One mesh in the layout decodeGeometry() reads: quantised positions and octahedral normals as zigzag deltas, zones,
# parts, then the index stream as zigzag-delta varints. Corners that quantise alike become one vertex.
def encode(P, N, Z, T, label):
    mn = P.min(0); scale = np.maximum((P.max(0) - mn) / 65535.0, 1e-9)
    q = np.clip(np.rint((P - mn) / scale), 0, 65535).astype(np.int64)
    n = N / np.maximum(np.abs(N).sum(1, keepdims=True), 1e-12)
    x = n[:, 0]; y = n[:, 1]; neg = n[:, 2] < 0
    ox = np.where(neg, (1 - np.abs(y)) * np.where(x >= 0, 1.0, -1.0), x); oy = np.where(neg, (1 - np.abs(x)) * np.where(y >= 0, 1.0, -1.0), y)
    o = np.clip(np.rint(np.stack([ox, oy], 1) * 127), -127, 127).astype(np.int64)
    uniq, inv = np.unique(np.concatenate([q, o, Z[:, None], T[:, None]], 1), axis=0, return_inverse=True)
    tri = inv.reshape(-1, 3); tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    idx = tri.reshape(-1).astype(np.int64)
    out = bytearray(struct.pack("<3f3f3I", *mn, *scale, len(uniq), len(idx), 1))
    for a in range(3):
        d = ((np.diff(uniq[:, a], prepend=0) + 32768) % 65536) - 32768; c = ((d << 1) ^ (d >> 15)) & 0xFFFF
        out += (c & 255).astype(np.uint8).tobytes() + (c >> 8).astype(np.uint8).tobytes()
    for a in (3, 4):
        d = ((np.diff(uniq[:, a], prepend=0) + 128) % 256) - 128
        out += (((d << 1) ^ (d >> 7)) & 0xFF).astype(np.uint8).tobytes()
    out += uniq[:, 5].astype(np.uint8).tobytes() + uniq[:, 6].astype(np.uint8).tobytes()
    d = np.diff(idx, prepend=0)
    for v in ((d << 1) ^ (d >> 63)).tolist():
        while v >= 128: out.append((v & 127) | 128); v >>= 7
        out.append(v)
    print("RES", label, "vertices", len(uniq), "triangles", len(tri), "size", [round(float(e), 3) for e in (P.max(0) - mn)])
    return bytes(out)

front = "WHEEL_RF" if mc["WHEEL_RF"][0] > 0 else "WHEEL_LF"; rear = "WHEEL_RR" if mc["WHEEL_RR"][0] > 0 else "WHEEL_LR"
geo = encode(*gather(body), "body") + encode(*gather(wheels[front], mc[front]), "wheel") + encode(*gather(wheels[rear], mc[rear]), "wheelRear")
print("RES materials (name, zone): triangles", sorted(inventory.items(), key=lambda kv: -kv[1])[:40])

# the output: the existing file with its geometry replaced (its two textures are kept as they are)
m = re.search(r"\n  data: ([\"'])", old); i = m.start(); j = old.index(m.group(1), m.end())
blob = base64.b64decode(old[m.end():j]); g, l = struct.unpack_from("<2I", blob, 0)
comp = zlib.compressobj(9, zlib.DEFLATED, -15); packed = comp.compress(geo) + comp.flush()
data = struct.pack("<2I", len(packed), l) + packed + blob[8 + g:]
head, tail = old[:i], old[j + 1:]
if new_const:
    cur = re.search(r"const (\w+) = \{", head).group(1); cid = re.search(r"id: \"([^\"]+)\"", head).group(1)
    head = head.replace(cur, new_const).replace("id: \"" + cid + "\"", "id: \"" + new_id + "\""); tail = tail.replace(cur, new_const)
open(out_js, "w", encoding="utf-8", newline="").write(head + "\n  data: \"" + base64.b64encode(data).decode() + "\"" + tail)
print("RES wrote", out_js, "geometry bytes", len(geo), "packed", len(packed))
