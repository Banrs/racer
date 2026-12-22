# Imports a full-detail car from an FBX into Alpenglow's embedded car format (src/world/cars/<id>.js and the asset it
# names, src/assets/<id>.bin, read by decodeCar() in src/world/carassets.js): three meshes (body, front wheel, rear
# wheel), a livery mask and a detail atlas.
#
#   python tools/import_car.py <car.fbx> <textures dir> <existing car .js> <out .js>
#          [--livery mask.png] [--blender blender.exe] [--work dir] [--wheelbase metres] [--preview sheet.png] [--list]
#          [--assets dir]   (where the asset goes: src/assets by default; its name is the existing car's)
#
# Needs Python 3 with numpy, scipy and Pillow, and Blender 4 or newer (it reads the FBX: tools/import_fbx.py).
# The existing car file gives the metadata (names, credits, cameras, the livery colours).
# The livery mask is NOT made here: --livery takes it as an image (RGBA: the weights of the four livery colours, see
# textures.livery in src/world/carslot.js) laid out on the paint's own texture coordinates, which are the FBX's (for
# the 499P: the layout of its ext_skin texture). Without it the paint is one plain colour, the second of the four.
#
# Written for the Ferrari 499P by MattDoesBlender (CC BY-SA 4.0), an Assetto Corsa style scene: WHEEL_LF/RF/LR/RR,
# DISC_*, SUSP_*, COCKPIT_HR (with STEER_HR), materials EXT_CARPAINT, CHASSIS_CARBON, EXT_RIMS, MAT1..16 and so on.
#  - Frame: from the wheels. Origin mid-wheelbase on the ground, +X right, +Y up, -Z forward, the four axles level,
#    scaled to --wheelbase (default: the existing car's).
#  - Body: every mesh not under a WHEEL_* / DISC_* node; the low-detail COCKPIT_LR / STEER_LR copies, the blurred rims,
#    the decal and number-plate quads and the lamp covers (glass is opaque here: they would hide the lamps) are dropped.
#    Wheels: the right front and right rear (tyre, rim, brake disc), centred on the axle.
#  - Materials -> ZONE and texture by name (MATS). Textured materials share one atlas (TILES), each tile a texture of
#    the car with its ambient occlusion map multiplied in.
#  - Parts (rig()): 1 the flap of the rear wing, 2 the steering wheel, 3 the left door (the smooth panel of the shell
#    around the left side window, with that window and what is fixed to it), 6 / 7 its gas strut (door_rig()),
#    11 / 15 / 19 / 24 the uprights with their brake calipers and ducts.
import sys, os, re, json, zlib, struct, io, subprocess, argparse
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ZONE = {"PAINT": 0, "ACCENT": 1, "CARBON": 2, "GLASS": 3, "HEADLIGHT": 4, "TAILLIGHT": 5, "TYRE": 6, "RIM": 7, "METAL": 8, "DISC": 9, "ALLOY": 10,
        "TRIM": 12, "DISPLAY": 13, "SHIFTLED": 14, "TEX": 15, "TEXMETAL": 16, "RAINLIGHT": 17, "STATUSLED": 18, "CHROME": 19}
# material -> (zone, texture): texture is None, "paint" (the livery mask) or a tile of the detail atlas
MATS = {
    "EXT_CARPAINT": ("PAINT", "paint"),
    "CHASSIS_PARTS": ("TEX", "chassis"), "CHASSIS_CARBON": ("CARBON", None), "MAT14": ("METAL", None), "MAT2": ("METAL", None), "MAT15": ("TRIM", None),
    "EXT_LIGHTS": ("TEX", "lights"), "LED_POSITION": ("STATUSLED", None), "LIGHT_RAIN": ("RAINLIGHT", None), "LIGHT_REAR": ("TAILLIGHT", None),
    "EXT_GLASS": ("GLASS", None), "INT_GLASS": ("GLASS", None), "GLASS_DISPLAYS": ("GLASS", None), "MIRROR": ("CHROME", None),
    "INT_CARBON": ("CARBON", None), "MAT7": ("TEX", "electronics"), "MAT8": ("TEX", "electronics"), "MAT11": ("TEX", "decals"),
    "MAT1": ("TEX", "interior"), "MAT3": ("TEX", "interior"), "MAT4": ("TEX", "interior"), "MAT5": ("TEX", "interior"), "MAT12": ("TEX", "interior"),
    "MAT10": ("TRIM", None), "MAT6": ("TEX", "belt"), "DISPLAY_INT": ("TRIM", None),
    "STEER_CARBON": ("CARBON", None), "MAT16": ("TEX", "steer"), "STEER_PLASTIC_BLACK": ("TEX", "steer"),
    "LEDGREN": ("SHIFTLED", None), "LEDRED": ("SHIFTLED", None), "LEDYELLOWN": ("SHIFTLED", None), "LEDPIT": ("TEX", "steer"), "MAT9": ("DISPLAY", None),
    "BRAKE_DISC": ("DISC", None), "EXT_CALIPER": ("METAL", None), "MAT13": ("METAL", None), "EXT_RIMS": ("ALLOY", None), "EXT_TYRES": ("TYRE", None),
}
DROP_MATS = {"EXT_BLUR", "EXT_DECALS", "NUMBERPLATE", "EXT_GLASS_BODY", "TRNSPARENT", "RPMBAR"}     # RPMBAR, TRNSPARENT: read-outs laid over the wheel screen
DROP_NODES = re.compile(r"(COCKPIT|STEER)_LR|RIM_BLUR_")
LAMPS = {"L0": "HEADLIGHT", "L1": "HEADLIGHT", "L3": "HEADLIGHT", "LDAY": "HEADLIGHT"}       # lit elements, by object name
# The detail atlas, row by row: (tile, albedo: a texture or an sRGB colour, ambient occlusion texture or None)
TILES = [("chassis", "chassis_difuse", "chassis_ao2"), ("lights", "lights_difuse", "lights_ao"), ("electronics", "int_eletronics", "int_eletronics_ao"),
         ("interior", (34, 34, 36), "int_ao2"), ("steer", "steer_difuse", "steer_ao"), ("decals", "int_decals1", None), ("belt", "belt_puxe", None)]
ATLAS = {"cols": 4, "tile": 1024, "gutter": 8, "ao_floor": 0.3}
# Other makers' marks on the textures: (texture, x0, y0, x1, y1) as fractions of the image, blurred beyond reading
BLANK = [("int_decals1", 0.0, 0.615, 0.53, 0.695), ("int_decals1", 0.0, 0.83, 0.53, 0.90), ("int_decals1", 0.0, 0.70, 0.20, 0.75), ("int_decals1", 0.205, 0.755, 0.36, 0.83),
         ("int_decals1", 0.80, 0.42, 0.95, 0.47), ("int_decals1", 0.80, 0.71, 0.99, 0.955), ("int_decals1", 0.665, 0.89, 0.795, 0.955), ("chassis_difuse", 0.45, 0.39, 0.54, 0.475)]
DOOR_OPEN = 1.3                               # radians, the door fully open
DOOR_HINGES = [(-0.13371, 0.21194, -0.18823), (-0.1029, 0.30452, -0.14339)]      # the two hinge blocks of the left door (lower, upper), as fractions of the wheelbase

def log(*a): print(*a, flush=True)

# ---------------------------------------------------------------------------------------------------------- the scene
def load_scene(fbx, work, blender):
    out = os.path.join(work, "scene.npz"); script = os.path.join(HERE, "import_fbx.py")
    if not (os.path.exists(out) and os.path.getmtime(out) > max(os.path.getmtime(fbx), os.path.getmtime(script))):
        log("reading the FBX with Blender ...")
        r = subprocess.run([blender, "-b", "--factory-startup", "--python", script, "--", fbx, out], capture_output=True, text=True)
        if r.returncode or not os.path.exists(out): raise SystemExit("Blender failed:\n" + r.stdout[-3000:] + r.stderr[-3000:])
    d = np.load(out); meta = json.loads(str(d["meta"]))
    return {"P": d["P"].astype(np.float64).reshape(-1, 3, 3), "N": d["N"].astype(np.float64).reshape(-1, 3, 3), "UV": d["UV"].astype(np.float64).reshape(-1, 3, 2),
            "obj": d["obj"], "mat": d["mat"], "objects": meta["objects"], "materials": meta["materials"], "nodes": meta["nodes"]}

def corner_of(chain, prefix):
    for n in chain:
        m = re.match(prefix + r"(LF|RF|LR|RR)", n)
        if m: return m.group(1)
    return None

# The car frame from the tyres: returns (to_model(points), to_model_n(normals), wheels { "LF"...: centre }, radius { })
# with the corners named by where they are in the car frame (the scene's own names are not trusted).
def car_frame(sc, wheelbase):
    tyre = {}
    for i, o in enumerate(sc["objects"]):
        w = corner_of(o["chain"], "WHEEL_")
        if w and re.search("TIRE|TYRE", o["name"], re.I): tyre[w] = sc["P"][sc["obj"] == i].reshape(-1, 3)
    if sorted(tyre) != ["LF", "LR", "RF", "RR"]: raise SystemExit("expected a tyre under each WHEEL_* node, found " + str(sorted(tyre)))
    c = {k: (p.min(0) + p.max(0)) / 2 for k, p in tyre.items()}; rad = {k: (p.max(0) - p.min(0)).max() / 2 for k, p in tyre.items()}
    F = (c["LF"] + c["RF"]) / 2; B = (c["LR"] + c["RR"]) / 2
    f = F - B; wb = np.linalg.norm(f); f /= wb
    r = np.cross(f, [0.0, 0.0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    O = (F + B) / 2; s = wheelbase / wb; R = np.stack([r, u, -f]); h = np.mean(list(rad.values()))
    to_model = lambda P: ((P - O) @ R.T + [0.0, h, 0.0]) * s
    to_model_n = lambda N: (lambda n: n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12))(N @ R.T)
    mc = {k: to_model(v[None])[0] for k, v in c.items()}
    name = {k: ("R" if v[0] > 0 else "L") + ("F" if v[2] < 0 else "R") for k, v in mc.items()}
    return to_model, to_model_n, {name[k]: mc[k] for k in mc}, {name[k]: rad[k] * s for k in rad}, {k: name[k] for k in name}, s

# ------------------------------------------------------------------------------------------------- the existing car
def read_base(path):
    text = open(path, encoding="utf-8").read()
    asset = re.search(r"\n  asset: [\"']([\w.-]+)[\"']", text).group(1)
    field = lambda key: json.loads(re.search(r"\n  " + key + r": (.*),\n", text).group(1))
    return {"text": text, "asset": asset, "dims": field("dims"), "anchors": field("anchors"), "articulations": field("articulations"), "colors": field("livery")["colors"]}

# ------------------------------------------------------------------------------------------------------------ helpers
def sample_points(P3, per_m2, rng):
    area = 0.5 * np.linalg.norm(np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]), axis=1)
    tri = np.repeat(np.arange(len(P3)), np.floor(area * per_m2 + rng.random(len(area))).astype(np.int64))
    r = rng.random((len(tri), 2)); over = r.sum(1) > 1; r[over] = 1 - r[over]
    return tri, np.stack([1 - r[:, 0] - r[:, 1], r[:, 0], r[:, 1]], 1)
def interp(A3, tri, w): return (A3[tri] * w[:, :, None]).sum(1)
def face_normals(P3):
    n = np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
def srgb_to_lin(c): c = np.asarray(c, np.float64) / 255; return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def lin_to_srgb(l): l = np.clip(l, 0, 1); return np.where(l <= 0.0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - 0.055) * 255
# Texture coordinates as the game samples them (v down), each triangle wrapped back into the unit square.
def unit_uv(UV3):
    uv = UV3 - np.floor(UV3.min(1, keepdims=True))
    return np.clip(np.stack([uv[..., 0], 1 - uv[..., 1]], -1), 0, 1)

# -------------------------------------------------------------------------------------------------------------- atlas
def build_atlas(texdir):
    cols, tile, g = ATLAS["cols"], ATLAS["tile"], ATLAS["gutter"]; rows = -(-len(TILES) // cols); inner = tile - 2 * g
    atlas = np.zeros((rows * tile, cols * tile, 3), np.uint8)
    def image(name):
        im = Image.open(os.path.join(texdir, name + ".dds"))
        for tex, x0, y0, x1, y1 in BLANK:
            if tex != name: continue
            box = (int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height))
            im = im.convert("RGBA"); im.paste(im.crop(box).filter(ImageFilter.GaussianBlur(max(im.width // 32, 4))).filter(ImageFilter.GaussianBlur(max(im.width // 64, 4))), box)
        return im
    for k, (name, albedo, ao) in enumerate(TILES):
        if isinstance(albedo, str):
            a = np.asarray(image(albedo).convert("RGBA").resize((inner, inner), Image.LANCZOS), np.float64)
            alpha = a[..., 3:] / 255; rgb = srgb_to_lin(a[..., :3]) * alpha + 0.004 * (1 - alpha)        # cut-out labels sit on black
        else: rgb = np.broadcast_to(srgb_to_lin(albedo), (inner, inner, 3)).copy()
        if ao:
            shade = np.asarray(image(ao).convert("L").resize((inner, inner), Image.LANCZOS), np.float64) / 255
            rgb = rgb * (ATLAS["ao_floor"] + (1 - ATLAS["ao_floor"]) * shade)[..., None]
        px = np.pad(lin_to_srgb(rgb), ((g, g), (g, g), (0, 0)), mode="edge")
        atlas[(k // cols) * tile:(k // cols + 1) * tile, (k % cols) * tile:(k % cols + 1) * tile] = np.clip(np.rint(px), 0, 255)
    return atlas
# The game's own logo (src/index.html), 65 wide and 34 high, its top at y = 2
LOGO = [[(0, 36), (28, 2), (41, 2), (13, 36)], [(20, 36), (44, 7), (65, 36), (50, 36), (43, 24), (34, 36)]]
LOGO_COLOUR = (255, 134, 85)
def draw_logo(im, x, y, width, colour):       # x, y: its centre
    k = 8; k1 = width / 65 * k; box = [int(x - width / 2) - 2, int(y - width / 3) - 2, int(x + width / 2) + 3, int(y + width / 3) + 3]
    mask = Image.new("L", ((box[2] - box[0]) * k, (box[3] - box[1]) * k)); d = ImageDraw.Draw(mask)
    for shape in LOGO: d.polygon([((x - box[0]) * k + (px - 32.5) * k1, (y - box[1]) * k + (py - 19) * k1) for px, py in shape], fill=255)
    im.paste(colour, box[:2], mask.resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS))
# The car maker's marks give way to the game's: the boss of the steering wheel, the chassis plate, the name on a label.
def own_marks(atlas):
    at = {t[0]: ((k % ATLAS["cols"]) * ATLAS["tile"], (k // ATLAS["cols"]) * ATLAS["tile"]) for k, t in enumerate(TILES)}
    out = atlas.copy(); x0, y0 = at["steer"]; part = out[y0:y0 + 300, x0:x0 + 256].astype(np.float64)
    yy, xx = np.mgrid[0:300, 0:256]; r = np.hypot(xx - 129, yy - 174)
    boss = (r < 108) | ((r < 140) & (part[..., 0] > 40) & (part[..., 2] < 0.65 * part[..., 0]) & (part[..., 1] > 0.88 * part[..., 0]))      # (its yellow, to the last blended pixel)
    shade = np.where(r < 108, 1.0, np.clip(part[..., 1] / 240, 0.5, 1.0))[..., None]
    out[y0:y0 + 300, x0:x0 + 256] = np.where(boss[..., None], np.rint(np.array([25, 28, 33]) * shade), part).astype(np.uint8)
    im = Image.fromarray(out); draw_logo(im, x0 + 128, y0 + 172, 150, LOGO_COLOUR)
    x0, y0 = at["decals"]; d = ImageDraw.Draw(im)
    d.rectangle((x0 + 476, y0 + 924, x0 + 620, y0 + 974), fill=(17, 17, 18))
    draw_logo(im, x0 + 509, y0 + 949, 52, (205, 205, 208))
    for k, w in enumerate((72, 60, 66, 48)): d.rectangle((x0 + 544, y0 + 932 + 10 * k, x0 + 544 + w, y0 + 935 + 10 * k), fill=(150, 150, 154))
    d.rectangle((x0 + 288, y0 + 745, x0 + 348, y0 + 763), fill=tuple(int(v) for v in np.median(atlas[y0 + 725:y0 + 740, x0 + 310:x0 + 345].reshape(-1, 3), axis=0)))
    return np.asarray(im)
def tile_uv(uv, name):                       # uv: unit square, v down -> the atlas
    cols, tile, g = ATLAS["cols"], ATLAS["tile"], ATLAS["gutter"]; rows = -(-len(TILES) // cols)
    k = [t[0] for t in TILES].index(name)
    return np.stack([((k % cols) * tile + g + uv[..., 0] * (tile - 2 * g)) / (cols * tile), ((k // cols) * tile + g + uv[..., 1] * (tile - 2 * g)) / (rows * tile)], -1)

# ------------------------------------------------------------------------------------------------------------- meshes
# One mesh in the layout decodeGeometry() reads: quantised positions and octahedral normals as zigzag deltas, UVs,
# zones, parts, then the index stream as recent references or zigzag-delta varints.
# Corners that quantise alike become one vertex.
def encode(P, N, U, Z, T, uvs):
    mn = P.min(0); scale = np.maximum((P.max(0) - mn) / 65535.0, 1e-9)
    q = np.clip(np.rint((P - mn) / scale), 0, 65535).astype(np.int64)
    n = N / np.maximum(np.abs(N).sum(1, keepdims=True), 1e-12)
    x = n[:, 0]; y = n[:, 1]; neg = n[:, 2] < 0
    ox = np.where(neg, (1 - np.abs(y)) * np.where(x >= 0, 1.0, -1.0), x); oy = np.where(neg, (1 - np.abs(x)) * np.where(y >= 0, 1.0, -1.0), y)
    o = np.clip(np.rint(np.stack([ox, oy], 1) * 127), -127, 127).astype(np.int64)
    qu = np.clip(np.rint(U * 65535), 0, 65535).astype(np.int64) if uvs else np.zeros((len(P), 2), np.int64)
    uniq, inv = np.unique(np.concatenate([q, o, qu, Z[:, None], T[:, None]], 1), axis=0, return_inverse=True)
    tri = inv.reshape(-1, 3); tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    return write_mesh(mn, scale, uniq, tri.reshape(-1).astype(np.int64), uvs), len(uniq), len(tri)
# uniq is in np.unique's row order, which numbers the vertices. They are written in first-use order (unused ones last),
# so neighbours in the index stream are near in every stream; flag 8 tells the decoder to sort them back.
def write_mesh(mn, scale, uniq, idx, uvs):
    first = np.full(len(uniq), len(idx)); np.minimum.at(first, idx, np.arange(len(idx)))
    order = np.argsort(first, kind="stable"); uniq = uniq[order]; idx = np.argsort(order)[idx]
    flags = 1 | 4 | 8 | (2 if uvs else 0)
    out = bytearray(struct.pack("<3f3f3I", *mn, *scale, len(uniq), len(idx), flags))
    def stream16(col):
        d = ((np.diff(uniq[:, col], prepend=0) + 32768) % 65536) - 32768; c = ((d << 1) ^ (d >> 15)) & 0xFFFF
        return (c & 255).astype(np.uint8).tobytes() + (c >> 8).astype(np.uint8).tobytes()
    for a in range(3): out += stream16(a)
    for a in (3, 4):
        d = ((np.diff(uniq[:, a], prepend=0) + 128) % 256) - 128
        out += (((d << 1) ^ (d >> 7)) & 0xFF).astype(np.uint8).tobytes()
    if uvs:
        for a in (5, 6): out += stream16(a)
    out += uniq[:, 7].astype(np.uint8).tobytes() + uniq[:, 8].astype(np.uint8).tobytes()
    d = np.diff(idx, prepend=0); v = ((d << 1) ^ (d >> 63)) + 5
    # Adjacent triangles often reuse an edge. Prefer the nearest matching reference.
    for lag in range(6, 1, -1):
        np.copyto(v[lag:], lag - 2, where=idx[lag:] == idx[:-lag])
    count = np.ones(len(v), np.int64); rest = v >> 7
    while rest.any(): count += rest > 0; rest = rest >> 7
    cols = np.stack([((v >> (7 * c)) & 127) | np.where(c < count - 1, 128, 0) for c in range(int(count.max()))], 1)
    out += cols[np.arange(cols.shape[1])[None, :] < count[:, None]].astype(np.uint8).tobytes()
    return bytes(out)

# --------------------------------------------------------------------------------------------------------------- rig
# Connected pieces of a triangle soup (corners welded by position); with `angle` (degrees) pieces also end at edges
# sharper than that. Returns a label per triangle and the welded vertex ids of its corners.
def pieces(T, angle=None):
    _, inv = np.unique(np.rint(T.reshape(-1, 3) / 0.0002).astype(np.int64), axis=0, return_inverse=True); inv = inv.reshape(-1, 3); n = len(inv)
    if angle is None:
        v = inv.max() + 1; g = coo_matrix((np.ones(2 * n), (np.concatenate([inv[:, 0], inv[:, 1]]), np.concatenate([inv[:, 1], inv[:, 2]]))), shape=(v, v))
        return connected_components(g, directed=False)[1][inv[:, 0]], inv
    fn = face_normals(T); e = np.concatenate([inv[:, [0, 1]], inv[:, [1, 2]], inv[:, [2, 0]]]); tri = np.tile(np.arange(n), 3)
    key = np.minimum(e[:, 0], e[:, 1]) * (inv.max() + 1) + np.maximum(e[:, 0], e[:, 1]); order = np.argsort(key, kind="stable"); key = key[order]; tri = tri[order]
    same = key[1:] == key[:-1]; a = tri[:-1][same]; b = tri[1:][same]; ok = (fn[a] * fn[b]).sum(1) > np.cos(np.radians(angle))
    return connected_components(coo_matrix((np.ones(int(ok.sum())), (a[ok], b[ok])), shape=(n, n)), directed=False)[1], inv
def box(T): p = T.reshape(-1, 3); return p.min(0), p.max(0)
def inside(T, lo, hi, pad): a, b = box(T); return bool((a >= lo - pad).all() and (b <= hi + pad).all())
def rotate(P, pivot, axis, angle):
    k = np.asarray(axis, float); k = k / np.linalg.norm(k); v = P - pivot; c, s_ = np.cos(angle), np.sin(angle)
    return pivot + v * c + np.cross(k, v) * s_ + np.outer(v @ k, k) * (1 - c)

# The door swings on the hinges the model has: two blocks on the A-pillar edge of the door (DOOR_HINGES, snapped to the
# parts found there) give the hinge line. What rides on the door goes with it (its inner panel, the pull strap: every
# piece lying against the door shell rather than against the rest of the shell). The gas strut between the roof rail and
# the door is two more parts, so it stays whole through the swing: both turn about the mount on the body, following
# the mount on the door; the cylinder (6) slides out along that line and the rod (7) is drawn out with it.
def door_rig(P3, body, names, part, dshell, shell, wheelbase):
    r5 = lambda v: [round(float(x), 5) for x in v]; rng = np.random.default_rng(4)
    rest = np.nonzero(body & (names != "GEO_MAIN_BODY") & (part == 0))[0]
    lo, hi = box(P3[dshell]); c = P3[rest].mean(1); rest = rest[((c > lo - 0.15) & (c < hi + 0.15)).all(1)]
    lab, _ = pieces(P3[rest]); ids = np.unique(lab); pts = {i: P3[rest[lab == i]].reshape(-1, 3) for i in ids}; cen = {i: (pts[i].min(0) + pts[i].max(0)) / 2 for i in ids}
    hinge = []
    for seed in DOOR_HINGES:
        seed = np.array(seed) * wheelbase; i = min(ids, key=lambda i: np.linalg.norm(cen[i] - seed))
        hinge.append(cen[i] if np.linalg.norm(cen[i] - seed) < 0.025 else seed)
    L, U = hinge; axis = (U - L) / np.linalg.norm(U - L)
    off_line = lambda q: np.linalg.norm((q - U) - np.outer((q - U) @ axis, axis), axis=1)
    dc = P3[dshell].reshape(-1, 3).mean(0); sign = 1 if rotate(dc[None], U, axis, 0.3)[0, 0] < dc[0] else -1; A = sign * DOOR_OPEN     # opening swings it outward
    arts = [{"part": 3, "channel": "door", "pivot": r5(U), "axis": r5(axis), "angle": [0, round(A, 4)]}]
    # the gas strut: a slim round cylinder with one end by the hinge line; its rod and the eyes at both ends lie on its line
    strut = None
    for i in ids:
        q = pts[i] - pts[i].mean(0); w, v = np.linalg.eigh(np.cov(q.T)); ext = [float(np.ptp(q @ v[:, k])) for k in (2, 1, 0)]
        if not (0.08 < ext[0] < 0.35 and 0.008 < ext[1] < 0.03 and abs(ext[1] - ext[2]) < 0.12 * ext[1] and ext[0] > 5 * ext[1]): continue
        mid = (q @ v[:, 2]).min() + ext[0] / 2; c0 = pts[i].mean(0) + v[:, 2] * mid; ends = np.stack([c0 - v[:, 2] * ext[0] / 2, c0 + v[:, 2] * ext[0] / 2]); d = off_line(ends)
        if d.min() < 0.07 and (strut is None or ext[0] > strut[3]): strut = (i, c0, v[:, 2] * (1 if d[0] < d[1] else -1), ext[0])
    owned = set(); F = None
    if strut:
        cyl, c0, a, length = strut; rod = []; eye = []
        for i in ids:
            if i == cyl or np.ptp(pts[i], axis=0).max() > 0.06: continue
            t = (cen[i] - c0) @ a
            if np.linalg.norm(cen[i] - c0 - t * a) > 0.013: continue
            if -length / 2 - 0.09 < t < -length / 2 + 0.01: rod.append((t, i))
            elif length / 2 - 0.01 < t < length / 2 + 0.05: eye.append(i)
        if rod and eye:
            F = np.mean([cen[i] for t, i in rod if t < min(rod)[0] + 0.02], axis=0); R = np.mean([cen[i] for i in eye], axis=0); mouth = c0 - a * length / 2
            for i in [cyl] + eye: part[rest[lab == i]] = 6
            for t, i in rod: part[rest[lab == i]] = 7
            owned = {cyl, *eye, *[i for t, i in rod]}
            # The strut turns about its mount on the body (F) so its other eye follows the mount on the door (R), which
            # goes round the hinge line. The rig turns parts at a steady rate only, so two turns in a row are fitted to
            # that path; cylinder and rod take the same turns (they stay in line) and the cylinder slides out along them.
            unit = lambda q: q / np.linalg.norm(q); Rt = lambda t: rotate(R[None], U, axis, A * t)[0]; u = unit(R - F); ts = np.linspace(0, 1, 21)
            want = np.array([unit(Rt(t) - F) for t in ts])
            def turned(x, t):
                q = u
                for r in (x[:3], x[3:]):
                    a = np.linalg.norm(r) * t
                    if a > 1e-9: q = rotate(q[None], np.zeros(3), r, a)[0]
                return q
            miss = lambda x: np.concatenate([(turned(x, t) - w) * (4 if t == 1 else 1) for t, w in zip(ts, want)])
            one = np.cross(u, want[-1]); one = one / np.linalg.norm(one) * np.arccos(np.clip(u @ want[-1], -1, 1))
            x = least_squares(miss, np.concatenate([one * 0.5, one * 0.5]) + 1e-3).x
            worst = max(np.degrees(np.arccos(np.clip(turned(x, t) @ w, -1, 1))) for t, w in zip(ts, want))
            e1 = np.linalg.norm(Rt(1) - F) - np.linalg.norm(R - F); eh = np.linalg.norm(Rt(0.5) - F) - np.linalg.norm(R - F); q2 = 2 * e1 - 4 * eh; q1 = e1 - q2      # the travel, as a line and a square of the swing
            turns = [{"channel": "door", "pivot": r5(F), "axis": r5(unit(r)), "angle": [0, round(float(np.linalg.norm(r)), 4)]} for r in (x[:3], x[3:]) if np.linalg.norm(r) > 1e-6]
            arts += [{"part": 7, "channel": "door", "offset": r5(u * q1), "from": r5(F), "to": r5(mouth)}, {"part": 7, "channel": "door", "power": 2, "offset": r5(u * q2), "from": r5(F), "to": r5(mouth)}]
            arts += [{"part": 6, "channel": "door", "offset": r5(u * q1)}, {"part": 6, "channel": "door", "power": 2, "offset": r5(u * q2)}]
            arts += [{"part": pid, **turn} for pid in (6, 7) for turn in turns]
            log(f"  door: hinge line through {r5(L)} and {r5(U)}, opens {abs(np.degrees(A)):.0f} deg; gas strut {np.linalg.norm(R - F) * 1000:.0f} -> {np.linalg.norm(Rt(1) - F) * 1000:.0f} mm, off its door mount by at most {np.radians(worst) * np.linalg.norm(Rt(0.5) - F) * 1000:.1f} mm on the way")
    # what rides on the door: its inner panel (the piece filling the same box as the door), and the small pieces lying
    # against the door or that panel rather than against the rest of the shell (not the hinges, not the strut mount)
    fits = [i for i in ids if i not in owned and inside(pts[i], lo, hi, 0.02)]
    span = lambda q: np.linalg.norm(np.ptp(q, axis=0)); panel = [i for i in fits if span(pts[i]) > 0.7 * span(P3[dshell].reshape(-1, 3))]
    surf = [interp(P3[dshell], *sample_points(P3[dshell], 1 / 0.01 ** 2, rng))]
    panel = max(panel, key=lambda i: len(pts[i])) if panel else None
    if panel is not None: t = rest[lab == panel]; part[t] = 3; surf.append(interp(P3[t], *sample_points(P3[t], 1 / 0.01 ** 2, rng)))
    from_door = cKDTree(np.concatenate(surf)); others = shell[part[shell] == 0]; others = others[((P3[others].mean(1) > lo - 0.3) & (P3[others].mean(1) < hi + 0.3)).all(1)]
    from_rest = cKDTree(interp(P3[others], *sample_points(P3[others], 1 / 0.01 ** 2, rng))); n = 0
    for i in fits:
        if i == panel or off_line(cen[i][None])[0] < 0.045 or (F is not None and np.linalg.norm(cen[i] - F) < 0.035): continue
        d1 = from_door.query(pts[i])[0]; d2 = from_rest.query(pts[i])[0]
        if ((d1 < 0.05) & (d1 <= d2 + 0.03)).mean() > 0.9: part[rest[lab == i]] = 3; n += 1
    log(f"  door: carries {'its inner panel and ' if panel is not None else ''}{n} small pieces")
    return arts

# Tags the moving parts (per triangle) and returns their articulations (see RIGGED PARTS in src/world/carslot.js).
def rig(sc, P3, body, zone, part, wheels, corner, base, wheelbase):
    names = np.array([o["name"] for o in sc["objects"]])[sc["obj"]]; r5 = lambda v: [round(float(x), 5) for x in v]
    old = {a["part"]: a for a in base["articulations"] if "angle" in a}; arts = []
    shell = np.nonzero(body & (names == "GEO_MAIN_BODY"))[0]; lab, _ = pieces(P3[shell])
    # 1: the flap of the rear wing (and its gurney): the narrow pieces of the shell that span the wing at the very back
    lo, hi = box(P3[shell]); flap = []
    for i in np.unique(lab):
        a, b = box(P3[shell[lab == i]])
        if b[0] - a[0] > 0.5 * (hi[0] - lo[0]) and a[2] > hi[2] - 0.13 and a[1] > 0.7 * hi[1] and b[2] - a[2] < 0.15: flap.append(i)
    if flap:
        t = shell[np.isin(lab, flap)]; part[t] = 1; pts = P3[t].reshape(-1, 3); front = pts[pts[:, 2] < pts[:, 2].min() + 0.01]
        pivot = [0.0, float(front[:, 1].mean()), float(pts[:, 2].min())]
        for a in base["articulations"]:
            if a["part"] == 1: arts.append({**a, "pivot": r5(pivot)})
    # 2: the steering wheel, turning about its column: the wheel is flat, so the column is its thinnest direction
    t = np.nonzero(body & (part == 2))[0]
    if len(t) and 2 in old:
        pts = P3[t].reshape(-1, 3); c = (pts.min(0) + pts.max(0)) / 2; w, v = np.linalg.eigh(np.cov((pts - pts.mean(0)).T)); axis = v[:, 0] * (1 if v[2, 0] < 0 else -1)
        arts.append({**old[2], "pivot": r5(c), "axis": r5(axis)})
    # 3: the left door: the smooth panel of the shell around the left side window, the faces of its edge, the window
    glass = np.nonzero(body & (names == "EXT_GLASS"))[0]; door = None
    if len(glass):
        gl, _ = pieces(P3[glass]); side = [i for i in np.unique(gl) if box(P3[glass[gl == i]])[1][0] < -0.1]
        if side:
            win = glass[gl == max(side, key=lambda i: int((gl == i).sum()))]; wc = sum(box(P3[win])) / 2
            pl, inv = pieces(P3[shell], 40); area = 0.5 * np.linalg.norm(np.cross(P3[shell][:, 1] - P3[shell][:, 0], P3[shell][:, 2] - P3[shell][:, 0]), axis=1)
            pa = np.bincount(pl, area); cand = [i for i in np.unique(pl) if (lambda a, b: b[0] < 0 and (a <= wc + 0.02).all() and (b >= wc - 0.02).all())(*box(P3[shell[pl == i]]))]
            if cand:
                cand = [i for i in cand if pa[i] > 0.1] or cand                 # a real panel, not the faces of an edge: the tightest one
                main = min(cand, key=lambda i: np.prod(np.subtract(*box(P3[shell[pl == i]])[::-1]))); lo, hi = box(P3[shell[pl == main]]); take = {main}; verts = set(inv[pl == main].reshape(-1).tolist())
                grown = True
                while grown:
                    grown = False
                    for i in np.unique(pl):
                        if i in take or pa[i] > 0.25 * pa[main] or not inside(P3[shell[pl == i]], lo, hi, 0.008): continue
                        mine = set(inv[pl == i].reshape(-1).tolist())
                        if mine & verts: take.add(i); verts |= mine; grown = True
                dshell = shell[np.isin(pl, list(take))]; part[dshell] = 3; part[win] = 3
                arts += door_rig(P3, body, names, part, dshell, shell, wheelbase)
                door = np.nonzero(body & (part == 3))[0]
    # 11, 15, 19, 24: the uprights (brake calipers, ducts), turning and rising with their wheels
    o_susp = np.array([corner.get(corner_of(o["chain"], "SUSP_"), "") for o in sc["objects"]])[sc["obj"]]
    for c, pid in (("LF", 11), ("RF", 15), ("LR", 19), ("RR", 24)):
        part[body & (o_susp == c)] = pid; ch = "comp" + ("F" if c[1] == "F" else "R") + c[0]
        if c[1] == "F": arts.append({"part": pid, "channel": "steer", "pivot": r5(wheels[c]), "axis": [0.0, 1.0, 0.0], "angle": [0, -1]})
        arts.append({"part": pid, "channel": ch, "offset": [0.0, 1.0, 0.0]})
    return arts, door

# ------------------------------------------------------------------------------------------------------------ preview
ZONE_RGB = {0: (0.5, 0.5, 0.5), 1: (0.8, 0.05, 0.05), 2: (0.035, 0.035, 0.04), 3: (0.02, 0.03, 0.04), 4: (1.0, 1.0, 0.85), 5: (0.9, 0.03, 0.02), 6: (0.03, 0.03, 0.03),
            8: (0.35, 0.36, 0.38), 9: (0.25, 0.24, 0.23), 10: (0.5, 0.5, 0.52), 12: (0.03, 0.03, 0.03), 13: (0.1, 0.3, 0.6), 14: (0.1, 0.9, 0.3), 17: (1.0, 0.1, 0.1), 18: (0.1, 1.0, 0.3), 19: (0.8, 0.8, 0.8)}
# Views of the finished car, coloured as the game will colour it: point samples of the surface through a depth buffer.
def preview(path, P3, N3, U3, Z, mask, atlas, colors, extra=None, views=None):
    rng = np.random.default_rng(2); W, H = 900, 520
    views = views or [((-0.75, -0.45, -0.5), (0, 0.5, 0), 2.0, None), ((0.75, -0.4, 0.55), (0, 0.5, 0), 2.0, None), ((0, -1, 0.001), (0, 0, 0), 2.7, None), ((0, 1, 0.001), (0, 0, 0), 2.7, None),
                      ((1, 0, 0), (0, 0.6, 0), 1.55, None), ((0, -0.05, 1), (0, 0.6, 0), 1.1, None),
                      ((-1, -0.12, 0), (0, 0.7, -0.35), 0.62, lambda p: p[:, 0] < 0.2), ((0.0, -0.25, -1), (-0.15, 0.72, -0.6), 0.36, lambda p: (p[:, 2] < -0.2) & (p[:, 2] > -1.3))]
    lin_colors = np.array(colors); amask = mask.astype(np.float64) / 255; aatlas = srgb_to_lin(atlas)
    zone_rgb = np.zeros((256, 3)) + 0.3
    for z, c in ZONE_RGB.items(): zone_rgb[z] = c
    sheet = np.zeros((H * ((len(views) + 1) // 2), W * 2, 3), np.uint8)
    for vi, (d, c, half, clip) in enumerate(views):
        d = np.array(d, float); d /= np.linalg.norm(d); r = np.cross(d, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, d)
        cen = P3.mean(1); ok = np.ones(len(P3), bool) if clip is None else clip(cen)
        sx = (cen - c) @ r; sy = (cen - c) @ u; ok &= (np.abs(sx) < half * W / H + 0.3) & (np.abs(sy) < half + 0.3)
        sel = np.nonzero(ok)[0]; px = 2 * half / H
        tri, w = sample_points(P3[sel], 5 / px ** 2, rng); tri = sel[tri]
        p = interp(P3, tri, w); n = interp(N3, tri, w); uv = interp(U3, tri, w); z = Z[tri]
        if clip is not None: keep = clip(p); p = p[keep]; n = n[keep]; uv = uv[keep]; z = z[keep]; tri = tri[keep]
        col = zone_rgb[z].copy()
        m = z == ZONE["PAINT"]
        if m.any():
            wts = amask[np.clip((uv[m, 1] * amask.shape[0]).astype(int), 0, amask.shape[0] - 1), np.clip((uv[m, 0] * amask.shape[1]).astype(int), 0, amask.shape[1] - 1)]
            col[m] = (wts @ lin_colors) / np.maximum(wts.sum(1, keepdims=True), 1e-5)
        m = (z == ZONE["TEX"]) | (z == ZONE["TEXMETAL"])
        if m.any(): col[m] = aatlas[np.clip((uv[m, 1] * atlas.shape[0]).astype(int), 0, atlas.shape[0] - 1), np.clip((uv[m, 0] * atlas.shape[1]).astype(int), 0, atlas.shape[1] - 1)]
        if extra is not None: col = extra(col, tri, p)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        light = -d + 0.6 * u - 0.5 * r; light /= np.linalg.norm(light)
        col = col * (0.3 + 0.7 * np.abs(n @ light))[:, None] + 0.25 * np.maximum(n @ light, 0)[:, None] ** 24
        x = ((p - c) @ r / px + W / 2).astype(np.int64); y = (H / 2 - (p - c) @ u / px).astype(np.int64); depth = (p - c) @ d
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H); x = x[ok]; y = y[ok]; depth = depth[ok]; col = col[ok]
        order = np.argsort(depth, kind="stable"); pix = (y * W + x)[order]; pix, first = np.unique(pix, return_index=True)
        img = np.zeros((H * W, 3)) + srgb_to_lin([70, 74, 82]); img[pix] = col[order[first]]
        sheet[(vi // 2) * H:(vi // 2 + 1) * H, (vi % 2) * W:(vi % 2 + 1) * W] = np.clip(lin_to_srgb(img * 1.6), 0, 255).reshape(H, W, 3)
    Image.fromarray(sheet).save(path)

# --------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("fbx"); ap.add_argument("textures"); ap.add_argument("base"); ap.add_argument("out")
    ap.add_argument("--blender", default=os.environ.get("BLENDER", "blender")); ap.add_argument("--work"); ap.add_argument("--wheelbase", type=float); ap.add_argument("--livery")
    ap.add_argument("--preview"); ap.add_argument("--list", action="store_true"); ap.add_argument("--open", type=float, default=0, help="preview with the door this far open (0..1)")
    ap.add_argument("--assets", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "assets"))
    args = ap.parse_args()
    work = args.work or os.path.dirname(os.path.abspath(args.out)); os.makedirs(work, exist_ok=True)
    base = read_base(args.base); sc = load_scene(args.fbx, work, args.blender)
    wheelbase = args.wheelbase or base["dims"]["wheelbase"]; k = wheelbase / base["dims"]["wheelbase"]
    to_model, to_model_n, wheels, radius, corner, s = car_frame(sc, wheelbase)
    objs = sc["objects"]; nobj = len(objs)
    P3 = to_model(sc["P"].reshape(-1, 3)).reshape(-1, 3, 3); N3 = to_model_n(sc["N"].reshape(-1, 3)).reshape(-1, 3, 3)
    log(f"scene: {len(P3)} triangles, {nobj} meshes, scale {s:.4f}; wheels " + ", ".join(f"{c} [{v[0]:.3f} {v[1]:.3f} {v[2]:.3f}] r {radius[c]:.4f}" for c, v in sorted(wheels.items())))

    if args.list:
        for i, o in enumerate(objs):
            t = sc["obj"] == i; p = P3[t].reshape(-1, 3); mats = sorted({sc["materials"][m] for m in np.unique(sc["mat"][t])})
            log(f"{o['name']:28s} < {'/'.join(o['chain'][1:3]):32s} {int(t.sum()):6d} tris  centre [{' '.join(f'{v:6.3f}' for v in (p.min(0) + p.max(0)) / 2)}] size [{' '.join(f'{v:5.3f}' for v in p.max(0) - p.min(0))}]  {','.join(mats)}")
        return

    # ---- every triangle: where it goes (body, a wheel, nowhere), its zone, its texture, its part
    o_drop = np.array([any(DROP_NODES.match(n) for n in o["chain"]) for o in objs])
    o_wheel = np.array([corner.get(corner_of(o["chain"], "WHEEL_") or corner_of(o["chain"], "DISC_"), "") for o in objs])
    o_steer = np.array(["STEER_HR" in o["chain"] for o in objs]); o_lamp = np.array([ZONE[LAMPS[o["name"]]] if o["name"] in LAMPS else -1 for o in objs])
    unknown = sorted(set(sc["materials"]) - set(MATS) - DROP_MATS)
    if unknown: log("  materials without a rule (drawn as trim):", ", ".join(unknown))
    kinds = [None, "paint"] + [t[0] for t in TILES]
    m_zone = np.array([ZONE[MATS.get(m, ("TRIM", None))[0]] for m in sc["materials"]]); m_tex = np.array([kinds.index(MATS.get(m, ("TRIM", None))[1]) for m in sc["materials"]])
    keep = ~o_drop[sc["obj"]] & ~np.array([m in DROP_MATS for m in sc["materials"]])[sc["mat"]]
    zone = np.where(o_lamp[sc["obj"]] >= 0, o_lamp[sc["obj"]], m_zone[sc["mat"]]); tex = np.where(o_lamp[sc["obj"]] >= 0, 0, m_tex[sc["mat"]])
    where = o_wheel[sc["obj"]]; body = keep & (where == "")
    part = np.where(o_steer[sc["obj"]], 2, 0)
    uv = unit_uv(sc["UV"]); U3 = np.zeros_like(uv)
    for ki in range(2, len(kinds)):
        t = tex == ki; U3[t] = tile_uv(uv[t], kinds[ki])
    paint = body & (tex == 1); U3[paint] = uv[paint]

    log("building the textures ...")
    mask = np.asarray(Image.open(args.livery).convert("RGBA")) if args.livery else np.array([[[0, 255, 0, 0]]], np.uint8)
    atlas = own_marks(build_atlas(args.textures))

    # ---- measured anchors and dimensions
    A = json.loads(json.dumps(base["anchors"]))
    def scaled(v): return [scaled(x) for x in v] if isinstance(v, list) else {q: scaled(x) for q, x in v.items()} if isinstance(v, dict) else round(v * k, 5)
    A = {key: scaled(v) if isinstance(v, (list, dict)) else v for key, v in A.items()}
    r5 = lambda v: [round(float(x), 5) for x in v]
    scr = P3[body & (zone == ZONE["DISPLAY"]) & (part == 2)]
    if len(scr):
        pts = scr.reshape(-1, 3); c = (pts.min(0) + pts.max(0)) / 2; nrm = np.cross(scr[:, 1] - scr[:, 0], scr[:, 2] - scr[:, 0]).sum(0); nrm /= np.linalg.norm(nrm)
        up = np.cross(nrm, [1.0, 0.0, 0.0]); up /= np.linalg.norm(up); up = up if up[1] > 0 else -up
        A["wheelDisplay"] = {"centre": r5(c), "right": [round(float(np.abs(pts[:, 0] - c[0]).max()), 5), 0.0, 0.0], "up": r5(up * np.abs((pts - c) @ up).max())}
    led = P3[body & (zone == ZONE["SHIFTLED"])].reshape(-1, 3)
    if len(led): A["shiftLights"] = [round(float(led[:, 0].min()), 5), round(float(led[:, 0].max()), 5)]
    A["shiftLamps"] = 12                       # (separate round lamps, evenly spaced)
    bp = P3[body].reshape(-1, 3)
    dims = dict(base["dims"]); dims.update({"length": round(float(np.ptp(bp[:, 2])), 5), "width": round(float(2 * np.abs(bp[:, 0]).max()), 5), "height": round(float(bp[:, 1].max()), 5),
        "wheelbase": round(float(wheelbase), 5), "trackF": round(float(wheels["RF"][0] - wheels["LF"][0]), 5), "trackR": round(float(wheels["RR"][0] - wheels["LR"][0]), 5),
        "wheelRadius": round(float(radius["RF"]), 5), "wheelRadiusR": round(float(radius["RR"]), 5), "bodyworkWidth": round(float(2 * np.abs(bp[:, 0]).max()), 5)})
    arts, door = rig(sc, P3, body, zone, part, wheels, corner, base, wheelbase)
    log("parts: " + ", ".join(f"{int(i)}: {int((part[body] == i).sum())} triangles" for i in np.unique(part[body]) if i))

    # ---- the three meshes
    flat = lambda A3, t: A3[t].reshape(-1, A3.shape[-1])
    geo = b""; stats = {}
    g, nv, nt = encode(flat(P3, body), flat(N3, body), flat(U3, body), np.repeat(zone[body], 3), np.repeat(part[body], 3), True); geo += g; stats["body"] = (nv, nt)
    for label, c in (("wheel", "RF"), ("wheelRear", "RR")):
        t = keep & (where == c)
        g, nv, nt = encode(flat(P3, t) - wheels[c], flat(N3, t), flat(U3, t), np.repeat(zone[t], 3), np.zeros(int(t.sum()) * 3, np.int64), False); geo += g; stats[label] = (nv, nt)
    log("meshes: " + ", ".join(f"{n} {v[0]} vertices / {v[1]} triangles" for n, v in stats.items()))

    if args.preview:
        if args.open:                               # the rig as the game applies it (src/render/cars.js), for the door channel
            for a in arts:
                if a["channel"] != "door": continue
                t = body & (part == a["part"]); q = P3[t].reshape(-1, 3)
                if "offset" in a:
                    w = np.ones(len(q))
                    if "from" in a: f = np.array(a["from"]); e = np.array(a["to"]) - f; w = np.clip((q - f) @ e / (e @ e), 0, 1)
                    P3[t] = (q + np.outer(w, np.array(a["offset"]) * args.open ** a.get("power", 1))).reshape(-1, 3, 3)
                else:
                    ang = a["angle"][1] * args.open
                    P3[t] = rotate(q, np.array(a["pivot"]), a["axis"], ang).reshape(-1, 3, 3); N3[t] = rotate(N3[t].reshape(-1, 3), np.zeros(3), a["axis"], ang).reshape(-1, 3, 3)
        wp = []; wn = []; wz = []
        for c in ("LF", "RF", "LR", "RR"):
            src = "RF" if c[1] == "F" else "RR"; t = keep & (where == src); sx = 1 if c[0] == "R" else -1
            wp.append((P3[t] - wheels[src]) * [sx, 1, 1] + [sx * abs(wheels[src][0]), wheels[src][1], wheels[src][2]]); wn.append(N3[t] * [sx, 1, 1]); wz.append(zone[t])
        preview(args.preview, np.concatenate([P3[body]] + wp), np.concatenate([N3[body]] + wn), np.concatenate([U3[body]] + [np.zeros((len(x), 3, 2)) for x in wp]),
                np.concatenate([zone[body]] + wz), mask, atlas, base["colors"])
        Image.fromarray(atlas).save(os.path.splitext(args.preview)[0] + "_atlas.png")

    # ---- the car file
    def webp(img, **kw):
        buf = io.BytesIO(); Image.fromarray(img).save(buf, "WEBP", **kw); return buf.getvalue()
    comp = zlib.compressobj(9, zlib.DEFLATED, -15); packed = comp.compress(geo) + comp.flush()
    livery = webp(mask, lossless=True, exact=True, quality=100, method=6); detail = webp(atlas, quality=90, method=6)
    blob = struct.pack("<2I", len(packed), len(livery)) + packed + livery + detail
    asset = os.path.join(args.assets, base["asset"]); open(asset, "wb").write(blob)
    text = base["text"]
    def put(text, key, value):
        m = re.search(r"\n  " + key + r": (.*),\n", text); return text[:m.start(1)] + json.dumps(value, separators=(",", ":")) + text[m.end(1):]
    text = put(put(put(put(text, "dims", dims), "anchors", A), "articulations", arts), "livery", {"colors": base["colors"]})
    open(args.out, "w", encoding="utf-8", newline="\n").write(text)
    log(f"wrote {args.out} and {asset}: geometry {len(packed) / 1e6:.2f} MB, livery mask {len(livery) / 1e3:.0f} kB, detail atlas {len(detail) / 1e3:.0f} kB, asset {len(blob) / 1e6:.2f} MB")

if __name__ == "__main__": main()
