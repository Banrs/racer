# Imports the Ferrari 296 GT3 by MattDoesBlender (CC BY-NC-SA 4.0, a glTF binary from Sketchfab) into Alpenglow's
# embedded car format (src/world/carassets.js). Only the shape is taken over: no picture of the model's is stored.
#
#   python tools/import_gt3.py <car.glb> <textures dir> <car .js> [--blender blender] [--work dir] [--assets dir]
#          [--fit paint.f32]
#
# Needs what tools/import_car.py needs (Python 3 with numpy, scipy and Pillow; Blender 4 or newer). The car file is
# read for its hand-set anchors and written back with the measured dims, anchors and articulations.
#
#  - Frame: from the wheels, as in import_car.py. The model stands in centimetres of its own; it is scaled to the car's
#    published wheelbase, 2,660 mm.
#  - Materials: every triangle becomes one of the game's own materials (ZONE), drawn by the shader. Where the model uses
#    one texture as a paint box (switches, hoses, brackets), the colour under the triangle picks the zone (PALETTE).
#  - Dropped: every quad that carries a decal (makers' names, badges, sponsors, warning labels, the number boards), the
#    blurred rims, the low-detail cockpit, the inner copies of the panes, the belts (people/gear.js draws the driver's)
#    and the read-outs laid over the screen.
#  - Paint: not here. The colours are regions laid out in metres (src/render/carlivery.js). tools/liveryfit.mjs compares those regions
#    with the original paint, for which --fit writes points of it (nine float32 each: position, normal, colour).
import sys, os, re, json, zlib, struct, argparse
import numpy as np
from PIL import Image
from import_car import ZONE, car_frame, corner_of, encode, face_normals, load_scene, pieces, sample_points, interp, srgb_to_lin

ZONE = {**ZONE, "LENS": 22, "TOWSTRAP": 23, "MACHINED": 24, "SUEDE": 26, "WEBBING": 27, "SWITCH_BLUE": 28, "SWITCH_YELLOW": 29, "SWITCH_GREEN": 30,
        "SWITCH_CYAN": 31, "SWITCH_RED": 32, "DRL": 33, "FLOCK": 34, "MIRROR": 11}
WHEELBASE = 2.66
MATS = {
    "EXT_Carpaint_Inst": "PAINT", "EXT_Windows": "GLASS", "EXT_Banner": "TRIM", "EXT_Grid": "TRIM", "AUX_LIGHT": "TRIM", "BORRACHA_CHASSIS": "TRIM",
    "METAL_CHASSIS": "METAL", "Steel": "MACHINED", "RADIATOR": "METAL", "Lamp": "HEADLIGHT", "EXT_Glass_Emissive_Front": "LENS", "EXT_Glass_Emissive_Rear": "LENS",
    "MI_Tyre_Flex_Dry_L": "TYRE", "EXT_RIM": "METAL", "EXT_Disc": "DISC", "AR3DMat_Procedural_Realistic_Mirror": "CHROME",
    "INT_Carbon": "CARBON", "INT_CARBON_BAGE": "CARBON", "INT_CARBON_SEAT": "CARBON", "Realistic_Carbon_Fiber": "CARBON", "INT_Steer_Carbon": "CARBON", "INT_Steer_Carbon_Forged": "CARBON",
    "Light_grey_metallic_plastic": "MACHINED", "INT_WELDING": "MACHINED", "INT_METAL_METAL": "METAL", "INT_METAL_CHROME": "METAL", "STEER_METAL": "METAL", "STEER_METAL_GOLD": "METAL",
    "SEATBELT_CHROME": "METAL", "INT_NET": "WEBBING", "SEAT_ALCANTARA": "SUEDE", "SPARCO_FOAM": "TRIM", "STEER_PUNHADURA": "TRIM", "INT_PLASTIC_BLACK": "TRIM", "INT_PLASTIC_DASH": "TRIM",
    "INT_MANGUEIRAS_BLACKS": "TRIM", "MANGUEIRA_AR": "TRIM", "MANGUEIRA_BORRACHA": "TRIM", "BORRACHA_DOORS": "TRIM", "WorldGridMaterial": "METAL", "INT_Racelogic": "TRIM",
    "INT_SAS": "TRIM", "LED_RACELOGIC": "TRIM", "DISPLAY": "DISPLAY", "INT_LED": "SHIFTLED",
}
# paint-box textures: material -> the picture's number in the textures folder
PALETTE = {"INT_ELECTRONICS": 9, "INT_ELECTRONICS_METAL_BLACK": 9, "EXT_Mechanics": 26, "INT_Steer": 20, "EXT_Emissive_Light_Rear": 41, "EXT_Emissive_Light_Front": 41}
DROP_MATS = {"EXT_Details", "INT_DECALS", "INT_BANNER", "BELT_SABELT", "INT_Windows", "INT_Windshield", "PHISICS_DASH", "DISPLAY_SAS", "RPMBAR", "PHONE_screen"}
DROP_NODES = re.compile(r"(COCKPIT|STEER)_LR|RIM_BLUR|CINTURE|LED(FUEL|LIGHTS|PIT|TIRE)|INT_LED")
# lit elements by the name of their node
LAMPS = [(r"\bB0_|ST_REAR", "TAILLIGHT"), (r"RAIN_LIGHTS", "RAINLIGHT"), (r"ST_FRONT", "DRL")]
UPRIGHTS = {"LF": 11, "RF": 15, "LR": 19, "RR": 24}

# The game's plain material nearest to a colour of the paint box (sRGB, 0 to 255).
def zone_of_colour(rgb, exterior):
    r, g, b = (float(v) for v in rgb); hi, lo = max(r, g, b), min(r, g, b)
    if hi - lo > 70:
        if r == hi and g > 0.6 * r and b < 0.55 * r: return ZONE["SWITCH_YELLOW"]
        if r == hi: return ZONE["SWITCH_RED"]
        return ZONE["SWITCH_BLUE"] if b == hi else ZONE["SWITCH_GREEN"]
    if hi < 72: return ZONE["TRIM"]
    if hi < 150: return ZONE["METAL"]
    return ZONE["MACHINED"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("glb"); ap.add_argument("textures"); ap.add_argument("car")
    ap.add_argument("--blender", default=os.environ.get("BLENDER", "blender")); ap.add_argument("--work", required=True); ap.add_argument("--fit")
    ap.add_argument("--assets", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "assets"))
    args = ap.parse_args(); os.makedirs(args.work, exist_ok=True)
    sc = load_scene(args.glb, args.work, args.blender)
    for o in sc["objects"]: o["name"] = o["chain"][1]          # (glTF meshes are called Object_n, their nodes have the names)
    to_model, to_model_n, wheels, radius, corner, s = car_frame(sc, WHEELBASE)
    objs = sc["objects"]; names = [o["name"] for o in objs]
    P3 = to_model(sc["P"].reshape(-1, 3)).reshape(-1, 3, 3); N3 = to_model_n(sc["N"].reshape(-1, 3)).reshape(-1, 3, 3)
    mats = np.array(sc["materials"])[sc["mat"]]; chains = [" ".join(o["chain"]) for o in objs]
    unknown = sorted(set(sc["materials"]) - set(MATS) - set(PALETTE) - DROP_MATS)
    if unknown: raise SystemExit("materials without a rule: " + ", ".join(unknown))

    # ---- zones
    zone = np.array([ZONE[MATS.get(m, "TRIM")] for m in sc["materials"]])[sc["mat"]]
    mid_uv = sc["UV"].mean(1)
    for m, k in PALETTE.items():
        t = np.nonzero(mats == m)[0]
        if not len(t): continue
        im = np.asarray(Image.open(os.path.join(args.textures, f"gltf_embedded_{k}.png")).convert("RGB")); h, w = im.shape[:2]
        uv = mid_uv[t] - np.floor(mid_uv[t])
        # (the pictures of the download's textures folder stand on their heads: their first row is v = 0 in Blender)
        px = im[np.clip((uv[:, 1] * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]
        key = (px // 8).astype(np.int64) @ [1024, 32, 1]; table = {}
        for q in np.unique(key): table[q] = zone_of_colour(px[key == q].mean(0), m.startswith("EXT"))
        zone[t] = [table[q] for q in key]
        if m.startswith("EXT_Emissive"): zone[t[zone[t] >= ZONE["SWITCH_BLUE"]]] = ZONE["TAILLIGHT" if "Rear" in m else "METAL"]
    for pattern, z in LAMPS:
        hit = np.array([bool(re.search(pattern, c)) for c in chains]); zone[hit[sc["obj"]]] = ZONE[z]
    # the lens that covers a lamp is drawn as clear glass; its frame (the opaque edge) stays with the lamp's housing
    drop = np.array([bool(DROP_NODES.search(c)) for c in chains]); keep = ~drop[sc["obj"]] & ~np.isin(mats, list(DROP_MATS))
    where = np.array([corner.get(corner_of(o["chain"], "WHEEL_") or corner_of(o["chain"], "DISC_"), "") for o in objs])[sc["obj"]]
    body = keep & (where == "")

    # ---- moving parts
    part = np.zeros(len(P3), np.int64); r5 = lambda v: [round(float(x), 5) for x in v]; arts = []
    part[np.array(["STEER_HR" in c for c in chains])[sc["obj"]]] = 2
    # (the column's shaft and shroud stay with the car: the wheel is what lies in its own flat disc)
    grip = body & (mats == "STEER_PUNHADURA"); q = P3[grip].reshape(-1, 3); c = (q.min(0) + q.max(0)) / 2
    w, v = np.linalg.eigh(np.cov((q - q.mean(0)).T)); axis = v[:, 0] * (1 if v[2, 0] < 0 else -1)
    arts.append({"part": 2, "channel": "steer", "pivot": r5(c), "axis": r5(axis), "angle": [0, 8.2673491]})
    susp = np.array([corner.get(corner_of(o["chain"], "SUSP_"), "") for o in objs])[sc["obj"]]
    for name, pid in UPRIGHTS.items():
        part[body & (susp == name)] = pid; ch = "comp" + ("F" if name[1] == "F" else "R") + name[0]
        if name[1] == "F": arts.append({"part": pid, "channel": "steer", "pivot": r5(wheels[name]), "axis": [0.0, 1.0, 0.0], "angle": [0, -1]})
        arts.append({"part": pid, "channel": ch, "offset": [0.0, 1.0, 0.0]})

    # ---- dims and anchors
    text = open(args.car, encoding="utf-8").read()
    field = lambda key: json.loads(re.search(r"\n  " + key + r": (.*),\n", text).group(1))
    A = field("anchors"); paint = P3[body & (zone == ZONE["PAINT"])].reshape(-1, 3); bp = P3[body].reshape(-1, 3)
    mirrors = np.array(["MIRROR_" in n for n in chains])[sc["obj"]]; shell = P3[body & (zone == ZONE["PAINT"]) & ~np.array(["DOOR" in x for x in chains])[sc["obj"]]].reshape(-1, 3)
    dims = {"length": float(np.ptp(paint[:, 2])), "width": float(2 * np.abs(paint[:, 0]).max()), "height": float(paint[:, 1].max()), "wheelbase": WHEELBASE,
            "trackF": float(wheels["RF"][0] - wheels["LF"][0]), "trackR": float(wheels["RR"][0] - wheels["LR"][0]), "wheelRadius": float(radius["RF"]), "wheelRadiusR": float(radius["RR"]),
            "bodyworkWidth": float(2 * np.abs(shell[:, 0]).max())}
    dims = {k: round(v, 5) for k, v in dims.items()}; dims["useForPhysics"] = True
    scr = P3[body & (zone == ZONE["DISPLAY"])]; lab, _ = pieces(scr); size = [np.linalg.norm(np.ptp(scr[lab == i].reshape(-1, 3), axis=0)) for i in np.unique(lab)]
    scr = scr[lab == np.unique(lab)[int(np.argmax(size))]]; pts = scr.reshape(-1, 3); c = (pts.min(0) + pts.max(0)) / 2
    nrm = np.cross(scr[:, 1] - scr[:, 0], scr[:, 2] - scr[:, 0]).sum(0); nrm /= np.linalg.norm(nrm); up = np.cross(nrm, [1.0, 0, 0]); up /= np.linalg.norm(up); up = up if up[1] > 0 else -up
    A["wheelDisplay"] = {"centre": r5(c), "right": [round(float(np.abs(pts[:, 0] - c[0]).max()), 5), 0.0, 0.0], "up": r5(up * np.abs((pts - c) @ up).max())}
    led = P3[body & (zone == ZONE["SHIFTLED"])]; n = len(np.unique(pieces(led)[0])); x = np.sort(led.mean(1)[:, 0]); pitch = (x[-1] - x[0]) / (n - 1)
    A["shiftLights"] = [round(float(x[0] - pitch / 2), 5), round(float(x[-1] + pitch / 2), 5)]; A["shiftLamps"] = n

    # ---- the meshes: body, wheels; the panes and lamp covers stay in the body as GLASS and LENS (carassets.js parts them)
    flat = lambda A3, t: A3[t].reshape(-1, A3.shape[-1]); U3 = np.zeros((len(P3), 3, 2)); geo = b""
    g, nv, nt = encode(flat(P3, body), flat(N3, body), flat(U3, body), np.repeat(zone[body], 3), np.repeat(part[body], 3), False); geo += g; stats = [("body", nv, nt)]
    for label, c in (("wheel", "RF"), ("wheelRear", "RR")):
        t = keep & (where == c)
        g, nv, nt = encode(flat(P3, t) - wheels[c], flat(N3, t), flat(U3, t), np.repeat(zone[t], 3), np.zeros(int(t.sum()) * 3, np.int64), False); geo += g; stats.append((label, nv, nt))
    comp = zlib.compressobj(9, zlib.DEFLATED, -15); packed = comp.compress(geo) + comp.flush()
    asset = os.path.join(args.assets, re.search(r"\n  asset: [\"']([\w.-]+)[\"']", text).group(1))
    open(asset, "wb").write(struct.pack("<2I", len(packed), 0) + packed)          # (no livery and no detail picture)
    for key, value in (("dims", dims), ("anchors", A), ("articulations", arts)):
        m = re.search(r"\n  " + key + r": (.*),\n", text); text = text[:m.start(1)] + json.dumps(value, separators=(",", ":")) + text[m.end(1):]
    open(args.car, "w", encoding="utf-8", newline="\n").write(text)
    print("wheels", {k: r5(v) for k, v in wheels.items()}); print("dims", dims); print("anchors", A)
    print(", ".join(f"{a}: {b} vertices, {c} triangles" for a, b, c in stats), f"; asset {8 + len(packed)} bytes")
    zn = {v: k for k, v in ZONE.items()}; print("zones", {zn[z]: int((zone[body] == z).sum()) for z in np.unique(zone[body])})
    for name, m in (("exhaust?", "Steel"), ("mirror", "AR3DMat_Procedural_Realistic_Mirror"), ("lamps", "Lamp")):
        for i in np.unique(sc["obj"][body & (mats == m)]):
            q = P3[(sc["obj"] == i)].reshape(-1, 3); print(name, chains[i].split()[1], r5(q.min(0)), r5(q.max(0)))

    # ---- the original's paint as points in the car's frame: what carlivery.js is fitted to (tools/livery_fit.mjs)
    if args.fit:
        rng = np.random.default_rng(1); t = np.nonzero(body & (mats == "EXT_Carpaint_Inst"))[0]; tri, wt = sample_points(P3[t], 25000, rng); tri = t[tri]
        im = np.asarray(Image.open(os.path.join(args.textures, "gltf_embedded_37.png")).convert("RGB")); h, w = im.shape[:2]
        uv = interp(sc["UV"], tri, wt); uv -= np.floor(uv); px = im[np.clip((uv[:, 1] * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]
        np.concatenate([interp(P3, tri, wt), interp(N3, tri, wt), px / 255], 1).astype("<f4").tofile(args.fit)

if __name__ == "__main__": main()
