"""Measure the earlier Blender-built car (R57) and the procedural dump: sections, height maps, deviation maps.

usage (venv python with bpy):
    python tools/rb17/scan.py section --s -1.6 [-1.4 ...] [--box w0 w1 h0 h1] [--out FILE.png]
    python tools/rb17/scan.py section --w 0.9 ...        (longitudinal section, s across, h up)
    python tools/rb17/scan.py section --h 0.5 ...        (waterline, s across, w up)
    python tools/rb17/scan.py map --dir above --box s0 s1 w0 w1 [--step 0.008] [--out FILE.png]
    python tools/rb17/scan.py probe --dir above --at s w [s w ...]

Everything is in the car frame [s aft, w right, h up] at the 3.150 m wheelbase; R57 is scaled by 3.150 / 3.185.
R57 is a measured reference for where things are, not a surface to copy: its skin is lumpy and its
open points are listed in assets/rb17/solo/README.md.
"""

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
R57_GLB = ROOT / "assets" / "rb17" / "solo" / "model" / "rb17-r57.glb"
R57_CACHE = OUT / "r57_scan.npz"
SCALE = 3.150 / 3.185
SKIN = r"Primary coachwork|Engine spine|roof hoop|windscreen|door glazing|gullwing"


class Soup:
    """Triangles with an object name per triangle."""

    def __init__(self, verts, tris, owner, names, zones=None):
        self.verts = np.asarray(verts, np.float64)
        self.tris = np.asarray(tris, np.int64)
        self.owner = np.asarray(owner, np.int32)
        self.names = list(names)
        self.zones = zones
        self._bvh = {}

    def select(self, pattern):
        if not pattern:
            return np.ones(len(self.tris), bool)
        keep = np.array([bool(re.search(pattern, n)) for n in self.names])
        return keep[self.owner]

    def bvh(self, pattern=None):
        if pattern not in self._bvh:
            import bpy  # noqa: F401  (the bpy wheel provides mathutils)
            from mathutils.bvhtree import BVHTree

            mask = self.select(pattern)
            self._bvh[pattern] = (BVHTree.FromPolygons(self.verts.tolist(), self.tris[mask].tolist()), np.flatnonzero(mask))
        return self._bvh[pattern]


def load_r57():
    if R57_CACHE.exists():
        z = np.load(R57_CACHE, allow_pickle=False)
        return Soup(z["verts"], z["tris"], z["owner"], [str(n) for n in z["names"]])
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(R57_GLB))
    deps = bpy.context.evaluated_depsgraph_get()
    verts, tris, owner, names, base = [], [], [], [], 0
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        ev = obj.evaluated_get(deps)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        m = np.array(ev.matrix_world)
        co = (co @ m[:3, :3].T + m[:3, 3]) * SCALE
        lt = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", lt)
        verts.append(co)
        tris.append(lt.reshape(-1, 3) + base)
        owner.append(np.full(len(me.loop_triangles), len(names), np.int32))
        names.append(obj.name)
        base += len(co)
        ev.to_mesh_clear()
    OUT.mkdir(parents=True, exist_ok=True)
    soup = Soup(np.concatenate(verts), np.concatenate(tris), np.concatenate(owner), names)
    np.savez_compressed(R57_CACHE, verts=soup.verts, tris=soup.tris, owner=soup.owner, names=np.array(names))
    return soup


def load_dump(folder=None):
    folder = Path(folder or OUT / "dump")
    meta = json.loads((folder / "mesh.json").read_text())
    blob = (folder / "mesh.bin").read_bytes()
    verts, tris, owner, names, zones, base = [], [], [], [], [], 0
    for o in meta["objects"]:
        nv, nt = o["vertices"], o["triangles"]
        pos = np.frombuffer(blob, np.float32, nv * 3, o["positions"]).reshape(-1, 3)
        idx = np.frombuffer(blob, np.uint32, nt * 3, o["indices"]).reshape(-1, 3).astype(np.int64)
        zone = np.frombuffer(blob, np.uint8, nv, o["zones"])
        verts.append(pos)
        tris.append(idx + base)
        owner.append(np.full(nt, len(names), np.int32))
        zones.append(zone[idx[:, 0]])
        names.append(o["name"])
        base += nv
    return Soup(np.concatenate(verts), np.concatenate(tris), np.concatenate(owner), names, np.concatenate(zones))


# ---- Sections --------------------------------------------------------------------------------------

def cut(soup, axis, value, mask=None):
    """Segments (n, 2, 3) where the plane x[axis] = value crosses the triangles."""
    t = soup.tris if mask is None else soup.tris[mask]
    p = soup.verts[t]
    d = p[..., axis] - value
    hit = (d.min(axis=1) < 0) & (d.max(axis=1) > 0)
    p, d = p[hit], d[hit]
    ends = np.zeros((len(p), 2, 3))
    count = np.zeros(len(p), np.int32)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        cross = d[:, i] * d[:, j] < 0
        f = np.where(cross, d[:, i] / np.where(cross, d[:, i] - d[:, j], 1.0), 0.0)
        point = p[:, i] + f[:, None] * (p[:, j] - p[:, i])
        slot = np.minimum(count, 1)
        ends[cross, slot[cross]] = point[cross]
        count += cross
    return ends[count >= 2], np.flatnonzero(hit)[count >= 2]


def font(size):
    for candidate in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


PLANES = {"s": (1, 2, "w", "h"), "w": (0, 2, "s", "h"), "h": (0, 1, "s", "w")}


def section_tile(sources, axis_name, value, box, ppm, title=None, skin_only=False):
    """sources: list of (soup, mask, colour, width). box = [a0, a1, b0, b1] in the section plane."""
    axis = "swh".index(axis_name)
    ia, ib, la, lb = PLANES[axis_name]
    a0, a1, b0, b1 = box
    W, H = round((a1 - a0) * ppm), round((b1 - b0) * ppm)
    im = Image.new("RGB", (W, H), (16, 18, 24))
    draw = ImageDraw.Draw(im)
    f = font(12)
    to_px = lambda a, b: ((a - a0) * ppm, (b1 - b) * ppm)
    step = 0.1 if ppm < 1500 else 0.05
    for g in np.arange(np.ceil(a0 / step) * step, a1 + 1e-9, step):
        x = to_px(g, 0)[0]
        major = abs(g / 0.5 - round(g / 0.5)) < 1e-6
        draw.line([(x, 0), (x, H)], fill=(62, 66, 78) if major else (34, 37, 46))
        draw.text((x + 2, H - 14), f"{g:.2f}".rstrip("0").rstrip("."), fill=(120, 126, 140), font=f)
    for g in np.arange(np.ceil(b0 / step) * step, b1 + 1e-9, step):
        y = to_px(0, g)[1]
        major = abs(g / 0.5 - round(g / 0.5)) < 1e-6
        draw.line([(0, y), (W, y)], fill=(62, 66, 78) if major else (34, 37, 46))
        draw.text((2, y + 1), f"{g:.2f}".rstrip("0").rstrip("."), fill=(120, 126, 140), font=f)
    for soup, mask, colour, width in sources:
        segs, _ = cut(soup, axis, value, mask)
        for seg in segs:
            draw.line([to_px(seg[0, ia], seg[0, ib]), to_px(seg[1, ia], seg[1, ib])], fill=colour, width=width)
    draw.text((6, 4), title or f"{axis_name} = {value:+.3f}   ({la} across, {lb} up)", fill=(255, 235, 120), font=font(15))
    return im


def radial_view(soup, pivot, angle):
    """The same triangles in a frame turned about the vertical through `pivot`: axis 0 runs along the ray at `angle`
    degrees (0 = straight ahead, 90 = outboard), axis 1 is the distance off that ray, axis 2 is height."""
    a = np.radians(angle)
    d = np.array([-np.cos(a), np.sin(a)])
    n = np.array([np.sin(a), np.cos(a)])
    rel = soup.verts[:, :2] - np.asarray(pivot, float)
    turned = Soup(np.stack([rel @ d, rel @ n, soup.verts[:, 2]], axis=1), soup.tris, soup.owner, soup.names, soup.zones)
    return turned


def default_sources(r57, dump, r57_pattern=None, dump_pattern=None):
    out = []
    if r57 is not None:
        skin = r57.select(SKIN)
        chosen = r57.select(r57_pattern)
        out.append((r57, chosen & ~skin, (70, 82, 104), 1))
        out.append((r57, chosen & skin, (90, 200, 255), 2))
    if dump is not None:
        chosen = dump.select(dump_pattern)
        paint = dump.zones == 0
        out.append((dump, chosen & ~paint, (190, 150, 60), 1))
        out.append((dump, chosen & paint, (255, 70, 70), 2))
    return out


def sheet(tiles, columns, pad=4):
    w = max(t.size[0] for t in tiles)
    h = max(t.size[1] for t in tiles)
    rows = (len(tiles) + columns - 1) // columns
    out = Image.new("RGB", (columns * w + (columns - 1) * pad, rows * h + (rows - 1) * pad), (0, 0, 0))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % columns) * (w + pad), (i // columns) * (h + pad)))
    return out


# ---- Ray maps --------------------------------------------------------------------------------------

DIRS = {
    # name: (ray direction, the two in-plane axes, depth axis, sign so that larger = further out)
    "above": ((0, 0, -1), (0, 1), 2, 1.0),
    "below": ((0, 0, 1), (0, 1), 2, -1.0),
    "right": ((0, -1, 0), (0, 2), 1, 1.0),
    "left": ((0, 1, 0), (0, 2), 1, -1.0),
    "front": ((1, 0, 0), (1, 2), 0, -1.0),
    "rear": ((-1, 0, 0), (1, 2), 0, 1.0),
}


def ray_map(soup, direction, a, b, pattern=None, min_facing=None):
    """First hit along `direction` for every (a, b) of the grid. Returns depth (nan = miss), normals, triangle ids."""
    import bpy  # noqa: F401
    from mathutils import Vector

    d, (ia, ib), depth_axis, _ = DIRS[direction]
    bvh, ids = soup.bvh(pattern)
    dv = Vector(d)
    A, B = np.meshgrid(a, b, indexing="ij")
    depth = np.full(A.shape, np.nan)
    normal = np.zeros(A.shape + (3,))
    tri = np.full(A.shape, -1, np.int64)
    origin = [0.0, 0.0, 0.0]
    far = -12.0 * np.asarray(d, float)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            origin[0], origin[1], origin[2] = far
            origin[ia] = A[i, j]
            origin[ib] = B[i, j]
            start = Vector(origin)
            for _ in range(6):
                loc, nrm, index, dist = bvh.ray_cast(start, dv)
                if loc is None:
                    break
                if min_facing is None or -(nrm.dot(dv)) * (1 if nrm.dot(dv) < 0 else -1) >= min_facing:
                    depth[i, j] = loc[depth_axis]
                    normal[i, j] = nrm
                    tri[i, j] = ids[index]
                    break
                start = loc + dv * 1e-4
    return depth, normal, tri


def colour_map(values, lo, hi):
    """Blue (low) through white to red (high)."""
    t = np.clip((values - lo) / (hi - lo), 0, 1)
    r = np.clip(2 * t, 0, 1)
    b = np.clip(2 - 2 * t, 0, 1)
    g = 1 - np.abs(2 * t - 1)
    rgb = np.stack([r, g * 0.9 + 0.1 * np.minimum(r, b), b], -1)
    rgb[np.isnan(values)] = (0.08, 0.08, 0.1)
    return (rgb * 255).astype(np.uint8)


def depth_image(depth, a, b, direction, zoom, contour=0.02):
    """Shaded relief with contour lines; the image has the first map axis across."""
    _, _, _, sign = DIRS[direction]
    z = depth * sign
    ga, gb = np.gradient(np.nan_to_num(z, nan=0.0), a, b)
    shade = np.clip(0.62 - 0.45 * ga - 0.35 * gb, 0, 1)
    band = np.floor(z / contour)
    edge = np.zeros(z.shape, bool)
    edge[1:, :] |= band[1:, :] != band[:-1, :]
    edge[:, 1:] |= band[:, 1:] != band[:, :-1]
    img = (shade * 235)[..., None].repeat(3, -1)
    img[edge] *= 0.55
    img[np.isnan(depth)] = (14, 14, 20)
    im = Image.fromarray(img.astype(np.uint8).transpose(1, 0, 2)[::-1])
    return im.resize((im.size[0] * zoom, im.size[1] * zoom), Image.NEAREST)


def annotate_axes(im, a, b, la, lb, title):
    draw = ImageDraw.Draw(im)
    f = font(12)
    W, H = im.size
    for g in np.arange(np.ceil(a[0] / 0.1) * 0.1, a[-1] + 1e-9, 0.1):
        x = (g - a[0]) / (a[-1] - a[0]) * W
        draw.line([(x, 0), (x, H)], fill=(255, 220, 0) if abs(g / 0.5 - round(g / 0.5)) < 1e-6 else (120, 110, 40))
        draw.text((x + 2, H - 14), f"{g:.1f}", fill=(255, 235, 120), font=f)
    for g in np.arange(np.ceil(b[0] / 0.1) * 0.1, b[-1] + 1e-9, 0.1):
        y = H - (g - b[0]) / (b[-1] - b[0]) * H
        draw.line([(0, y), (W, y)], fill=(255, 220, 0) if abs(g / 0.5 - round(g / 0.5)) < 1e-6 else (120, 110, 40))
        draw.text((2, y + 1), f"{g:.1f}", fill=(255, 235, 120), font=f)
    draw.rectangle([0, 0, 9 * len(title) + 12, 20], fill=(0, 0, 0))
    draw.text((6, 3), title, fill=(255, 235, 120), font=font(14))
    return im


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd", required=True)
    sec = sub.add_parser("section")
    sec.add_argument("--s", type=float, nargs="*", default=[])
    sec.add_argument("--w", type=float, nargs="*", default=[])
    sec.add_argument("--h", type=float, nargs="*", default=[])
    sec.add_argument("--radial", type=float, nargs="*", default=[],
                     help="pivot s, pivot w, then angles in degrees (0 = ahead, 90 = outboard): vertical sections through the pivot")
    sec.add_argument("--box", type=float, nargs=4, help="plane window a0 a1 b0 b1")
    sec.add_argument("--ppm", type=float, default=600.0, help="pixels per metre")
    sec.add_argument("--columns", type=int, default=3)
    sec.add_argument("--src", default="r57,dump")
    sec.add_argument("--r57", default=None, help="regex of R57 object names to keep")
    sec.add_argument("--dump", default=None, help="regex of dump object names to keep")
    sec.add_argument("--out", type=Path, default=OUT / "section.png")
    mp = sub.add_parser("map")
    mp.add_argument("--dir", choices=DIRS, default="above")
    mp.add_argument("--box", type=float, nargs=4, required=True)
    mp.add_argument("--step", type=float, default=0.008)
    mp.add_argument("--zoom", type=int, default=2)
    mp.add_argument("--range", type=float, default=0.03, help="deviation colour range, metres")
    mp.add_argument("--r57", default=SKIN)
    mp.add_argument("--dump", default="forebody|greenhouse|sidepod|rear")
    mp.add_argument("--out", type=Path, default=OUT / "map.png")
    pr = sub.add_parser("probe")
    pr.add_argument("--dir", choices=DIRS, default="above")
    pr.add_argument("--at", type=float, nargs="+", required=True)
    pr.add_argument("--r57", default=SKIN)
    pr.add_argument("--dump", default="forebody|greenhouse|sidepod|rear")
    args = cli.parse_args()

    if args.cmd == "section":
        want = args.src.split(",")
        r57 = load_r57() if "r57" in want else None
        dump = load_dump() if "dump" in want else None
        sources = default_sources(r57, dump, args.r57, args.dump)
        defaults = {"s": [0.0, 1.1, 0.0, 1.15], "w": [-2.7, 2.6, 0.0, 1.15], "h": [-2.7, 2.6, 0.0, 1.1]}
        tiles = []
        for name in "swh":
            for value in getattr(args, name):
                tiles.append(section_tile(sources, name, value, args.box or defaults[name], args.ppm))
        if args.radial:
            pivot, angles = args.radial[:2], args.radial[2:]
            for angle in angles:
                turned = {}
                for soup in (r57, dump):
                    if soup is not None:
                        turned[id(soup)] = radial_view(soup, pivot, angle)
                srcs = [(turned[id(soup)], mask, colour, width) for soup, mask, colour, width in sources]
                title = f"radial {angle:g} deg from (s {pivot[0]:+.2f}, w {pivot[1]:+.2f})   (reach across, h up)"
                tiles.append(section_tile(srcs, "w", 0.0, args.box or [0.0, 1.2, 0.0, 0.85], args.ppm, title))
        out = sheet(tiles, min(args.columns, len(tiles)))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.save(args.out)
        print(f"{len(tiles)} sections -> {args.out} {out.size}  (R57 skin cyan, R57 other grey-blue, dump paint red, dump other amber)")
        return

    r57, dump = load_r57(), load_dump()
    if args.cmd == "probe":
        pts = np.asarray(args.at, float).reshape(-1, 2)
        for a, b in pts:
            row = []
            for soup, pattern in ((r57, args.r57), (dump, args.dump)):
                depth, _, tri = ray_map(soup, args.dir, [a], [b], pattern)
                row.append(f"{depth[0, 0]:.4f} ({soup.names[soup.owner[tri[0, 0]]] if tri[0, 0] >= 0 else '-'})")
            print(f"{args.dir} at ({a:.3f}, {b:.3f}): r57 {row[0]} | dump {row[1]}")
        return

    a0, a1, b0, b1 = args.box
    a = np.arange(a0, a1 + 1e-9, args.step)
    b = np.arange(b0, b1 + 1e-9, args.step)
    _, (ia, ib), _, sign = DIRS[args.dir]
    la, lb = "swh"[ia], "swh"[ib]
    d_ref, _, _ = ray_map(r57, args.dir, a, b, args.r57)
    d_new, _, _ = ray_map(dump, args.dir, a, b, args.dump)
    diff = (d_new - d_ref) * sign
    both = ~np.isnan(diff)
    tiles = [
        annotate_axes(depth_image(d_ref, a, b, args.dir, args.zoom), a, b, la, lb, f"R57 from {args.dir}, 20 mm contours"),
        annotate_axes(depth_image(d_new, a, b, args.dir, args.zoom), a, b, la, lb, f"procedural from {args.dir}"),
    ]
    img = colour_map(diff, -args.range, args.range).transpose(1, 0, 2)[::-1]
    im = Image.fromarray(img)
    im = im.resize((im.size[0] * args.zoom, im.size[1] * args.zoom), Image.NEAREST)
    tiles.append(annotate_axes(im, a, b, la, lb, f"procedural - R57, red = proud, range +-{args.range * 1000:.0f} mm"))
    out = sheet(tiles, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    if both.any():
        v = diff[both] * 1000
        print(f"{args.dir}: {both.sum()} cells compared, mean {v.mean():+.1f} mm, rms {np.sqrt((v ** 2).mean()):.1f} mm, "
              f"p95 |d| {np.percentile(np.abs(v), 95):.1f} mm, max |d| {np.abs(v).max():.1f} mm -> {args.out} {out.size}")


if __name__ == "__main__":
    main()
