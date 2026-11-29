"""Look at and measure the Top Gear photographs directly.

usage: python tools/rb17/photo.py crop VIEW X0 Y0 X1 Y1 [--grid 200] [--width 1800] [--gamma 1.0]
                                        [--features] [--out NAME]
       python tools/rb17/photo.py views

VIEW is a view of views.py that uses a calibrated camera, or a camera name. The rectangle is in native pixels
of that photograph (0 0 0 0 means the whole photo, or the view's own window). The crop carries a native-pixel
grid, so positions can be read off and handed to trace.py. With --features the generator's feature curves
(tools/rb17/out/dump/features.json, written by dump.mjs) are projected on top.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "assets" / "rb17" / "solo" / "tools"))
sys.path.insert(0, str(HERE))

import refview  # noqa: E402
from cameras import REGISTRY, Camera  # noqa: E402
from views import VIEWS  # noqa: E402

OUT = HERE / "out"
CAMERA_SCALE = 3.150 / 3.185
Image.MAX_IMAGE_PIXELS = 200_000_000
COLOURS = [(255, 60, 220), (60, 255, 120), (255, 200, 40), (80, 200, 255), (255, 110, 60), (190, 130, 255)]


def camera_of(view):
    if view in VIEWS and "cam" in VIEWS[view]:
        cam = Camera(VIEWS[view]["cam"])
        rect = VIEWS[view].get("rect")
    else:
        cam = Camera(view)
        rect = None
    cam.C = cam.C * CAMERA_SCALE
    return cam, rect


def font(size):
    for candidate in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_grid(image, rect, scale, step):
    draw = ImageDraw.Draw(image)
    f = font(13)
    x0, y0, x1, y1 = rect
    for gx in range((x0 // step + 1) * step, x1, step):
        u = (gx - x0) * scale
        draw.line([(u, 0), (u, image.size[1])], fill=(255, 220, 0, 90), width=1)
        draw.text((u + 2, 2), str(gx), fill=(255, 255, 0), font=f)
    for gy in range((y0 // step + 1) * step, y1, step):
        v = (gy - y0) * scale
        draw.line([(0, v), (image.size[0], v)], fill=(255, 220, 0, 90), width=1)
        draw.text((2, v + 2), str(gy), fill=(255, 255, 0), font=f)


def load_features(path=None):
    path = Path(path) if path else OUT / "dump" / "features.json"
    if not path.exists():
        return {}
    return {k: np.asarray(v, float) for k, v in json.loads(path.read_text()).items()}


def draw_curves(image, rect, scale, cam, curves, width=2, names=True, colours=None):
    """curves: {name: (N, 3) car-frame points [s, w, h]} projected through cam."""
    draw = ImageDraw.Draw(image)
    f = font(13)
    for k, (name, pts) in enumerate(curves.items()):
        colour = (colours or {}).get(name, COLOURS[k % len(COLOURS)])
        px, depth = cam.project(pts)
        p = (px - [rect[0], rect[1]]) * scale
        ok = depth > 0.1
        seg = []
        for q, good in zip(p, ok):
            if good:
                seg.append(tuple(q))
            else:
                if len(seg) > 1:
                    draw.line(seg, fill=colour, width=width)
                seg = []
        if len(seg) > 1:
            draw.line(seg, fill=colour, width=width)
        if names and ok.any():
            inside = [q for q in p[ok] if 0 <= q[0] < image.size[0] - 60 and 12 <= q[1] < image.size[1] - 12]
            if inside:
                q = inside[len(inside) // 2]
                draw.text((q[0] + 4, q[1] - 14), name, fill=colour, font=f)


def crop(view, rect, width=1800, grid=200, gamma=1.0, features=None, only=None, line=2):
    cam, own = camera_of(view)
    if not rect or not any(rect):
        rect = own or [0, 0, *cam.size]
    rect = [int(round(v)) for v in rect]
    scale = width / (rect[2] - rect[0])
    image = refview.photo(cam.photo).crop(tuple(rect))
    if gamma != 1.0:
        lut = [round(255 * (i / 255) ** gamma) for i in range(256)] * 3
        image = image.point(lut)
    size = (width, max(1, round((rect[3] - rect[1]) * scale)))
    image = image.resize(size, Image.LANCZOS if scale < 1 else Image.BICUBIC)
    if features:
        curves = {k: v for k, v in features.items() if not only or any(k.startswith(o) for o in only)}
        draw_curves(image, rect, scale, cam, curves, width=line)
    if grid:
        draw_grid(image, rect, scale, grid)
    return image, rect, scale


# ---- Traces ----------------------------------------------------------------------------------------
SPEC = HERE / "photo-traces.json"
TRACES = OUT / "traces.json"


def iso_contour(photo_name, rect, level, seed, sigma=1.5, channel=None, bright=False, close=0):
    """Outline of the dark (or bright) region that holds `seed` (native pixels), holes filled.

    close: radius in pixels of a morphological closing, to bridge thin bright things crossing a dark region."""
    from scipy import ndimage
    from skimage import measure

    x0, y0, x1, y1 = rect
    rgb = refview.pixels(photo_name)[y0:y1, x0:x1].astype(np.float32)
    field = (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114) if channel is None else rgb[..., channel]
    field = ndimage.gaussian_filter(field, sigma)
    mask = (field > level) if bright else (field < level)
    if close:
        r = int(close)
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        mask = ndimage.binary_closing(mask, structure=(xx * xx + yy * yy <= r * r), border_value=0)
    labels, _ = ndimage.label(mask)
    sy, sx = int(round(seed[1] - y0)), int(round(seed[0] - x0))
    comp = labels[sy, sx]
    if comp == 0:
        near = labels[max(0, sy - 25):sy + 26, max(0, sx - 25):sx + 26]
        found = near[near > 0]
        if not len(found):
            raise ValueError(f"nothing {'brighter' if bright else 'darker'} than {level} near the seed (it reads {field[sy, sx]:.0f})")
        comp = np.bincount(found).argmax()
    region = ndimage.binary_fill_holes(labels == comp)
    if region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any():
        print("    warning: the region touches the rectangle's border")
    # Sub-pixel boundary: the iso-contours of the smoothed image that lie on the region's rim.
    rim = region ^ ndimage.binary_erosion(region)
    best, best_len = None, 0
    for c in measure.find_contours(np.where(ndimage.binary_dilation(region, iterations=3), field, level + (-50 if bright else 50)), level):
        if len(c) < 40:
            continue
        on = rim[np.clip(np.rint(c[:, 0]).astype(int), 0, rim.shape[0] - 1), np.clip(np.rint(c[:, 1]).astype(int), 0, rim.shape[1] - 1)]
        near = ndimage.binary_dilation(rim, iterations=2)[np.clip(np.rint(c[:, 0]).astype(int), 0, rim.shape[0] - 1), np.clip(np.rint(c[:, 1]).astype(int), 0, rim.shape[1] - 1)]
        if near.mean() > 0.6 and len(c) > best_len:
            best, best_len = c, len(c)
    if best is None:
        best = max(measure.find_contours(ndimage.gaussian_filter(region.astype(float), 1.0), 0.5), key=len)
    return best[:, ::-1] + [x0, y0]


def insert_reviewed_arc(points, observations):
    """Replace one ambiguous bank of a closed image trace with its independent survey."""
    from scipy.interpolate import PchipInterpolator
    points = np.asarray(points)
    samples = np.asarray(observations)
    y = np.linspace(samples[0, 1], samples[-1, 1], int(np.ptp(samples[:, 1]) / 2) + 1)
    arc = np.column_stack((PchipInterpolator(samples[:, 1], samples[:, 0])(y), y))
    a, b = [np.argmin(np.linalg.norm(points - p, axis=1)) for p in arc[[0, -1]]]
    rotated = np.roll(points, -a, axis=0)
    j = (b - a) % len(points)
    lengths = np.linalg.norm(np.diff(np.vstack((rotated, rotated[0])), axis=0), axis=1)
    if lengths[:j].sum() < lengths[j:].sum():
        return np.vstack((arc, rotated[j + 1:]))
    return np.vstack((rotated[1:j], arc[::-1]))


def run_traces(prefixes, sheets=True):
    import trace as edge_trace

    spec = json.loads(SPEC.read_text())
    done = json.loads(TRACES.read_text()) if TRACES.exists() else {}
    for name, entry in spec.items():
        if name.startswith("_") or (prefixes and not any(name.startswith(p) for p in prefixes)):
            continue
        cam = Camera(entry["camera"])
        closed = entry.get("closed", False)
        if "contour" in entry:
            c = entry["contour"]
            points = iso_contour(cam.photo, c["rect"], c["level"], c["seed"], c.get("sigma", 1.5), c.get("channel"),
                                 c.get("bright", False), c.get("close", 0))
            points = edge_trace.smooth(points, spacing=4.0, smoothing=c.get("smoothing", 0.8), closed=True)
            closed, quality = True, 1.0
        else:
            options = {k: entry[k] for k in ("mode", "corridor", "sigma", "snap", "smoothing", "refine", "gamma") if k in entry}
            points, quality = edge_trace.follow(cam.photo, entry["seeds"], closed=closed,
                                                waypoints=closed or entry.get("waypoints", False), **options)
        if "reviewedArc" in entry:
            points = insert_reviewed_arc(points, entry["reviewedArc"])
        done[name] = {"feature": entry.get("feature", name.split(".")[0]), "camera": entry["camera"],
                      "side": entry.get("side", "R"), "closed": closed, "points": np.round(points, 2).tolist()}
        print(f"{name}: {len(points)} points, strength {quality:.2f}")
        if sheets:
            lo, hi = points.min(0) - 80, points.max(0) + 80
            scale = min(1.5, 1500 / (hi[0] - lo[0]), 1100 / (hi[1] - lo[1]))
            grid = 100 if scale > 0.8 else 250 if scale > 0.3 else 500
            image = refview.crop(cam.photo, [*lo, *hi], scale, grid=grid, curves=[(points, (0, 255, 0), 1)],
                                 marks=[(s, (255, 60, 60), "") for s in entry.get("seeds", [])])
            folder = OUT / "traces"
            folder.mkdir(parents=True, exist_ok=True)
            image.convert("RGB").save(folder / f"{name}.jpg", quality=92)
    TRACES.parent.mkdir(parents=True, exist_ok=True)
    TRACES.write_text(json.dumps(done, separators=(",", ":")) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace")
    t.add_argument("prefixes", nargs="*")
    t.add_argument("--no-sheets", action="store_true")
    c = sub.add_parser("crop")
    c.add_argument("view")
    c.add_argument("rect", type=int, nargs=4)
    c.add_argument("--grid", type=int, default=200)
    c.add_argument("--width", type=int, default=1800)
    c.add_argument("--gamma", type=float, default=1.0)
    c.add_argument("--features", action="store_true")
    c.add_argument("--from", dest="source", help="features.json to draw instead of the dump's")
    c.add_argument("--only", default="", help="comma-separated feature name prefixes")
    c.add_argument("--line", type=int, default=2)
    c.add_argument("--out", default="")
    sub.add_parser("views")
    args = cli.parse_args()
    if args.cmd == "views":
        for name, record in REGISTRY["cameras"].items():
            print(name, record["photo"], record["native"])
        return
    if args.cmd == "trace":
        run_traces(args.prefixes, not args.no_sheets)
        return
    feats = load_features(args.source) if args.features else None
    image, rect, scale = crop(args.view, args.rect, args.width, args.grid, args.gamma, feats,
                              [o for o in args.only.split(",") if o], args.line)
    name = args.out or f"{args.view}_{rect[0]}_{rect[1]}"
    path = OUT / "photo" / f"{name}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=93)
    print(path, image.size, "rect", rect, f"scale {scale:.3f}")


if __name__ == "__main__":
    main()
