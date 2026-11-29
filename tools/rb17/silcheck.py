"""Outline of the model against the outline in a photograph, in millimetres.

usage: python tools/rb17/silcheck.py VIEW [--rect X0 Y0 X1 Y1] [--scale 0.5] [--reach 25] [--objects forebody]
                                          [--dump DIR] [--glb FILE] [--bins 0.1] [--save NAME]

Renders the model's mask through a calibrated camera, walks its outer outline and, at every outline pixel, looks
along the outline's normal for the photograph's own edge (strongest luminance step within --reach millimetres).
Reports the offset in millimetres at the object's distance: positive = the photograph's outline lies outside the
model's (the model is too small there). The table is binned along the car; worst cases are listed first, because
a mean hides a creeping drift. An overlay (model outline magenta, photograph's edge green) is written for checking
that the edge found is the right one. Meant for the near-orthographic photographs (side, front, plan).
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

import bpy
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render  # noqa: E402
from render import passes, refview  # noqa: E402

OUT = HERE / "out"


def outline_samples(mask, keep, step=3):
    """Pixels on the outer boundary of `mask` that belong to `keep`, with the outward normal of the mask there."""
    soft = ndimage.gaussian_filter(mask.astype(np.float32), 2.0)
    gy, gx = np.gradient(soft)
    rim = mask & ~ndimage.binary_erosion(mask) & keep
    # Only the outer outline: the pixel just outside must be background.
    ys, xs = np.nonzero(rim)
    n = np.stack([-gx[ys, xs], -gy[ys, xs]], axis=1)
    length = np.linalg.norm(n, axis=1)
    ok = length > 1e-4
    ys, xs, n = ys[ok], xs[ok], n[ok] / length[ok, None]
    oy = np.clip(np.rint(ys + 2.5 * n[:, 1]).astype(int), 0, mask.shape[0] - 1)
    ox = np.clip(np.rint(xs + 2.5 * n[:, 0]).astype(int), 0, mask.shape[1] - 1)
    outside = ~mask[oy, ox]
    sel = np.flatnonzero(outside)[::step]
    return xs[sel], ys[sel], n[sel]


def photo_edge(lum, xs, ys, normals, reach_px):
    """Offset along each normal to the strongest luminance step of the photograph (sub-pixel), and its strength."""
    gy = ndimage.gaussian_filter(lum, 1.6, order=(1, 0))
    gx = ndimage.gaussian_filter(lum, 1.6, order=(0, 1))
    t = np.arange(-reach_px, reach_px + 0.01, 0.5)
    px = xs[:, None] + t[None, :] * normals[:, 0:1]
    py = ys[:, None] + t[None, :] * normals[:, 1:2]
    # Step along the normal: directional derivative.
    d = (ndimage.map_coordinates(gx, [py, px], order=1, mode="nearest") * normals[:, 0:1]
         + ndimage.map_coordinates(gy, [py, px], order=1, mode="nearest") * normals[:, 1:2])
    mag = np.abs(d)
    k = mag.argmax(axis=1)
    rows = np.arange(len(k))
    k0, k1 = np.clip(k - 1, 0, len(t) - 1), np.clip(k + 1, 0, len(t) - 1)
    a, b, c = mag[rows, k0], mag[rows, k], mag[rows, k1]
    den = a - 2 * b + c
    shift = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / np.where(np.abs(den) > 1e-9, den, 1), 0.0)
    off = t[k] + np.clip(shift, -1, 1) * 0.5
    edge_hit = (k == 0) | (k == len(t) - 1)
    return off, b, edge_hit


def backdrop_edge(lum, xs, ys, normals, reach_px, noise=None):
    """Offset along each normal to where the photograph first leaves the backdrop, walking in from outside.

    The studio backdrop is smooth, so the outline is the first sustained departure from its level, however faint;
    the strongest step nearby is often something on the body (a lamp, a shadow line) and not the outline at all."""
    smooth = ndimage.gaussian_filter(lum, 1.2)
    if noise is None:
        noise = 1.4826 * np.median(np.abs(lum - ndimage.gaussian_filter(lum, 3.0)))
    t = np.arange(reach_px, -reach_px - 0.01, -0.5)       # outside first
    px = xs[:, None] + t[None, :] * normals[:, 0:1]
    py = ys[:, None] + t[None, :] * normals[:, 1:2]
    prof = ndimage.map_coordinates(smooth, [py, px], order=1, mode="nearest")
    lead = max(6, int(len(t) * 0.12))
    back = np.median(prof[:, :lead], axis=1)
    # A slow gradient of the backdrop is allowed for with a straight-line fit of the leading stretch.
    slope = (np.median(prof[:, lead // 2:lead], axis=1) - np.median(prof[:, :lead // 2], axis=1)) / (lead / 2)
    trend = back[:, None] + slope[:, None] * (np.arange(len(t))[None, :] - lead / 2)
    dev = np.abs(prof - trend)
    thr = np.maximum(4.0 * noise, 6.0)
    off = np.full(len(xs), np.nan)
    strength = np.zeros(len(xs))
    run = 4
    for i in range(len(xs)):
        above = dev[i] > thr
        n = len(above) - run + 1
        hits = np.flatnonzero(above[:n] & above[1:n + 1] & above[2:n + 2] & above[3:n + 3])
        hits = hits[hits >= lead]
        if not len(hits):
            continue
        k = hits[0]
        # The body's own level: the largest departure over the next few pixels (a sharpening halo just outside the
        # edge has the opposite sign and is small, so it does not count).
        ahead = slice(k, min(len(t), k + 20))
        d = prof[i, ahead] - trend[i, ahead]
        inside = d[np.argmax(np.abs(d))]
        half = 0.5 * inside
        lo = max(lead, k - 8)
        seg = (prof[i, lo:k + 20] - trend[i, lo:k + 20]) - half
        cross = np.flatnonzero((np.sign(seg[:-1]) != np.sign(seg[1:])) & (np.sign(seg[1:]) == np.sign(inside)))
        if len(cross):
            j = cross[0]
            f = seg[j] / (seg[j] - seg[j + 1])
            off[i] = t[lo + j] + f * (t[lo + j + 1] - t[lo + j])
        else:
            off[i] = t[k]
        strength[i] = abs(inside)
    return off, strength, np.isnan(off)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("view")
    cli.add_argument("--mode", default="backdrop", choices=["backdrop", "step"],
                     help="backdrop: first departure from the studio backdrop; step: strongest luminance step")
    cli.add_argument("--rect", type=int, nargs=4)
    cli.add_argument("--scale", type=float, default=0.5)
    cli.add_argument("--reach", type=float, default=25.0, help="search distance either side, millimetres")
    cli.add_argument("--objects", default="forebody", help="comma-separated object name prefixes whose outline is measured")
    cli.add_argument("--dump", type=Path, default=HERE / "out" / "dump")
    cli.add_argument("--glb", type=Path)
    cli.add_argument("--bins", type=float, default=0.1, help="bin length along the car in metres")
    cli.add_argument("--axis", default="s", choices=["s", "w", "h"], help="car axis the table is binned along")
    cli.add_argument("--min-strength", type=float, default=4.0)
    cli.add_argument("--only-above", type=float, help="only outline points higher than this (metres), e.g. the upper profile")
    cli.add_argument("--save", default="")
    args = cli.parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    if args.glb:
        render.load_glb(args.glb, scene, render.CAMERA_SCALE)
    else:
        render.load_dump(args.dump, scene)
    cam, rect = render.view_camera(args.view)
    if args.rect:
        rect = list(args.rect)
    geo = passes.render(scene, cam, rect, args.scale)
    mask = geo["hit"]
    names = geo["names"]
    wanted = [o for o in args.objects.split(",") if o]
    keep_ids = [i for i, n in names.items() if args.glb or any(n.startswith(o) for o in wanted)]
    keep = np.isin(geo["index"], keep_ids)
    xs, ys, normals = outline_samples(mask, keep)
    photo = refview.crop(cam.photo, rect, 1.0).resize((mask.shape[1], mask.shape[0]), Image.LANCZOS)
    rgb = np.asarray(photo).astype(np.float32)
    lum = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    P = geo["P"][ys, xs].astype(np.float64)
    depth = -((P - cam.C) @ cam.R)[:, 2]
    mm_per_px = 1000.0 * depth / (cam.f * args.scale)
    reach_px = args.reach / np.median(mm_per_px)
    finder = backdrop_edge if args.mode == "backdrop" else photo_edge
    off_px, strength, clipped = finder(lum, xs.astype(float), ys.astype(float), normals, reach_px)
    off_px = np.where(clipped, 0.0, off_px)
    off_mm = off_px * mm_per_px
    good = (strength >= args.min_strength) & ~clipped
    if args.only_above is not None:
        good &= P[:, 2] > args.only_above
    axis = "swh".index(args.axis)
    coord = P[:, axis]
    print(f"{args.view}: {len(xs)} outline samples of {wanted}, {good.sum()} with a clear edge in the photograph, "
          f"{np.median(mm_per_px):.2f} mm per pixel at scale {args.scale}")
    if good.sum() < 10:
        return
    lo, hi = np.floor(coord[good].min() / args.bins) * args.bins, np.ceil(coord[good].max() / args.bins) * args.bins
    print(f"  {args.axis} from     to      n   mean   min    max   (mm; + = photograph outside the model)")
    rows = []
    for a in np.arange(lo, hi - 1e-9, args.bins):
        sel = good & (coord >= a) & (coord < a + args.bins)
        if sel.sum() < 4:
            continue
        v = off_mm[sel]
        rows.append((a, a + args.bins, int(sel.sum()), v.mean(), v.min(), v.max()))
        print(f"  {a:6.2f} {a + args.bins:6.2f} {sel.sum():5d} {v.mean():+6.1f} {v.min():+6.1f} {v.max():+6.1f}")
    v = off_mm[good]
    worst = np.argsort(-np.abs(v))[:5]
    pg = P[good]
    print(f"  overall: mean {v.mean():+.1f} mm, worst {v[np.argmax(np.abs(v))]:+.1f} mm, 95 % within {np.percentile(np.abs(v), 95):.1f} mm")
    print("  worst at " + "; ".join(f"s {pg[k, 0]:.2f} w {pg[k, 1]:.2f} h {pg[k, 2]:.2f}: {v[k]:+.1f}" for k in worst))

    over = np.asarray(photo).copy()
    ex = np.clip(np.rint(xs + off_px * normals[:, 0]).astype(int), 0, mask.shape[1] - 1)
    ey = np.clip(np.rint(ys + off_px * normals[:, 1]).astype(int), 0, mask.shape[0] - 1)
    for dy in (0, 1):
        for dx in (0, 1):
            over[np.clip(ys + dy, 0, mask.shape[0] - 1), np.clip(xs + dx, 0, mask.shape[1] - 1)] = (255, 40, 200)
            over[np.clip(ey[good] + dy, 0, mask.shape[0] - 1), np.clip(ex[good] + dx, 0, mask.shape[1] - 1)] = (60, 255, 90)
    name = args.save or f"{args.view}_{'r57' if args.glb else 'gen'}"
    folder = OUT / "sil"
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(over).save(folder / f"{name}.jpg", quality=92)
    # The photograph's edge as rays, for the surface fit: native pixels and the model point they were matched from.
    native = np.stack([rect[0] + (xs + off_px * normals[:, 0]) / args.scale, rect[1] + (ys + off_px * normals[:, 1]) / args.scale], axis=1)
    (folder / f"{name}.json").write_text(json.dumps({
        "view": args.view, "camera": cam.name, "pixels": np.round(native[good], 2).tolist(),
        "model": np.round(P[good], 4).tolist(), "offset_mm": np.round(off_mm[good], 2).tolist(),
    }))
    print(f"  overlay {folder / (name + '.jpg')}")


if __name__ == "__main__":
    main()
