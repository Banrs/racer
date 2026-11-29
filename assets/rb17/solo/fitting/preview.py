"""Render slabs through calibrated cameras: clay, zebra and outline-on-photo sheets.

usage: preview.py OUT view[:x0,y0,x1,y1[:scale]] ... --slabs name[,name...] [--zebra N]
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from common import dense, load, preview_scene, WORK
import passes
import refview
from cameras import Camera

FLIPPED = {"rear-clam", "front-clam", "mid"}  # left-side slabs whose Su x Sv points inward


def render(out, names, views, stripes, mirror=False, skins=False):
    parts = []
    if skins:
        import skins

        for name, mesh in skins.left_side():
            parts.append((name, mesh, None, None))
            print(name, "triangles", mesh.triangles)
        names = []
    for name in names:
        slab = load(name)
        p, quads, n = dense(slab, flip=name in FLIPPED)
        parts.append((name, p, quads, n))
        if mirror:
            parts.append((name + " R", p * [1, -1, 1], quads[:, ::-1], n * [1, -1, 1]))
    scene = preview_scene([p for p in parts if p[2] is not None])
    if skins:
        import bpy
        from skin.blender import mesh_object

        blank = bpy.data.materials.new("preview")
        for name, mesh, _, _ in parts:
            mesh_object(name, mesh, {tag: blank for tag in set(mesh.tags)})
    passes.SCRATCH = str(WORK)
    out.mkdir(parents=True, exist_ok=True)
    for spec in views:
        bits = spec.split(":")
        cam = Camera(bits[0])
        rect = [int(v) for v in bits[1].split(",")] if len(bits) > 1 and bits[1] else [0, 0, *cam.size]
        scale = float(bits[2]) if len(bits) > 2 else min(1.0, 1240 / (rect[2] - rect[0]))
        result = passes.render(scene, cam, rect, scale)
        tag = f"{bits[0]}_{rect[0]}_{rect[1]}"
        photo = np.asarray(refview.crop(cam.photo, rect, scale)).copy()
        clay = (passes.shade(result) * 255).astype(np.uint8)
        zebra = (passes.zebra(result, cam, stripes) * 255).astype(np.uint8)
        edge = passes.outlines(result, depth_step=0.02, normal_step=0.6)
        overlay = photo.copy()
        overlay[edge] = (255, 40, 40)
        Image.fromarray(overlay).save(out / f"{tag}_overlay.png")
        Image.fromarray(np.hstack((overlay, np.repeat(clay[..., None], 3, axis=2)))).save(out / f"{tag}_pair.png")
        Image.fromarray(clay).save(out / f"{tag}_clay.png")
        Image.fromarray(zebra).save(out / f"{tag}_zebra.png")
        print(tag, photo.shape)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("views", nargs="+")
    cli.add_argument("--slabs", default="")
    cli.add_argument("--skins", action="store_true", help="render the trimmed skins of body.py")
    cli.add_argument("--zebra", type=float, default=24.0)
    cli.add_argument("--mirror", action="store_true")
    args = cli.parse_args()
    render(args.out, [n for n in args.slabs.split(",") if n], args.views, args.zebra, args.mirror, args.skins)
