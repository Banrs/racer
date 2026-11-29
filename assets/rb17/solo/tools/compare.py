"""Compare a built car with the publisher photographs: outline on photo, clay and zebra.

usage: compare.py MODEL.blend OUT.png view:x0,y0,x1,y1:scale [...] [--zebra N]
Each view becomes one row: model outlines drawn on the native photo window, the clay
shading and the zebra stripes at the same pixel pitch.
"""

import argparse
import sys
from pathlib import Path

import bpy
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import passes
import refview
from cameras import Camera


def rows(model, views, stripes, hide=()):
    bpy.ops.wm.open_mainfile(filepath=str(model), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    for obj in scene.objects:
        if any(word in obj.name for word in hide):
            obj.hide_render = True
    out = []
    for spec in views:
        name, rect, scale = spec.split(":")
        rect = [int(v) for v in rect.split(",")]
        cam = Camera(name)
        result = passes.render(scene, cam, rect, float(scale))
        photo = np.asarray(refview.crop(cam.photo, rect, float(scale))).copy()
        photo[passes.outlines(result, depth_step=0.02, normal_step=0.6)] = (255, 40, 40)
        clay = np.repeat((passes.shade(result) * 255).astype(np.uint8)[..., None], 3, axis=2)
        zebra = np.repeat((passes.zebra(result, cam, stripes) * 255).astype(np.uint8)[..., None], 3, axis=2)
        out.append(np.hstack((photo, clay, zebra)))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("views", nargs="+")
    cli.add_argument("--zebra", type=float, default=16.0)
    cli.add_argument("--hide", default="")
    cli.add_argument("--width", type=int, default=0, help="resize the sheet to this width")
    args = cli.parse_args()
    passes.SCRATCH = str(args.output.parent)
    images = rows(args.model, args.views, args.zebra, [w for w in args.hide.split(",") if w])
    width = max(im.shape[1] for im in images)
    sheet = np.vstack([np.pad(im, ((0, 6), (0, width - im.shape[1]), (0, 0))) for im in images])
    image = Image.fromarray(sheet)
    if args.width:
        image = image.resize((args.width, round(image.size[1] * args.width / image.size[0])), Image.LANCZOS)
    image.save(args.output)
    print(image.size)
