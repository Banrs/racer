"""Map how far a built car's rear fender deck departs from its own low-order master.

usage: waviness.py MODEL.blend OUT.png
The deck is sampled from above on a 1 cm grid, a cubic B-spline height field with knots
about 12 x 9 cm apart is fitted to it with outlier rejection, and the difference is
drawn in plan at +-3 mm (blue low, red high). Lips, slots and openings show as saturated
lines; anything else that is not white is waviness.
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from master import Field

X_RANGE, Y_RANGE, STEP = (0.36, 2.12), (-1.03, -0.18), 0.01


def deck(model):
    bpy.ops.wm.open_mainfile(filepath=str(model), load_ui=False, use_scripts=False)
    obj = bpy.data.objects["Primary coachwork"]
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    paint = [p for p in mesh.polygons if p.material_index == 0]
    tree = BVHTree.FromPolygons([tuple(v.co) for v in mesh.vertices], [tuple(p.vertices) for p in paint])
    xs, ys = np.arange(*X_RANGE, STEP), np.arange(*Y_RANGE, STEP)
    z = np.full((len(xs), len(ys)), np.nan)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            hit, normal, _, _ = tree.ray_cast(Vector((x, y, 1.4)), Vector((0, 0, -1)))
            if hit is not None and normal.z > 0.6:
                z[i, j] = hit.z
    return xs, ys, z


if __name__ == "__main__":
    xs, ys, z = deck(sys.argv[1])
    ok = np.isfinite(z)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    field = Field(X_RANGE, Y_RANGE)
    residual, weight = field.fit(X[ok], Y[ok], z[ok], report=True)
    inlier = weight > 0.2
    print(f"samples {ok.sum()}, kept by the fit {inlier.mean():.2f}; deviation of kept samples: rms {1000 * np.sqrt((residual[inlier] ** 2).mean()):.2f} mm, "
          f"|dev| < 0.5 mm {np.mean(np.abs(residual) < 0.0005):.2f}, < 1 mm {np.mean(np.abs(residual) < 0.001):.2f}, < 2 mm {np.mean(np.abs(residual) < 0.002):.2f}")
    image = np.full(z.shape + (3,), 40, np.uint8)
    t = np.clip(residual / 0.003, -1, 1)
    colour = np.stack((255 * np.minimum(1, 1 + t), 255 * (1 - np.abs(t)), 255 * np.minimum(1, 1 - t)), -1)
    image[ok] = colour.astype(np.uint8)
    picture = Image.fromarray(image.transpose(1, 0, 2)[::-1])  # X to the right, outboard at the bottom
    picture = picture.resize((picture.size[0] * 7, picture.size[1] * 7), Image.NEAREST)
    picture.save(sys.argv[2])
    print(picture.size)
