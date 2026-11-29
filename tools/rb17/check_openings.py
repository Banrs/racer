"""Compare visible mesh openings with the photographed rims, using fixed cameras.

Cast rays through the complete JS assembly. A wall sticking through the paint
or a skin covering the lens is therefore visible in the comparison.
"""

import argparse
import json
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from PIL import ImageDraw
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from skimage.measure import find_contours

from photo import camera_of, crop
from render import load_dump

HERE = Path(__file__).resolve().parent


def compare(dump, out, features):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    load_dump(dump, scene)
    deps = bpy.context.evaluated_depsgraph_get()
    traces = json.loads((HERE / "out" / "traces.json").read_text())
    marks = json.loads((HERE / "front-landmarks.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    for feature in features:
        if feature in ("lamp.001", "lamp.005"):
            overhead = feature.endswith("005")
            cam, _ = camera_of("plan" if overhead else "front")
            axis, a, b = np.array(marks["lampPlan005" if overhead else "lampFront001"]["points"]).T
            sample = np.arange(axis[0], axis[-1] + 1, 2)
            one = np.column_stack((sample, PchipInterpolator(axis, a)(sample)))
            two = np.column_stack((sample, PchipInterpolator(axis, b)(sample)))
            points = np.vstack((one, two[::-1]))
            if overhead:
                points = points[:, ::-1]
        else:
            trace = traces[feature]
            cam, _ = camera_of(trace["camera"])
            points = np.array(trace["points"])
        padding = max(95, int(np.ptp(points, axis=0).max() * 0.065))
        near = np.maximum(0, np.floor(points.min(0) - padding)).astype(int)
        far = np.minimum(cam.size, np.ceil(points.max(0) + padding)).astype(int)
        # Compare in source pixels. The sampling pitch is reported alongside
        # each result; it does not change either projection.
        pitch = max(2, int(np.ceil((far - near).max() / 1000)))
        x, y = np.meshgrid(np.arange(near[0], far[0], pitch), np.arange(near[1], far[1], pitch))
        rays = cam.ray(np.column_stack((x.ravel(), y.ravel())))
        origin = Vector(cam.C)
        nonpaint = np.zeros(len(rays), bool)
        for i, ray in enumerate(rays):
            hit, _, _, face, obj, _ = scene.ray_cast(deps, origin, Vector(ray))
            nonpaint[i] = not hit or obj.material_slots[obj.data.polygons[face].material_index].name != "PAINT"
        regions, _ = ndimage.label(nonpaint.reshape(x.shape))
        # Find the component on the inside of the source outline, independent
        # of the model. A lens is thin, so its centroid can fall outside it.
        from PIL import Image
        mask = Image.new("L", x.shape[::-1])
        ImageDraw.Draw(mask).polygon([tuple(p) for p in (points - near) / pitch], fill=1)
        votes = regions[np.asarray(mask, bool) & (regions > 0)]
        if not len(votes):
            raise ValueError(f"{feature}: no visible opening inside the photo trace")
        component = ndimage.binary_fill_holes(regions == np.bincount(votes).argmax())
        boundary = max(find_contours(component.astype(float), 0.5), key=len)[:, ::-1] * pitch + near
        ref_to_mesh = cKDTree(boundary).query(points)[0]
        mesh_to_ref = cKDTree(points).query(boundary)[0]
        closed = np.linalg.norm(boundary[0] - boundary[-1]) < pitch
        if closed:
            print(f"{feature}: pitch {pitch} native px; two-way 95th "
                  f"{np.percentile(ref_to_mesh,95):.1f}/{np.percentile(mesh_to_ref,95):.1f} px; "
                  f"max {max(ref_to_mesh.max(), mesh_to_ref.max()):.1f} px")
        else:
            print(f"{feature}: visible component meets image boundary; incomplete outline at {pitch} px pitch")
        image, _, scale = crop(cam.name, [*near, *far], 900, 0)
        draw = ImageDraw.Draw(image)
        for path, colour in ((points, (255, 140, 45)), (boundary, (10, 231, 239))):
            uv = [tuple(p) for p in (path - near) * scale]
            draw.line(uv, fill=colour, width=2)
        image.save(out / f"{feature}.jpg", quality=94)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dump", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("features", nargs="+")
    args = cli.parse_args()
    compare(args.dump, args.out, args.features)
