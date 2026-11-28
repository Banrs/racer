"""Geometry passes of the open Blender scene through a calibrated publisher camera.

Renders world normal, world position and object index at one sample per pixel
for a native-pixel window (or a scaled full frame), returning numpy arrays.
"""

from pathlib import Path
import tempfile

import bpy
import numpy as np
from mathutils import Matrix, Vector

from cameras import Camera

SCRATCH = None  # set to a directory to keep temporary EXR files off the system temp folder


def _camera_object(scene):
    obj = bpy.data.objects.get("Measurement camera")
    if obj is None:
        obj = bpy.data.objects.new(
            "Measurement camera", bpy.data.cameras.new("Measurement lens")
        )
        scene.collection.objects.link(obj)
    scene.camera = obj
    return obj


def aim(scene, cam, rect=None, scale=1.0):
    """Point the scene camera along a calibrated view. rect is [x0, y0, x1, y1] native."""
    if rect is None:
        rect = [0, 0, *cam.size]
    x, y, X, Y = rect
    w, h = X - x, Y - y
    obj = _camera_object(scene)
    world = Matrix(cam.R.tolist()).to_4x4()
    world.translation = Vector(cam.C.tolist())
    obj.matrix_world = world
    lens = obj.data
    lens.type = "PERSP"
    lens.sensor_fit = "HORIZONTAL"
    lens.sensor_width = 36.0
    lens.lens = cam.f * 36.0 / w
    lens.shift_x = (w / 2 - cam.c[0] + x) / w
    lens.shift_y = (cam.c[1] - y - h / 2) / w
    lens.clip_start = 0.05
    lens.clip_end = 400.0
    scene.render.resolution_x = max(4, round(w * scale))
    scene.render.resolution_y = max(4, round(h * scale))
    scene.render.resolution_percentage = 100
    return rect


def _read_exr(path):
    import OpenEXR

    out = {}
    with OpenEXR.File(str(path)) as exr:
        for part in exr.parts:
            for name, channel in part.channels.items():
                out[name] = np.asarray(channel.pixels)
    return out


def render(scene, cam, rect=None, scale=1.0, samples=1):
    """Return dict with N (h,w,3), P (h,w,3), index (h,w) int, hit (h,w) bool, names."""
    rect = aim(scene, cam, rect, scale)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 0
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 0.01 if samples == 1 else 1.0
    scene.render.film_transparent = True
    scene.render.use_persistent_data = True
    layer = scene.view_layers[0]
    layer.use_pass_normal = True
    layer.use_pass_position = True
    layer.use_pass_object_index = True
    names = {}
    for i, obj in enumerate(sorted(scene.objects, key=lambda o: o.name), 1):
        if obj.type == "MESH":
            obj.pass_index = i
            names[i] = obj.name
    scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.render.image_settings.color_depth = "32"
    with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
        path = Path(folder) / "passes.exr"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        raw = _read_exr(path)

    def find(suffix):
        for key, value in raw.items():
            if key.endswith(suffix):
                return value
        raise KeyError(f"{suffix} not in {sorted(raw)}")

    def vec(name):
        try:
            v = find(name)
            if v.ndim == 3:
                return v[..., :3]
        except KeyError:
            pass
        return np.stack([find(f"{name}.{c}") for c in "XYZ"], axis=-1)

    normal = vec("Normal")
    position = vec("Position")
    index = find("Object Index.X")
    index = np.rint(index).astype(np.int32)
    return {
        "N": normal.astype(np.float32),
        "P": position.astype(np.float32),
        "index": index,
        "hit": index > 0,
        "names": names,
        "rect": rect,
        "scale": scale,
    }


def zebra(passes, cam, stripes_per_radian=12.0, axis=(1.0, 0.0, 0.0)):
    """Reflection-line zebra: stripes of an infinitely distant light cage wrapped around `axis`.

    Returns a float image in [0, 1]; pixels off the model are 0.5.
    """
    N = passes["N"].astype(np.float64)
    P = passes["P"].astype(np.float64)
    view = P - cam.C
    view /= np.maximum(1e-9, np.linalg.norm(view, axis=-1, keepdims=True))
    R = view - 2.0 * (view * N).sum(-1, keepdims=True) * N
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    # Angle of the reflected ray around the cage axis.
    helper = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(a, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    angle = np.arctan2((R * e2).sum(-1), (R * e1).sum(-1))
    value = 0.5 + 0.5 * np.sign(np.sin(angle * stripes_per_radian))
    return np.where(passes["hit"], value, 0.5)


def shade(passes, light=(-0.35, -0.55, 0.76)):
    """Plain half-Lambert clay shading for form reading."""
    l = np.asarray(light, float)
    l /= np.linalg.norm(l)
    d = (passes["N"].astype(np.float64) * l).sum(-1)
    return np.where(passes["hit"], 0.12 + 0.88 * np.clip(0.5 + 0.5 * d, 0, 1) ** 1.6, 0.0)


def outlines(passes, depth_step=0.03, normal_step=0.55):
    """Silhouette, occlusion and crease lines from position and normal discontinuities."""
    hit = passes["hit"]
    P, N = passes["P"], passes["N"]
    edge = np.zeros(hit.shape, bool)
    for axis in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        a, b = tuple(a), tuple(b)
        differs = hit[a] != hit[b]
        both = hit[a] & hit[b]
        jump = np.linalg.norm(P[a] - P[b], axis=-1) > depth_step
        bend = (N[a] * N[b]).sum(-1) < normal_step
        e = differs | (both & (jump | bend))
        edge[a] |= e
        edge[b] |= e
    return edge
