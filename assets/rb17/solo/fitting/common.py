"""Shared helpers for the slab authoring scripts (they need the photo library and the prior)."""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))

from skin.bspline import Slab  # noqa: E402

SLABS = HERE / "slabs"
LINES = HERE / "lines"
WORK = Path(os.environ.get("RB17_WORK", HERE / "build" / "fitting"))
PRIOR = Path(os.environ.get("RB17_PRIOR", WORK / "prior" / "r57.npz"))


def save(slab, note=""):
    record = slab.to_dict()
    if note:
        record["note"] = note
    SLABS.mkdir(exist_ok=True)
    (SLABS / f"{slab.name}.json").write_text(json.dumps(record, separators=(",", ":")) + "\n")


def load(name):
    return Slab.from_dict(name, json.loads((SLABS / f"{name}.json").read_text()))


def dense(slab, nu=140, nv=110, flip=False):
    """Untrimmed preview mesh of a slab as (vertices, quads, normals)."""
    u0, u1, v0, v1 = slab.domain
    us = np.unique(np.r_[np.linspace(u0, u1, nu), slab.u_breaks])
    vs = np.unique(np.r_[np.linspace(v0, v1, nv), slab.v_breaks])
    U, V = np.meshgrid(us, vs, indexing="ij")
    p, n, _, _ = slab.frame(U.ravel(), V.ravel())
    a, b = len(us), len(vs)
    index = np.arange(a * b).reshape(a, b)
    quads = np.stack((index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]), -1).reshape(-1, 4)
    if flip:
        quads = quads[:, ::-1]
        n = -n
    return p, quads, n


def preview_scene(parts):
    """Fresh Blender scene holding preview meshes. parts: list of (name, vertices, quads, normals)."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    for name, p, quads, n in parts:
        data = bpy.data.meshes.new(name)
        data.from_pydata(p.tolist(), [], quads.tolist())
        data.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
        data.update()
        if n is not None:
            data.normals_split_custom_set_from_vertices(n.tolist())
        scene.collection.objects.link(bpy.data.objects.new(name, data))
    return scene
