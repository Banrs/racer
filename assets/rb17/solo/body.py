"""Trim and tessellate the body slabs into the painted skin.

Each skin is a smooth slab (slabs/*.json) cut by outlines measured in the publisher
photographs (lines/traces.json). An outline is projected through its calibrated camera
onto the slab, so openings sit where the photograph shows them.
"""

import json
from pathlib import Path

import numpy as np

from skin import photo
from skin.bspline import Slab
from skin.tess import Mesh, Trimmed, rolled

HERE = Path(__file__).resolve().parent
TRACES = json.loads((HERE / "lines" / "traces.json").read_text())


def slab(name):
    return Slab.from_dict(name, json.loads((HERE / "slabs" / f"{name}.json").read_text()))


def camera(name):
    import sys

    sys.path.insert(0, str(HERE / "tools"))
    from cameras import Camera

    return Camera(name)


def trace(name):
    record = TRACES[name]
    return camera(record["camera"]), np.asarray(record["points"], float)


def densify(points, spacing=6.0):
    """Resample a pixel polyline so its projection follows the surface closely."""
    p = np.asarray(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(2, int(s[-1] / spacing) + 1))
    return np.column_stack([np.interp(t, s, p[:, k]) for k in range(2)])


def on_slab(surface, name, reverse=False, **window):
    """A stored photo trace as a (u, v) polyline on the slab."""
    cam, pixels = trace(name)
    uv, residual = photo.to_uv(surface, cam, densify(pixels), **window)
    return uv[::-1] if reverse else uv


def rear_clam(edge=0.014):
    s = slab("rear-clam")
    u0, u1, v0, v1 = s.domain
    v_brow = s.marks["vBrow"]
    flank = {"v_range": (v_brow, v1)}
    lead = on_slab(s, "rc.wall.lead.side", **flank)
    foot = on_slab(s, "rc.wall.foot.side", **flank)
    arch_front = on_slab(s, "rc.arch.front.side", **flank)
    arch_rear = on_slab(s, "rc.arch.side", **flank)
    tail_foot = on_slab(s, "rc.tail.foot.side", **flank)
    below = v1 + 0.05
    void = np.vstack((
        [[u0 - 0.05, v_brow], [lead[0, 0], v_brow]],
        lead, foot, arch_front, arch_rear, tail_foot,
        [[u1 + 0.05, tail_foot[-1, 1]], [u1 + 0.05, below], [u0 - 0.05, below]],
    ))
    us = np.linspace(u0, u1, int((u1 - u0) / 0.035) + 1)
    vs = np.unique(np.r_[np.linspace(v0, v_brow, 19), np.linspace(v_brow, v1, 17)])
    skin = Trimmed(s, us, vs, flip=True, tag="paint")
    skin.cut("lower", void)
    return skin.build(edge=edge, lips={"lower": rolled(0.003, 0.018)})


def left_side():
    return [("Rear clamshell", rear_clam())]
