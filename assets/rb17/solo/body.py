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
from skin.tess import Mesh, Trimmed, roll_band, rolled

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


def slot(surface, centre_uv, axis, length, width, n=20):
    """A rounded slot in (u, v) around a surface point, its long side along a world axis."""
    c = np.asarray(centre_uv, float)
    p, normal, su, sv = surface.frame(c[:1], c[1:])
    a = np.asarray(axis, float) - np.dot(axis, normal[0]) * normal[0]
    a /= np.linalg.norm(a)
    b = np.cross(normal[0], a)
    r = width / 2
    half = length / 2 - r
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    ring = np.vstack((
        np.column_stack((half + r * np.cos(t), r * np.sin(t))),
        np.column_stack((-half - r * np.cos(t), -r * np.sin(t))),
    ))
    offsets = ring[:, :1] * a + ring[:, 1:] * b
    duv = np.linalg.lstsq(np.column_stack((su[0], sv[0])), offsets.T, rcond=None)[0].T
    return c + duv


def polyline_at(points, key, values):
    """Interpolate a polyline's other coordinate at values of a monotonic key column."""
    p = np.asarray(points, float)
    order = np.argsort(p[:, key])
    return np.interp(values, p[order, key], p[order, 1 - key])


# Opening of the crown vent under its lid, by station along the lid's corner arc.
REAR_VENT_DEPTH = [(1.44, 0.0), (1.50, 0.008), (1.56, 0.030), (1.63, 0.045), (1.67, 0.040),
                   (1.72, 0.006), (2.0, 0.003), (2.13, 0.0)]
REAR_GILLS_RUQ = [(4022, 3078), (4000, 3167), (3933, 3300), (3856, 3456), (3744, 3633)]


def rear_clam(edge=0.014):
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial import cKDTree

    from skin.offset import Displaced

    s = slab("rear-clam")
    u0, u1, v0, v1 = s.domain
    v_brow = s.marks["vBrow"]
    front, tail = 0.32, 2.13
    flank = {"v_range": (v_brow, v1)}
    top = {"v_range": (v0, v_brow)}

    # The lid line: the brow, then the edge of the crown vent as seen from above.
    seen = on_slab(s, "rc.lid.plan", v_range=(v0, v_brow))
    seen = seen[(seen[:, 0] > 1.30) & (seen[:, 0] < 2.02)]
    lid_u = np.linspace(front - 0.05, tail + 0.05, 400)
    lid_v = np.minimum(v_brow, polyline_at(seen, 0, lid_u))
    lid_v[lid_u < 1.36] = v_brow
    kernel = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
    lid_v = np.convolve(np.pad(lid_v, 12, mode="edge"), kernel / kernel.sum(), mode="valid")
    lid = np.column_stack((lid_u, lid_v))
    upper_region = np.vstack((lid, [[tail + 0.05, v0 - 0.05], [front - 0.05, v0 - 0.05]]))

    # Depth of the vent step below the lid: by station, fading outboard of the lid line.
    depth_at = PchipInterpolator(*np.array(REAR_VENT_DEPTH).T, extrapolate=False)

    def depth(u, v, p):
        t = np.clip((v - np.interp(u, lid_u, lid_v)) / 0.14, 0.0, 1.0)
        return np.nan_to_num(depth_at(u)) * (1.0 - t * t * (3.0 - 2.0 * t))

    # The suspension bay is a plain cutout: a thin rolled edge and a short return inside.
    bay = on_slab(s, "rc.bay.plan", **top)
    bay_band, bay_ring = roll_band(s, bay, lambda xyz: np.full(len(xyz), 0.004), flip=True,
                                   wall_depth=0.022, steps=3, spacing=0.014)
    lower_surface = Displaced(s, depth)
    lower_surface.sign = -1.0  # the oriented (outward) normal is -Su x Sv on the left side

    us = np.linspace(u0, u1, int((u1 - u0) / 0.035) + 1)
    vs = np.unique(np.r_[np.linspace(v0, v_brow, 19), np.linspace(v_brow, v1, 17)])

    upper = Trimmed(s, us, vs, flip=True, tag="paint")
    upper.keep("upper", upper_region).window(front, tail, v0, v1)
    upper.name_edge("lid", lid[lid[:, 0] >= 1.46])
    upper.cut("bay", bay_ring, fixed=True)
    cam = camera("rbat_rear_uq")
    gills, _ = photo.to_uv(s, cam, np.asarray(REAR_GILLS_RUQ, float), **top)
    hem = 0.004
    turn = np.radians([30, 60, 90, 120, 150])
    lips = {"lid": {"rows": [(hem * np.sin(a), hem * (1 - np.cos(a)), "paint") for a in turn]
                    + [(-0.012, 2 * hem, "carbon")]},
            "v0": rolled(0.002, 0.012), "u0": rolled(0.002, 0.008)}
    for k, centre in enumerate(gills):
        upper.cut(f"gill{k}", slot(s, centre, (0.0, 1.0, 0.0), 0.036, 0.015))
        lips[f"gill{k}"] = rolled(0.002, 0.010, steps=2)
    mesh = upper.build(edge=edge, lips=lips)
    mesh.add(bay_band)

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
    # The lower skin runs a little way under the lid where the vent is open.
    tuck = lid.copy()
    tuck[:, 1] -= np.interp(tuck[:, 0], [1.44, 1.50, 1.56, 1.68, 1.74, 2.13], [0.0, 0.02, 0.05, 0.05, 0.012, 0.0])
    lower_region = np.vstack((tuck, [[tail + 0.05, v1 + 0.05], [front - 0.05, v1 + 0.05]]))
    lower = Trimmed(lower_surface, us, vs, flip=True, tag="paint")
    lower.keep("tuck", lower_region).window(front, tail, v0, v1)
    lower.cut("lower", void)
    mesh.add(lower.build(edge=edge, lips={"lower": rolled(0.003, 0.018)}))
    return mesh.weld()


def rear_clam_domain():
    """Where the rear clamshell slab is the real panel, as a polygon in (u, v).

    Outside it the slab is only a fair extension (under the sidepod brow, across the
    wheel opening) and must not be used as a target.
    """
    from shapely.geometry import Polygon

    s = slab("rear-clam")
    u0, u1, v0, v1 = s.domain
    v_brow = s.marks["vBrow"]
    flank = {"v_range": (v_brow, v1)}
    lead = on_slab(s, "rc.wall.lead.side", **flank)
    foot = on_slab(s, "rc.wall.foot.side", **flank)
    arch_front = on_slab(s, "rc.arch.front.side", **flank)
    arch_rear = on_slab(s, "rc.arch.side", **flank)
    tail_foot = on_slab(s, "rc.tail.foot.side", **flank)
    void = np.vstack((
        [[u0 - 0.05, v_brow], [lead[0, 0], v_brow]],
        lead, foot, arch_front, arch_rear, tail_foot,
        [[u1 + 0.05, tail_foot[-1, 1]], [u1 + 0.05, v1 + 0.05], [u0 - 0.05, v1 + 0.05]],
    ))
    whole = Polygon([(0.32, v0 - 0.01), (2.14, v0 - 0.01), (2.14, v1), (0.32, v1)])
    return s, whole.difference(Polygon(void).buffer(0))


def left_side():
    return [("Rear clamshell", rear_clam())]
