"""Rails: feature lines of the body as 3D curves, measured in two calibrated photographs.

A rail starts as a rough 3D polyline (from the earlier model). Its projection steers an
edge trace in each photograph, and the two traces are intersected station by station.
"""

import json

import numpy as np
from scipy.interpolate import make_lsq_spline

from common import LINES
import trace
from cameras import Camera


def trace_near(cam, points, mode="edge", corridor=40, snap=25, step=160, **options):
    """Trace the photo feature nearest the projection of a rough 3D polyline."""
    px, _ = cam.project(np.asarray(points, float))
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(px, axis=0), axis=1))]
    seeds = np.column_stack([np.interp(np.arange(0, length[-1] + step, step).clip(max=length[-1]), length, px[:, k]) for k in range(2)])
    seeds = seeds[np.r_[True, np.linalg.norm(np.diff(seeds, axis=0), axis=1) > 1]]
    return trace.follow(cam.photo, seeds, mode=mode, corridor=corridor, snap=snap, **options)


def from_plan_and_side(plan, plan_px, side, side_px, stations, y_sign=-1.0, guess_z=0.6):
    """Intersect a plan trace and a side trace: (len(stations), 3) points at the given X."""
    z = np.full(len(stations), guess_z)
    y = np.zeros(len(stations))
    for _ in range(6):
        # Plan rays meet the horizontal planes at the present heights.
        zs = np.interp(np.linspace(0, 1, len(plan_px)), np.linspace(0, 1, len(z)), z)
        ground = plan.on_plane(plan_px, 2, zs)
        order = np.argsort(ground[:, 0])
        y = np.interp(stations, ground[order, 0], ground[order, 1])
        ys = np.interp(np.linspace(0, 1, len(side_px)), np.linspace(0, 1, len(y)), y)
        wall = side.on_plane(side_px, 1, ys)
        order = np.argsort(wall[:, 0])
        z = np.interp(stations, wall[order, 0], wall[order, 2])
    return np.column_stack((stations, y, z))


def smooth_rail(points, interior_knots, weights=None):
    """Least-squares cubic through rail points, parameterised by X."""
    p = np.asarray(points, float)
    x = p[:, 0]
    t = np.r_[[x[0]] * 4, interior_knots, [x[-1]] * 4]
    return make_lsq_spline(x, p[:, 1:], t, k=3, w=weights)


def store(name, record):
    LINES.mkdir(exist_ok=True)
    path = LINES / "traces.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = record
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def stored(name):
    return json.loads((LINES / "traces.json").read_text())[name]
