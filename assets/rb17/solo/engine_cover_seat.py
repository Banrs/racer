"""Fair the transverse body sections across the carbon engine cover's outer edge."""

from pathlib import Path
import json

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.interpolate import (
    CubicSpline,
    PchipInterpolator,
    make_lsq_spline,
    make_smoothing_spline,
)

from greenhouse import Greenhouse
from wheel_forms import ease


def install(body):
    roof = Greenhouse()
    bpy.context.view_layer.update()
    shell = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())
    rail = np.asarray(
        json.loads(Path(__file__).with_name("upper-openings.json").read_text())[
            "carbonBoundaryXYm"
        ]
    )
    ends = np.asarray(
        json.loads(Path(__file__).with_name("rear-press.json").read_text())[
            "engineCoverJointEndsXYm"
        ]
    )
    xs = np.linspace(-0.14, 2.04, 36)
    # Fit a simple C2 plan rail through the photograph readings. Constant end
    # observations carry the measured breadth into the forming fade.
    rail_x, rail_y = rail.T
    target = make_lsq_spline(
        np.r_[xs[0], (xs[0] + rail_x[0]) / 2, rail_x, xs[-1]],
        np.r_[rail_y[0], rail_y[0], rail_y, rail_y[-1]],
        np.r_[[xs[0]] * 4, [0.18, 0.41, 0.69, 1.22], [xs[-1]] * 4],
        k=3,
    )
    left = 0.070
    breadth = []
    outer_reach = []
    profiles = []
    for x in xs:
        section = np.array([roof.section(x, t)[1:] for t in np.linspace(0.25, 1, 91)])
        increasing = np.r_[True, np.diff(section[:, 0]) > 0]
        inner = PchipInterpolator(*section[increasing].T)
        y = section[-1, 0]
        breadth.append(y)

        def paint_height(v):
            return shell.ray_cast(Vector((x, v, 1.6)), Vector((0, 0, -1)))[0]

        # Around the engine bay the exposed painted slope extends from the
        # carbon cover down to the saddle above the underwash. Use that full
        # span for the section. The narrower rear section ends at the wheel bay.
        broad = ease((x + 0.04) / 0.33) * (1 - ease((x - 0.77) / 0.29))
        requested = 0.135 + broad * max(0.0, 0.65 - y - 0.135)
        joint_extent = ease((x - 0.34) / 0.15) * ease((1.14 - x) / 0.13)
        seam_y = np.interp(x, ends[:, 0], ends[:, 1])
        requested += joint_extent * max(0, seam_y + 0.100 - y - requested)
        reach = requested
        previous = None
        for distance in np.arange(0.010, requested + 0.001, 0.005):
            p = paint_height(y + distance)
            if p is None or (previous is not None and abs(p.z - previous) > 0.016):
                reach = distance - 0.005
                break
            previous = p.z
        right = 0.81 * reach
        outer_reach.append(right)
        lo, hi = y - left, y + right
        carbon_z, carbon_slope = (float(inner(lo, k)) for k in (0, 1))
        halo = hi + (reach - right) * np.array([0.0, 0.4, 0.85])
        out_z = np.array([paint_height(v).z for v in halo])
        paint_slope, paint_z = np.polyfit(halo - hi, out_z, 1)
        # A single minimum-bending cubic joins the measured end tangents.
        # High-order fits to a few millimetres of adjacent stock create a
        # curvature reversal in the middle of this otherwise broad panel.
        span = hi - lo
        a, b = span * carbon_slope, span * paint_slope
        delta = paint_z - carbon_z
        profiles.append([carbon_z, a, 3 * delta - 2 * a - b, a + b - 2 * delta])
    width = CubicSpline(xs, breadth, bc_type="natural")
    reach = CubicSpline(xs, outer_reach, bc_type="natural")
    field = make_smoothing_spline(xs, np.asarray(profiles), lam=0.000035)

    def formed(p):
        x, y, z = p.T
        ay = np.abs(y)
        w = width(x)
        right = reach(np.clip(x, xs[0], xs[-1]))
        u = (ay - w + left) / (left + right)
        on = (x >= xs[0]) & (x <= xs[-1]) & (u >= 0) & (u <= 1)
        out = p.copy()
        i = np.flatnonzero(on)
        if len(i):
            xi, ui = x[i], u[i]
            a, b, c, d = field(xi).T
            nominal = a + ui * (b + ui * (c + ui * d))
            # The measured line sits on the continuous transverse profile.
            # Move the carbon edge and its adjoining painted courses together.
            side = np.where(
                ay[i] < w[i], (ay[i] - w[i]) / left, (ay[i] - w[i]) / right[i]
            )
            run = ease((xi + 0.14) / 0.23) * (1 - ease((xi - 1.87) / 0.17))
            # The cage and the evaluated skin converge at different rates near
            # a short span. End the forming displacement with zero slope and
            # curvature on both margins of the continuous shoulder.
            blend = run * ease(ui / 0.17) * ease((1 - ui) / 0.35)
            shift = target(xi) - w[i]
            out[i, 1] += np.sign(y[i]) * shift * blend * (1 - ease(np.abs(side)))
            out[i, 2] += (nominal - z[i]) * blend
        return out

    p = np.array([v.co[:] for v in body.data.vertices])
    course = np.zeros(len(p), np.int32)
    body.data.attributes["CourseV"].data.foreach_get("value", course)
    ix = (course > 0) & (course <= 18)
    p[ix] = formed(p[ix])
    body.data.vertices.foreach_set("co", np.asarray(p, "f4").ravel())
    body.data.update()
    for name in (
        "Carbon roof hoop and engine coaming",
        "L | gullwing outer shell",
        "R | gullwing outer shell",
    ):
        mesh = bpy.data.objects[name].data
        p = np.array([v.co[:] for v in mesh.vertices])
        count = len(p) // 2
        delta = formed(p[:count]) - p[:count]
        p[:count] += delta
        p[count:] += delta
        mesh.vertices.foreach_set("co", np.asarray(p, "f4").ravel())
        mesh.update()
