"""Fair the transverse body sections across the carbon engine cover's outer edge."""

from pathlib import Path
import json

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.interpolate import BPoly, CubicSpline, PchipInterpolator, RectBivariateSpline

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
    target = PchipInterpolator(*rail.T)
    xs = np.linspace(-0.14, 2.04, 36)
    us = np.linspace(0, 1, 25)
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

        reach = 0.130
        for distance in np.arange(0.010, 0.134, 0.004):
            p = paint_height(y + distance)
            if p is None:
                reach = distance - 0.004
                break
        right = min(0.105, 0.75 * reach)
        outer_reach.append(right)
        lo, hi = y - left, y + right
        # Both edges of the tooling meet the untouched laminate with its
        # position, tangent and normal curvature. The finish boundary lies
        # inside that one continuous section.
        carbon = [float(inner(lo, k)) for k in (0, 1, 2)]
        ys = hi + (reach - right) * np.array([0.0, 0.35, 0.85])
        zs = [paint_height(v).z for v in ys]
        a, b, c = np.polyfit(ys - hi, zs, 2)
        curve = BPoly.from_derivatives([lo, hi], [carbon, [c, b, 2 * a]])
        profiles.append(curve(lo + (hi - lo) * us))
    width = CubicSpline(xs, breadth, bc_type="natural")
    reach = PchipInterpolator(xs, outer_reach)
    field = RectBivariateSpline(xs, us, np.asarray(profiles))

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
            nominal = field.ev(xi, ui)
            # The measured line sits on the continuous transverse profile.
            # Move the carbon edge and its adjoining painted courses together.
            side = np.where(
                ay[i] < w[i], (ay[i] - w[i]) / left, (ay[i] - w[i]) / right[i]
            )
            run = ease((xi + 0.14) / 0.23) * (1 - ease((xi - 1.87) / 0.17))
            near = 1 - ease((np.abs(nominal - z[i]) - 0.047) / 0.035)
            blend = run * near
            shift = target(np.clip(xi, rail[0, 0], rail[-1, 0])) - w[i]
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
