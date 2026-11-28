"""One transverse die for the front crown, waist and rising rear clamshell."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline, CubicSpline

from wheel_forms import ease

HERE = Path(__file__).resolve().parent


def ramp(x, a, b):
    return ease((x - a) / (b - a))


class Clamshell:
    def __init__(self):
        data = json.loads((HERE / "clamshell-die.json").read_text())
        self.section = CubicSpline(data["stations"], data["sections"], axis=0, bc_type="natural")
        self.transverse = BSpline(data["transverseKnots"], np.eye(9), 3)
        breadth = np.asarray(data["rearOuterPlanMetres"])
        self.rear_breadth = CubicSpline(breadth[:, 0], breadth[:, 1], bc_type="natural")
        mount = np.asarray(json.loads((HERE / "sidepod-seats.json").read_text())["seats"])
        self.seat = CubicSpline(mount[:, 0], mount[:, 1:3], axis=0, bc_type="natural")
        lip = np.asarray(data["frontLipMetres"])
        self.front = CubicSpline(lip[:, 0], lip[:, 1:], axis=0, bc_type="natural")
        rear = np.asarray(json.loads((HERE / "rear-press.json").read_text())["stationsXZandBreadth"])
        self.rear = CubicSpline(rear[:, 0], rear[:, 1:], axis=0, bc_type="natural")
        self.us = np.linspace(0, 1, 97)
        self.basis = self.transverse(self.us)

    def sample(self, x, y):
        # Invert the monotone breadth of each cubic section. Continue the
        # physical end tangent through the panel returns at a tooling split.
        controls = self.section(x)
        curve = self.basis @ controls
        yy, zz = curve.T
        out = np.interp(y, yy, zz)
        left = (zz[1] - zz[0]) / max(.001, yy[1] - yy[0])
        right = (zz[-1] - zz[-2]) / max(.001, yy[-1] - yy[-2])
        return out + left * np.minimum(0, y - yy[0]) + right * np.maximum(0, y - yy[-1])

    @lru_cache(maxsize=8192)
    def datum(self, x):
        if x < -.85:
            t = np.clip(x, -1.99, -.97)
            y, z, _ = self.front(t)
            lift = z + .0032 - self.sample(t, y)
            return float(lift * ramp(x, -2.05, -1.91) * (1 - ramp(x, -1.03, -.85))), float(y)
        if x > .73:
            t = np.clip(x, 1.389, 1.962)
            y, z, _ = self.rear(t)
            lift = z + .002 - self.sample(t, y)
            return float(lift * ramp(x, .76, 1.42)), float(y)
        return 0., .85

    def height(self, x, y):
        lift, land = self.datum(float(x))
        height = self.sample(x, y) + lift * ramp(y, .49, land)
        if -2.03 < x < -.94:
            edge, top, _ = self.front(np.clip(x, -1.99, -.97))
            # The inner turn clears the inboard shoulder of the installed
            # wheel tub. Carry that rise across the full crown section.
            inner = np.interp(x, [-2.03, -1.59, -1.24, -.94], [.53, .525, .575, .64])
            u = np.clip((y - inner) / (edge - inner), 0, 1)
            inside = self.sample(x, inner) + lift * ramp(inner, .49, land)
            crown = top + .0032 - (top + .0032 - inside) * (1-u)**5.6 + .014*u*(1-u)
            take = ramp(x, -2.03, -1.88) * (1-ramp(x, -1.17, -.94)) * ramp(u, 0, .19)
            height += take * (crown - height)
        if .42 < x < 1.27:
            t = min(x, 1.07)
            outer, z = self.seat(t)
            dz = z - self.sample(t, outer)
            height += dz * ramp(x, .42, .70) * (1 - ramp(x, 1.07, 1.27)) * ramp(y, .61, outer)
        return height

    def centreline(self, mesh, points, course):
        stations = np.empty(len(points), np.float32)
        mesh.attributes["Frame station m"].data.foreach_get("value", stations)
        for t in np.unique(stations[(stations > -2.03) & (stations < -.94)]):
            ring = np.flatnonzero((stations == t) & (course >= 18) & (course <= 57))
            edge = [i for i in ring if course[i] == 25 and points[i, 1] > 0]
            if not edge:
                continue
            x, y = points[edge[0], :2]
            breadth = self.front(np.clip(t, -1.99, -.97))[0]
            travel = np.array([t - x, breadth - y])
            coverage = ramp(t, -2.03, -1.91) * (1 - ramp(t, -.99, -.94))
            for i in ring:
                j = course[i]
                if j <= 25:
                    weight = ramp(j, 18, 25)
                elif j <= 43:
                    weight = 1 - ramp(j, 26, 37)
                else:
                    weight = ramp(70 - j, 18, 25) if 47 <= j <= 50 else 1.
                points[i, :2] += travel * [1, np.sign(points[i, 1])] * weight * coverage

    def form(self, body):
        mesh = body.data
        points = np.array([v.co[:] for v in mesh.vertices])
        course = np.empty(len(points), np.int32)
        mesh.attributes["CourseV"].data.foreach_get("value", course)
        course -= 1
        rear_return = np.empty(len(points), np.int32)
        mesh.attributes["Rear wheel return"].data.foreach_get("value", rear_return)
        self.centreline(mesh, points, course)
        # Faces that form a folded return carry the displacement of their
        # painted face. Deep wheel and tunnel walls keep their own sections.
        paint = np.zeros(len(points), bool)
        for f in mesh.polygons:
            if f.material_index == 0:
                paint[list(f.vertices)] = True
        for i, (x, signed_y, z) in enumerate(points):
            if rear_return[i]:
                continue
            y = abs(signed_y)
            fore = ramp(x, -2.05, -1.88) * (1 - ramp(x, -.71, -.42))
            aft = ramp(x, .27, .53) * (1 - ramp(x, 1.35, 1.61))
            strength = max(fore, aft) * ramp(y, .40, .61)
            if strength <= 0:
                continue
            j = course[i]
            nominal = self.height(x, y)
            if x < -.944 and (26 <= j <= 43 or j >= 51):
                continue
            if x < -.944 and 44 <= j <= 50:
                nominal -= .0015 if j == 44 else .0038
            if x < -.944 and j < 0 and y > self.front(np.clip(x, -1.99, -.97))[0] - .006:
                continue
            # Keep the circular wheel reveal, the carbon backing and the deep
            # faces of the suspension openings. The whole painted crown comes
            # off one die even where the transverse course numbering changes.
            low = nominal - z
            if 34 <= j <= 43 or j >= 51 or (j < 0 and not paint[i]):
                continue
            if x > .78 and j < 0 and y > .86:
                strength *= 1 - ramp(low, .04, .095)
            elif not (fore > 0 and 0 <= j <= 25):
                strength *= 1 - ramp(low, .066, .17)
            strength *= 1 - ramp(x, 1.18, 1.34) * ramp(y, .84, .93)
            points[i, 2] += strength * (nominal - z)
        mesh.vertices.foreach_set("co", np.asarray(points, 'f4').ravel())
        mesh.update()
