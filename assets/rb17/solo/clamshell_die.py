"""One transverse die for the front crown, waist and rising rear clamshell."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from scipy.optimize import brentq

from wheel_forms import ease
from sidepod_press import (
    AFT,
    WHEELHOUSE_ROLL_M,
    housing_deck,
    mounting_return,
    contour_position,
    seat_section,
)

HERE = Path(__file__).resolve().parent
SEAT_START, SEAT_END = 0.25, 1.27


def ramp(x, a, b):
    return ease((x - a) / (b - a))


class Clamshell:
    def __init__(self):
        data = json.loads((HERE / "clamshell-die.json").read_text())
        self.section = CubicSpline(
            data["stations"], data["sections"], axis=0, bc_type="natural"
        )
        self.transverse = BSpline(data["transverseKnots"], np.eye(9), 3)
        breadth = np.asarray(data["rearOuterPlanMetres"])
        self.rear_breadth = CubicSpline(breadth[:, 0], breadth[:, 1], bc_type="natural")
        lip = np.asarray(data["frontLipMetres"])
        self.front = CubicSpline(lip[:, 0], lip[:, 1:], axis=0, bc_type="natural")
        rear = np.asarray(
            json.loads((HERE / "rear-press.json").read_text())["stationsXZandBreadth"]
        )
        self.rear = CubicSpline(rear[:, 0], rear[:, 1:], axis=0, bc_type="natural")

        def seat_offset(x):
            outer, z = seat_section(x)
            if x > SEAT_START:
                f = ramp(x, SEAT_START, 0.38)
                inner, trim_z = contour_position(x)
                outer += f * (inner - outer)
                z += f * (trim_z - z)
            return outer, z - self.sample(x, outer)

        # Retain the seat's outgoing curvature before carrying its last datum
        # into the existing taper. One cubic field spans the aft join.
        stations = np.r_[np.linspace(SEAT_START, AFT, 42), AFT + 0.003, AFT + 0.010]
        self.seat_correction = CubicSpline(
            np.r_[stations, SEAT_END],
            [seat_offset(x) for x in stations] + [seat_offset(AFT)],
            bc_type="natural",
        )

    @lru_cache(maxsize=4096)
    def _section(self, x):
        return BSpline(self.transverse.t, self.section(x), 3)

    @lru_cache(maxsize=64000)
    def sample(self, x, y):
        """Invert the exact transverse cubic and extend its two end derivatives."""
        curve = self._section(x)
        lo, hi = curve.c[[0, -1], 0]
        if lo < y < hi:
            u = brentq(lambda u: curve(u)[0] - y, 0, 1, xtol=1e-11)
            return float(curve(u)[1])
        u = float(y >= hi)
        edge = curve(u)
        dy, dz = curve(u, 1)
        ddy, ddz = curve(u, 2)
        h = y - edge[0]
        return float(
            edge[1] + h * dz / dy + 0.5 * h * h * (ddz * dy - dz * ddy) / dy**3
        )

    @lru_cache(maxsize=8192)
    def datum(self, x):
        if x < -0.85:
            t = np.clip(x, -1.99, -0.97)
            y, z, _ = self.front(t) + (x - t) * self.front(t, 1)
            lift = z + 0.0032 - self.sample(x, y)
            return float(
                lift * ramp(x, -2.05, -1.91) * (1 - ramp(x, -1.03, -0.85))
            ), float(y)
        if x > 0.73:
            t = np.clip(x, self.rear.x[0], self.rear.x[-1])
            y, z, _ = self.rear(t) + (x - t) * self.rear(t, 1)
            lift = z + 0.002 - self.sample(x, y)
            # Spread the crown elevation across a fixed breadth. The wandering
            # free edge of the upper skin belongs to the trim drawing.
            return float(lift * ramp(x, 0.76, 1.42)), 0.81
        return 0.0, 0.85

    def height(self, x, y):
        lift, land = self.datum(float(x))
        height = self.sample(x, y) + lift * ramp(y, 0.49, land)
        if SEAT_START < x < SEAT_END:
            outer, dz = self.seat_correction(x)
            height += (
                dz
                * ramp(x, SEAT_START, 0.39)
                * (1 - ramp(x, AFT, SEAT_END))
                * ramp(y, 0.61, outer)
            )
        return height

    def housing_dock(self, x, root, course):
        """Painted stock from the centre deck across the rising contour to the brow."""
        edge = 32 - course
        row = np.empty((44 - course, 3))
        delta = 0.0004
        slope = (
            self.height(root[0], root[1] + delta)
            - self.height(root[0], root[1] - delta)
        ) / (2 * delta)
        phases = np.r_[np.linspace(0, 3, 26 - course), np.linspace(3, 7, 7)[1:]] / 7
        row[:edge] = housing_deck(x, root, slope, phases)
        return mounting_return(row, course, x)

    def rear_jamb(self, x, root, course, foot):
        """Loft the solid shoulder ahead of the rear wheel to the underwash wall."""
        if x <= AFT:
            return self.housing_dock(x, root, course)
        rail = seat_section(AFT)[0]
        width = rail + ramp(x, 0.71, 0.91) * (self.rear_breadth(x) - rail)
        radius = 0.004 + (WHEELHOUSE_ROLL_M - 0.004) * ramp(x, 0.65, 1.16)
        centre_y = width - radius
        # The shoulder is tangent to the deck at the top and the recessed
        # wall below. The underside never crosses back through the outer skin.
        y0 = centre_y
        for _ in range(3):
            slope = (self.height(x, y0 + 0.001) - self.height(x, y0 - 0.001)) / 0.002
            theta0 = np.arctan(slope)
            y0 = centre_y - radius * np.sin(theta0)
        centre_z = self.height(x, y0) - radius * np.cos(theta0)
        centre = np.array([x, centre_y, centre_z])
        foot = np.asarray(foot)
        delta = foot[1:] - centre[1:]
        # The line from the contact point to the foot is tangent to the circle.
        theta1 = np.arctan2(delta[1], delta[0]) - np.arcsin(
            np.clip(radius / max(radius, np.linalg.norm(delta)), 0, 1)
        )
        row = []
        for f in np.linspace(0, 1, 31 - course):
            p = root + f * (np.array([x, y0, 0.0]) - root)
            p[2] = self.height(p[0], p[1])
            row.append(p)
        for f in (0.22, 0.50, 0.78, 1.0):
            theta = theta0 + f * (theta1 - theta0)
            row.append(centre + radius * np.array([0, -np.sin(theta), np.cos(theta)]))
        start = row[-1]
        for f in (0.12, 0.29, 0.48, 0.69, 0.87, 1.0):
            row.append(start + f * (foot - start))
        for inset in (0.002, 0.005, 0.009):
            row.append(foot - [0, inset, 0])
        row = np.asarray(row)
        return row

    def form(self, body):
        mesh = body.data
        points = np.array([v.co[:] for v in mesh.vertices])
        course = np.empty(len(points), np.int32)
        mesh.attributes["CourseV"].data.foreach_get("value", course)
        course -= 1
        rear_return = np.empty(len(points), np.int32)
        mesh.attributes["Rear formed section"].data.foreach_get("value", rear_return)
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
            fore = ramp(x, -2.05, -1.88) * (1 - ramp(x, -0.71, -0.42))
            aft = ramp(x, 0.27, 0.53) * (1 - ramp(x, 1.98, 2.20))
            strength = max(fore, aft) * ramp(y, 0.40, 0.61)
            if strength <= 0:
                continue
            j = course[i]
            nominal = self.height(x, y)
            if x < -0.944 and (26 <= j <= 43 or j >= 51):
                continue
            if x < -0.944 and 44 <= j <= 50:
                nominal -= 0.0015 if j == 44 else 0.0038
            if (
                x < -0.944
                and j < 0
                and y > self.front(np.clip(x, -1.99, -0.97))[0] - 0.006
            ):
                continue
            # Keep the circular wheel reveal, the carbon backing and the deep
            # faces of the suspension openings. The whole painted crown comes
            # off one die even where the transverse course numbering changes.
            low = nominal - z
            if 34 <= j <= 43 or j >= 51 or (j < 0 and not paint[i]):
                continue
            if x > 0.78 and j < 0 and y > 0.86:
                strength *= 1 - ramp(low, 0.04, 0.095)
            elif not (fore > 0 and 0 <= j <= 25):
                strength *= 1 - ramp(low, 0.066, 0.17)
            strength *= 1 - ramp(x, 1.18, 1.34) * ramp(y, 0.84, 0.93)
            points[i, 2] += strength * (nominal - z)
        mesh.vertices.foreach_set("co", np.asarray(points, "f4").ravel())
        mesh.update()
