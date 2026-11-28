"""Form a circular wheel opening and a continuous outer fender before trimming the crown slot."""

import json
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline, CubicHermiteSpline, CubicSpline
from wheel_forms import WheelOpening, ease


def ramp(x, lo, hi):
    return ease((x - lo) / (hi - lo))


class Fender:
    def __init__(self, data):
        self.data = data
        self.opening = WheelOpening("front")
        self.curves = {
            key: BSpline(rec["knots"], rec["controls"], 3)
            for key, rec in data.items()
            if isinstance(rec, dict)
        }
        p = json.loads(Path(__file__).with_name("arch-mould.json").read_text())
        self.mould = BSpline(p["stationKnots"], p["sectionDisplacementXZ"], 3)
        self.bend_length = p["transverseBendLengthM"]
        self.residual_slope = p["residualSlope"]
        stations, widths = np.asarray(p["rearCheekHalfBreadthM"]).T
        self.cheek_width = CubicSpline(stations, widths, bc_type="natural")
        slot = np.asarray(p["rearCheekSlotMetres"])
        self.cheek_slot = CubicSpline(slot[:, 0], slot[:, 1:], bc_type="natural")
        sill = np.asarray(p["sillTurn"]["stations"])
        self.sill = CubicHermiteSpline(sill[:, 0], sill[:, 1:3], sill[:, 3:])

    def curve(self, key, t):
        s = self.curves[key]
        return s(np.clip(t, s.t[3], s.t[-4]))

    def rim(self, t):
        angle = self.curve("radialAngle", t)
        a = np.radians(angle)
        rad = np.array([np.cos(a), 0.0, np.sin(a)])
        tangent = np.array([-rad[2], 0.0, rad[0]])
        arc = self.curve("wheelRail", t)
        # Two separate tangential exits meet the axle-centred die at its ends.
        amount = ramp(t, -2.105, -2.035) * (1 - ramp(t, -1.188, -1.127))
        arc[[0, 2]] += amount * (self.opening.circular(angle) - arc[[0, 2]])
        return arc, rad, tangent

    def rear_cheek(self, t, row):
        # Behind the wheel the cross-section turns over the shoulder, then
        # descends inboard toward the inlet sill. The radial crown tool has
        # only the first of those tangents. Use the full section of the side
        # mould here, trimming it with the same wheel cylinder as the crown.
        shoulder = ramp(t, -1.54, -1.32) * (1 - ramp(t, -0.989, -0.936))
        if shoulder == 0:
            return
        # The circular opening leaves the tyre on a tangent, rolls under the
        # cheek, then runs up to the inlet on a straight sill. Carry its turned
        # flange with the edge. The cheek surface below develops from this die.
        foot = ramp(t, -1.314, -1.294) * (1 - ramp(t, -1.063, -1.052))
        if foot > 0:
            delta = foot * (self.sill(t) - row[40][[0, 2]])
            for j in (40, 41, 42, 43):
                if j in row:
                    row[j][[0, 2]] += delta
        # Both sides of the physical opening use the same span measured in
        # the side exposure, at the shutline breadth seen overhead. Carry the
        # height through the lid and folded bearing so the laminate stays seated.
        low, high = self.cheek_slot(t)
        lid_depth = max(0.0018, self.curve("lidGauge", t))
        lid_lift = high + lid_depth - row[25][2]
        bottom_lift = low - 0.001 - row[26][2]
        lid_weight = {j: ease((j - 18) / 7.0) for j in range(18, 26)}
        lid_weight.update({44: 1, 45: 1, 46: 1})
        for backing, surface in zip((47, 48, 49, 50), (23, 22, 21, 20)):
            lid_weight[backing] = lid_weight[surface]
        for j, w in lid_weight.items():
            if j in row:
                row[j][2] += shoulder * w * lid_lift
        for j in range(51, 58):
            if j in row:
                row[j][2] += shoulder * bottom_lift
        start, rim = row[26], row[40]
        x, y, z = start
        z += bottom_lift
        run, depth = rim[0] - x, z - rim[2]
        outer = self.cheek_width(t)
        shoulder_width = outer - y
        toward_skin = np.array([-0.22 * run, 0.48 * (outer - rim[1]), 0.22 * depth])
        radial = np.array([toward_skin[0], 0.0, toward_skin[2]])
        radial_length = np.linalg.norm(radial)
        radial /= radial_length
        angle = np.arctan2(radial_length, -toward_skin[1])
        roll = self.opening.roll
        breadth = np.array([0, 1, 0])

        def bent_edge(phi):
            return rim + roll * (np.sin(phi) * breadth + (1 + np.cos(phi)) * radial)

        end = bent_edge(angle)
        # Common material coordinates through the shoulder, flank and hem
        # keep the curvature flowing longitudinally as the section gets deeper.
        controls = np.array([
            [x, y, z],
            [x, y + 0.43 * shoulder_width, z + 0.001],
            [x + 0.014 * run, outer - 0.18 * shoulder_width, z],
            [x + 0.055 * run, outer - 0.014 * shoulder_width, z - 0.045 * depth],
            [x + 0.16 * run, outer + 0.003, z - 0.18 * depth],
            [x + 0.44 * run, outer, z - 0.48 * depth],
            end + toward_skin,
            end,
        ])
        curve = BSpline([0, 0, 0, 0, 0.18, 0.38, 0.59, 0.80, 1, 1, 1, 1], controls, 3)
        for j, u in enumerate(
            (0, 0.09, 0.18, 0.28, 0.38, 0.49, 0.60, 0.71, 0.82, 0.91, 0.97, 1),
            26,
        ):
            point = curve(u)
            row[j] += shoulder * (point - row[j])
        for j, f in zip((38, 39), (0.34, 0.68)):
            point = bent_edge(angle + f * (np.pi - angle))
            row[j] += shoulder * (point - row[j])

    def section(self, t):
        arc, rad, tangent = self.rim(t)
        section = self.mould(np.clip(t, self.mould.t[3], self.mould.t[-4]))
        direction = np.array([section[0], 0.0, section[1]])
        reach = np.linalg.norm(direction)
        unit = direction / reach
        B, tail, roll = self.bend_length, self.residual_slope, self.opening.roll
        angle = np.arctan(reach * (1 + tail) / B)
        breadth = np.array([0.0, 1.0, 0.0])

        def hem(phi):
            return arc + roll * (np.sin(phi) * breadth + (1 + np.cos(phi)) * unit)

        rim = hem(angle)

        def skin(d):
            # One untrimmed section, with a common tangent through the rolled
            # edge. A slit moved in plan only changes where this tool is trimmed.
            development = -np.expm1(-d / B) + tail * d / B
            return rim - d * breadth + direction * development

        joint = self.curve("jointBreadth", t)
        cut_depth = max(0.008, rim[1] - (joint + 0.00065))
        lower = skin(cut_depth)
        upper = skin(cut_depth + 0.00130)
        upper[2] += max(0.0028, self.curve("jointSeparation", t))
        gauge = max(0.0018, self.curve("lidGauge", t))
        inner_y, inner_z = self.curve("innerField", t)
        inner = np.array([t, inner_y, inner_z])
        span = max(0.025, upper[1] - inner_y)

        def cap(u):
            # One upper crown section ending at the free rolled lid.
            p = inner * (1 - u) + upper * u
            p[2] = (1 + 2 * u) * (1 - u) ** 2 * inner_z + u * u * (3 - 2 * u) * upper[2]
            p[2] += span * (0.20 * u * (1 - u) ** 2 + 0.105 * (1 - u) * u * u)
            return p

        row = {}
        for j, u in enumerate(
            [
                0,
                0.23,
                0.46,
                0.68,
                0.85,
                max(0.86, 1 - 0.009 / span),
                max(0.95, 1 - 0.003 / span),
                1.0,
            ],
            18,
        ):
            row[j] = cap(u)
        for j, f in enumerate(
            [0.0, 0.105, 0.21, 0.32, 0.43, 0.54, 0.65, 0.75, 0.84, 0.91, 0.968, 1.0], 26
        ):
            row[j] = skin((1 - f) * cut_depth)
        for j, f in zip((38, 39, 40), (0.34, 0.68, 1.0)):
            row[j] = hem(angle + f * (np.pi - angle))
        flange = np.clip(self.curve("wheelReturnBreadth", t), 0.012, 0.052)
        for j, f in zip((41, 42, 43), (0.20, 0.62, 1.0)):
            row[j] = arc - [0, flange * f, 0]
        row[44] = upper + [0, 0.0007, -0.20 * gauge]
        row[45] = upper + [0, -0.0005, -0.74 * gauge]
        row[46] = upper + [0, -0.0028, -gauge]
        for j, k in zip((47, 48, 49, 50), (23, 22, 21, 20)):
            row[j] = row[k] + [0, 0, -gauge - 0.0008]
        reach = min(0.030, 0.009 + max(0.001, upper[2] - lower[2] - gauge) * 1.55)
        for j, f in zip((51, 52, 53, 54), (1.0, 0.78, 0.47, 0.22)):
            row[j] = lower + [0, -(0.0038 + f * (reach - 0.0038)), -0.0013 - 0.0016 * f]
        row[55] = lower + [0, -0.0038, -0.0012]
        row[56] = lower + [0, -0.0021, -0.0008]
        row[57] = lower + [0, -0.0010, -0.00035]
        return row

    def coverage(self, t):
        a, b, c, d = self.data["coverage"]
        return ramp(t, a, b) * (1 - ramp(t, c, d))


def install(body, former):
    mesh = body.data
    p = np.asarray([v.co[:] for v in mesh.vertices])
    course = np.zeros(len(p), np.int32)
    mesh.attributes["CourseV"].data.foreach_get("value", course)
    course -= 1
    stations = np.zeros(len(p), np.float32)
    mesh.attributes["Frame station m"].data.foreach_get("value", stations)
    for t in np.unique(stations):
        weight = former.coverage(t)
        tail = -1.54 < t < -0.936
        if weight <= 0 and not tail:
            continue
        ids = np.flatnonzero((stations == t) & (course >= 18) & (course <= 57))
        if not len(ids):
            continue
        if weight > 0:
            section = former.section(t)
            targets = np.asarray([section[course[i]] for i in ids])
            targets[:, 1] *= np.sign(p[ids, 1])
            p[ids] += weight * (targets - p[ids])
        if tail:
            section = {course[i]: p[i].copy() for i in ids if p[i, 1] > 0}
            former.rear_cheek(t, section)
            targets = np.asarray([section[course[i]] for i in ids])
            targets[:, 1] *= np.sign(p[ids, 1])
            p[ids] = targets
    mesh.vertices.foreach_set("co", np.asarray(p, dtype="f4").ravel())
    mesh.update()
