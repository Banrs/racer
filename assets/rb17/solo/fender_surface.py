"""Form a circular wheel opening and a continuous outer fender before trimming the crown slot."""

import json
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline, CubicHermiteSpline, CubicSpline, make_lsq_spline
from wheel_forms import WheelOpening, WheelShoulder, ease
from clamshell_die import Clamshell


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
        stations, widths = np.asarray(p["rearCheekHalfBreadthM"]).T
        self.cheek_width = CubicSpline(stations, widths, bc_type="natural")
        sill = np.asarray(p["sillTurn"]["stations"])
        self.sill = CubicHermiteSpline(sill[:, 0], sill[:, 1:3], sill[:, 3:])
        self.die = Clamshell()
        self.datum_breadth = p["shoulderDatumBreadthM"]
        self.jamb_setback = p["wakeWallMountSetbackM"]
        # The untrimmed panel elevation is one cubic rail. Its height samples
        # use the measured slot and the circular wheel opening in the side view.
        xs = np.linspace(-2.04, -0.945, 35)
        heights = []
        for x in xs:
            rim = self.wheel_edge(x)
            line, _, lower = self.slot(x)
            edge = rim[1] + self.opening.roll
            section = WheelShoulder.lateral(
                self.datum_breadth, edge, self.breadth(x, edge)
            )
            theta = WheelShoulder.angle(line, *section)
            heights.append(rim[2] + (lower - rim[2]) / self.radial_fraction(x, theta))
        knots = np.r_[[xs[0]] * 4, [-1.81, -1.59, -1.40, -1.21], [xs[-1]] * 4]
        self.elevation = make_lsq_spline(xs, heights, knots, k=3)

    def curve(self, key, t):
        s = self.curves[key]
        return s(np.clip(t, s.t[3], s.t[-4]))

    def rim(self, t):
        angle = self.curve("radialAngle", t)
        arc = self.curve("wheelRail", t)
        # Two separate tangential exits meet the axle-centred die at its ends.
        amount = ramp(t, -2.105, -2.035) * (1 - ramp(t, -1.188, -1.127))
        arc[[0, 2]] += amount * (self.opening.circular(angle) - arc[[0, 2]])
        return arc

    def slot(self, t):
        x = np.clip(t, -1.99, -0.97)
        return self.die.front(x) + (t - x) * self.die.front(x, 1)

    def wheel_edge(self, t):
        edge = self.rim(t)
        sill = ramp(t, -1.314, -1.294) * (1 - ramp(t, -1.063, -1.052))
        if sill:
            edge[[0, 2]] += sill * (self.sill(t) - edge[[0, 2]])
        return edge

    def breadth(self, t, edge):
        at = np.clip(t, self.cheek_width.x[0], self.cheek_width.x[-1])
        measured = self.cheek_width(at) + (t - at) * self.cheek_width(at, 1)
        return edge + ramp(t, -1.81, -1.55) ** 2 * max(0.0, measured - edge)

    @staticmethod
    def flank_exponent(t):
        # The crown above the tyre is round. Toward the deep inlet jamb
        # the same skin has a broad deck and a nearly upright outer wall.
        return 1.0 + 3.5 * ramp(t, -1.64, -1.24)

    def radial_fraction(self, t, angle):
        return 1.0 - (1.0 - np.cos(angle)) ** self.flank_exponent(t)

    def form_flank(self, t, row, weight):
        rim = row[40].copy()
        sill = ramp(t, -1.314, -1.294) * (1 - ramp(t, -1.063, -1.052))
        if sill:
            shift = sill * (self.sill(t) - rim[[0, 2]])
            for j in (40, 41, 42, 43):
                if j in row:
                    row[j][[0, 2]] += shift
            rim = row[40]
        height = float(self.elevation(t))
        parent = np.array([t, self.datum_breadth, height])
        outer = self.breadth(t, rim[1] + self.opening.roll)
        section = WheelShoulder(
            parent, rim, outer, self.opening.roll, self.flank_exponent(t)
        )

        line, top_z, _ = self.slot(t)
        first = section.trimmed_at(line + 0.00065)
        last = np.pi / 2
        sweep = last - first
        lower = section.point(first)
        lower_shift = lower - row[26]
        turn = ramp(t, -1.755, -1.615) * (1 - ramp(t, -1.59, -1.40))
        if turn:
            # Shorten the two tangent handles to draw in the shoulder while
            # keeping its slot bearing and rolled hem tangent to the skin.
            hem = section.point(last)
            fraction = 0.0001
            step = fraction * sweep
            slot_handle = lower + (0.26 / (2 * fraction)) * (
                section.point(first + step) - section.point(first - step)
            )
            hem_handle = hem - (0.19 / (2 * fraction)) * (
                section.point(last + step) - section.point(last - step)
            )
        for j, f in enumerate(np.linspace(0, 1, 12), 26):
            target = section.point(first + f * sweep)
            if turn:
                s = 1 - f
                tighter = (
                    s**3 * lower
                    + 3 * s * s * f * slot_handle
                    + 3 * s * f * f * hem_handle
                    + f**3 * hem
                )
                target += turn * (tighter - target)
            row[j] += weight * (target - row[j])
        for j, f in ((38, 0.34), (39, 0.68)):
            row[j] += weight * (
                section.hem(section.contact + f * (np.pi - section.contact)) - row[j]
            )
        # The channel and its inner folded bearing follow the trimmed lip as a unit.
        for j in range(51, 58):
            if j in row:
                row[j] += weight * lower_shift
        lip = np.array(
            [t, line - 0.00065, top_z + max(0.0018, self.curve("lidGauge", t))]
        )
        lift = lip - row[25]
        for j in range(18, 26):
            row[j] += weight * ease((j - 18) / 7.0) * lift
        for j, k in (
            (44, 25),
            (45, 25),
            (46, 25),
            (47, 23),
            (48, 22),
            (49, 21),
            (50, 20),
        ):
            if j in row:
                row[j] += weight * ease((k - 18) / 7.0) * lift

    def section(self, t):
        arc = self.rim(t)
        line, top, bottom = self.slot(t)
        gauge = max(0.0018, self.curve("lidGauge", t))
        upper = np.array([t, line - 0.00065, top + gauge])
        lower = np.array([t, line + 0.00065, bottom])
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
        row[26] = lower
        row[40] = arc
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
            active = np.array([i for i in ids if course[i] in section])
            targets = np.asarray([section[course[i]] for i in active])
            targets[:, 1] *= np.sign(p[active, 1])
            p[active] += weight * (targets - p[active])
        transition = ramp(t, -2.038, -1.936) * (1 - ramp(t, -0.989, -0.936))
        if transition:
            row = {course[i]: p[i].copy() for i in ids if p[i, 1] > 0}
            former.form_flank(t, row, transition)
            targets = np.asarray([row[course[i]] for i in ids])
            targets[:, 1] *= np.sign(p[ids, 1])
            p[ids] = targets
    # Set the separate carbon wake-passage wall behind the painted jamb.
    # Its moulded roof and curved side stay together across the whole part.
    wake = mesh.attributes["Sidepod underwash"].data
    wall = {
        i
        for face in mesh.polygons
        if wake[face.index].value == 4
        for i in face.vertices
    }
    keep = np.array(sorted(i for i in wall if p[i, 0] < -0.887 and course[i] < 0))
    if len(keep):
        side = p[keep, 1]
        p[keep, 1] -= (
            np.sign(side) * former.jamb_setback * ramp(np.abs(side), 0.80, 0.92)
        )
    mesh.vertices.foreach_set("co", np.asarray(p, dtype="f4").ravel())
    mesh.update()
