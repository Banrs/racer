"""2026 RB17 formed composite sidepod cassette, in metres.

Each half is one editable Catmull-Clark cage. The outer deck, louvre lands,
rolled sill, recess, housing return and fork share control edges. Six louvres
open through the descending deck. A separate slot opens through the upper
face above the rear fork.
"""

from bisect import bisect_right
from functools import lru_cache
from math import sin, pi
import bpy
from mathutils import Vector
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import CubicSpline

_rail_data = np.asarray(
    json.loads(Path(__file__).with_name("sidepod-seats.json").read_text())["seats"]
)
_rail = CubicSpline(_rail_data[:, 0], _rail_data[:, 1:], axis=0)


def outer_coedge(x):
    y, z, _, _ = _rail(x)
    return Vector((x, y, z))


def seat_tangent(x):
    _, _, a, b = _rail(x)
    return Vector((0, a, b)).normalized()


FORE, AFT = -0.889, 1.070
# These front frame stations continue through the painted clamshell and its
# outer shoulder. Each station has a single shared top vertex at the joint.
FRONT_FRAMES = (FORE, -.850, -.780, -.700, -.610, -.520, -.420, -.360, -.300, -.180)
# Longitudinal sections. Full breadth of the louvred mould, top of its outer
# roll, keel height, radial distance from shoulder to sill tangent, in metres.
SECTIONS = (
    (FORE, 0.968, 0.629, 0.619, 0.014),
    (-0.780, 0.890, 0.639, 0.626, 0.024),
    (-0.680, 0.830, 0.649, 0.635, 0.036),
    (-0.580, 0.804, 0.652, 0.637, 0.052),
    (-0.450, 0.817, 0.630, 0.610, 0.074),
    (-0.300, 0.847, 0.601, 0.540, 0.094),
    (-0.150, 0.875, 0.552, 0.436, 0.108),
    (0.035, 0.902, 0.481, 0.332, 0.116),
    (0.235, 0.910, 0.408, 0.242, 0.114),
    (0.435, 0.894, 0.342, 0.202, 0.106),
    (0.610, 0.853, 0.282, 0.170, 0.092),
    (0.750, 0.833, 0.242, 0.156, 0.076),
    (0.855, 0.816, 0.224, 0.160, 0.064),
    (0.935, 0.766, 0.230, 0.182, 0.054),
    (1.005, 0.679, 0.246, 0.210, 0.040),
    (AFT, 0.606, 0.264, 0.238, 0.025),
)
# Lower branch after it separates from the upper rear-wheel housing. The last
# entries turn the laminate back into the floor ahead of the rear tyre.
BRANCH = (
    (0.235, 0.676, 0.564),
    (0.358, 0.674, 0.539),
    (0.452, 0.672, 0.516),
    (0.575, 0.664, 0.472),
    (0.698, 0.656, 0.428),
    (0.812, 0.654, 0.380),
    (0.895, 0.626, 0.332),
    (0.978, 0.564, 0.292),
    (1.032, 0.532, 0.275),
    (AFT, 0.518, 0.272),
)
DROP = (
    (FORE, 0.001),
    (-0.58, 0.0012),
    (-0.27, 0.0012),
    (-0.07, 0.0016),
    (0.065, 0.0035),
    (0.165, 0.008),
    (0.235, 0.014),
    (0.32, 0.019),
)
# Longitudinal stations, sweep, lateral extent, half-width and return depth
# of the six deck louvres. The last two turn inboard toward the rear haunch.
BLADES = (
    (-0.128, 0.152, 0.700, 0.864, 0.0145, 0.020),
    (0.028, 0.152, 0.704, 0.864, 0.0145, 0.020),
    (0.186, 0.148, 0.710, 0.860, 0.0140, 0.019),
    (0.354, 0.137, 0.710, 0.866, 0.0135, 0.019),
    (0.509, 0.139, 0.705, 0.829, 0.0134, 0.019),
    (0.646, 0.134, 0.679, 0.791, 0.0125, 0.017),
)
# Draw depth through successive sections of the rear tunnel.
DRAW = (
    (FORE, 0.0),
    (0.150, 0.0),
    (0.300, 0.008),
    (0.480, 0.030),
    (0.650, 0.062),
    (0.790, 0.088),
    (0.900, 0.084),
    (AFT, 0.056),
)
# Monotonic sweeping free edges of the upper rear housing and lower passage.
UPPER_CUT = (
    (0.740, 0.680, 0.460),
    (0.800, 0.704, 0.452),
    (0.855, 0.744, 0.430),
    (0.910, 0.810, 0.392),
    (0.965, 0.882, 0.342),
    (1.015, 0.932, 0.306),
    (AFT, 0.960, 0.290),
)
LOWER_CUT = (
    (0.740, 0.656, 0.396),
    (0.800, 0.660, 0.374),
    (0.855, 0.644, 0.344),
    (0.910, 0.616, 0.314),
    (0.965, 0.576, 0.292),
    (1.015, 0.538, 0.276),
    (AFT, 0.515, 0.269),
)


def _mix(a, b, f):
    return a * (1 - f) + b * f


def _clamp(t):
    return min(1.0, max(0.0, t))


def _ease(a, b, x):
    t = _clamp((x - a) / (b - a))
    return t * t * (3 - 2 * t)


@lru_cache(maxsize=None)
def _slopes(rows):
    """Shape-preserving cubic interpolation between physical section controls."""
    widths = [b[0] - a[0] for a, b in zip(rows, rows[1:])]
    differences = [
        [(b[k] - a[k]) / h for k in range(1, len(a))]
        for a, b, h in zip(rows, rows[1:], widths)
    ]
    result = [differences[0]]
    for j in range(1, len(rows) - 1):
        a, b = widths[j - 1 : j + 1]
        wa, wb = 2 * b + a, b + 2 * a
        result.append(
            [
                (wa + wb) / (wa / i + wb / k) if i * k > 0.0 else 0.0
                for i, k in zip(differences[j - 1], differences[j])
            ]
        )
    result.append(differences[-1])
    return result


@lru_cache(maxsize=12000)
def _section(rows, x):
    if x <= rows[0][0]:
        return rows[0][1:]
    if x >= rows[-1][0]:
        return rows[-1][1:]
    j = bisect_right([r[0] for r in rows], x) - 1
    p, q = rows[j : j + 2]
    h = q[0] - p[0]
    t = (x - p[0]) / h
    a = 1.0 - t
    d = _slopes(rows)
    return tuple(
        a * a * (1 + 2 * t) * v
        + t * t * (1 + 2 * a) * w
        + h * t * a * (a * d[j][i] - t * d[j + 1][i])
        for i, (v, w) in enumerate(zip(p[1:], q[1:]))
    )


def _plain_row(x):
    return (x, None, "land")


def _stations():
    rows = [_plain_row(x) for x in FRONT_FRAMES]
    for i, blade in enumerate(BLADES):
        c, _, _, _, gap, _ = blade
        for x, phase in (
            (c - gap - 0.024, "rise"),
            (c - gap, "lip"),
            (c, "cap"),
            (c + gap, "throat"),
            (c + gap + 0.026, "recover"),
        ):
            rows.append((round(x, 6), i, phase))
    rows.extend(
        _plain_row(x)
        for x in (
            0.428,
            0.578,
            0.584,
            0.602,
            0.718,
            0.758,
            0.774,
            0.783,
            0.815,
            0.860,
            0.910,
            0.955,
            1.000,
            1.040,
            AFT,
        )
    )
    return tuple(sorted(rows, key=lambda row: row[0]))


STATIONS = _stations()
COEDGE_STATIONS = tuple(r[0] for r in STATIONS)


@lru_cache(maxsize=12000)
def _lower(x):
    w, shoulder, keel, roll = _section(SECTIONS, x)
    upper = outer_coedge(x)
    y0 = upper.y + (w - upper.y) * 0.055
    z0 = upper.z - _section(DROP, x)[0]
    if x < -.300:
        tangent = seat_tangent(x)
        slope = tangent.z / tangent.y
        # A single convex shoulder rolls away from the fender into the sill.
        # Both the underside and the outer edge follow the section's draw.
        fair = 1 - _ease(-.520, -.300, x)
        draw = fair * (z0 + (w - y0) * (slope - .09) - shoulder)
        shoulder += draw
        keel += draw
    if x > 0.160:
        y, z = _section(BRANCH, x)
        t = _ease(0.160, 0.302, x)
        y0, z0 = _mix(y0, y, t), _mix(z0, z, t)
    return y0, z0, w, shoulder, keel, roll


def _deck_z(x, y):
    y0, z0, w, shoulder, _, _ = _lower(x)
    t = (y - y0) / max(0.001, w - y0)
    # The crossfall grows towards the outer return. The gentle elevated inboard
    # shoulder produces a broad highlight through all of the louvre lands.
    z = _mix(z0, shoulder, 0.50 * t + 0.33 * t * t + 0.17 * t * t * t)
    if x < 0.245:
        # At the front the cassette continues the upper clamshell's tangent.
        # Its outer roll and the clamshell seat determine a single section.
        # Farther aft the two branches separate into the extraction passage.
        across_width = w - y0
        tangent = seat_tangent(x)
        slope = tangent.z / max(.10, tangent.y)
        outer_slope = _mix(slope - .18, -.14, _ease(-.520, -.300, x))
        s = 1 - t
        joined = (
            (1 + 2 * t) * s * s * z0 + t * t * (3 - 2 * t) * shoulder
            + across_width * t * s * (s * slope - outer_slope * t)
        )
        z = _mix(joined, z, _ease(.055, .245, x))
    # The louvres sit in one shallow pressing that fades into the outer flank.
    transverse = _clamp((y - 0.682) / 0.238)
    front = -0.205 + 0.185 * transverse**1.70
    length = _ease(front - 0.060, front + 0.055, x) * (1.0 - _ease(0.550, 0.760, x))
    exit_y = _section(
        (
            (FORE, 0.882),
            (-0.17, 0.912),
            (0.12, 0.920),
            (0.36, 0.912),
            (0.54, 0.886),
            (0.76, 0.824),
            (AFT, 0.809),
        ),
        x,
    )[0]
    wall = _ease(exit_y - 0.038, exit_y + 0.025, y)
    across = _ease(y0 + 0.004, y0 + 0.055, y)
    return z - length * (0.0040 * across * (1.0 - wall))


def _out_normal(x, y):
    h = 0.0002
    dx = (_deck_z(min(AFT, x + h), y) - _deck_z(max(FORE, x - h), y)) / (
        min(AFT, x + h) - max(FORE, x - h)
    )
    dy = (_deck_z(x, y + h) - _deck_z(x, y - h)) / (2 * h)
    return Vector((-dx, -dy, 1.0)).normalized()


# These are longitudinal event rows for the tool which forms a mouth, not car
# surface guides. Each end turns through a finite tool radius. The outer bridge
# behind a mouth joins the next land on the same laminate.
FAN = (
    (FORE, 0.0),
    (-0.405, 0.0),
    (-0.274, 0.065),
    *tuple((g[0], g[1]) for g in BLADES),
    (0.752, 0.097),
    (0.842, 0.050),
    (0.926, 0.018),
    (0.985, 0.0),
    (AFT, 0.0),
)
WIDTH = (
    (FORE, 0.14, 0.86),
    (-0.37, 0.14, 0.86),
    *tuple((g[0], g[2], g[3]) for g in BLADES),
    (0.752, 0.673, 0.774),
    (0.812, 0.671, 0.755),
    (0.950, 0.602, 0.690),
    (AFT, 0.535, 0.585),
)
# Sleek, gently swept parallel stadium louvres (softened inboard hook matching
# daylight-levolant-sidepod.jpg and studio plate 011).
RAKE = (0.0, 0.095, 0.065, 0.028, 0.125, 0.360, 0.660, 0.892, 1.0, 1.062, 1.080, 1.088)
LAND = (0.0, 0.0, 0.28, 0.92, 1.0, 0.99, 0.90, 0.66, 0.18, 0.02, 0.0, 0.0)
END_RADIUS = (1.0, 1.0, 0.86, 1.0, 1.0, 1.0, 0.92, 0.76, 0.48, 1.0, 1.0, 1.0)


@lru_cache(maxsize=6)
def _die_axis(i):
    centre, sweep, a, b, _, _ = BLADES[i]
    return _out_normal(centre + 0.46 * sweep, 0.5 * (a + b))


def _blade_row(row):
    s, idx, phase = row
    spread = _section(FAN, s)[0]
    raw_inner, raw_outer = _section(WIDTH, s)
    if s < BLADES[0][0]:
        y0, _, w, *_ = _lower(s)
        t = _ease(-0.350, BLADES[0][0], s)
        raw_inner = _mix(_mix(y0, w, 0.17), BLADES[0][2], t)
        raw_outer = _mix(_mix(y0, w, 0.83), BLADES[0][3], t)
    shape = BLADES[idx] if idx is not None else None
    if shape:
        raw_inner, raw_outer = shape[2:4]
        if phase in ("lip", "cap", "throat"):
            spread = shape[1]
    points = []
    fspan = (0.0, 0.0, 0.0, 0.11, 0.35, 0.61, 0.86, 0.966, 1.0, 1.0, 1.0, 1.0)
    for j, rake in enumerate(RAKE):
        x = s + spread * rake
        if phase in ("lip", "throat"):
            x += (s - shape[0]) * (END_RADIUS[j] - 1.0)
        x = max(FORE, min(AFT, x))
        yi, _, w, *_ = _lower(x)
        breadth = w - yi
        a = max(yi + 0.034 * breadth, min(w - 0.22 * breadth, raw_inner))
        b = max(a + 0.09 * breadth, min(w - 0.048 * breadth, raw_outer))
        lanes = (
            yi,
            _mix(yi, a, 0.55),
            a,
            _mix(a, b, 0.11),
            _mix(a, b, 0.35),
            _mix(a, b, 0.61),
            _mix(a, b, 0.86),
            _mix(a, b, 0.966),
            b,
            _mix(b, w, 0.44),
            _mix(b, w, 0.74),
            w,
        )
        y = lanes[j]
        # After the last pressing the narrow prong has straight transverse
        # courses. Let them follow the taper of the lower spring into the floor.
        if s > 0.714:
            land = (
                0.0,
                0.07,
                0.14,
                0.21,
                0.36,
                0.53,
                0.70,
                0.75,
                0.795,
                0.856,
                0.923,
                1.0,
            )
            y = _mix(y, _mix(yi, w, land[j]), _ease(0.714, 0.809, s))
        if shape and phase in ("lip", "cap", "throat") and 2 <= j <= 8:
            # Place the two sides of the throat across its local chord. Each
            # shoulder terminates in a half-round tool end, including a centre
            # control around the end radius; it never closes in an acute V.
            prev, nxt = max(2, j - 1), min(8, j + 1)
            span = b - a
            axis = Vector(
                (spread * (RAKE[nxt] - RAKE[prev]), span * (fspan[nxt] - fspan[prev]))
            ).normalized()
            cross = Vector((axis.y, -axis.x))
            half = shape[4] * END_RADIUS[j] * (0.77 + 0.23 * abs(axis.y))
            x = shape[0] + spread * rake
            y = _mix(a, b, fspan[j])
            if phase == "cap":
                if j in (2, 8):
                    direction = -1.0 if j == 2 else 1.0
                    cap_reach = shape[4] * 0.65
                    x += direction * axis.x * cap_reach
                    y += direction * axis.y * cap_reach
            else:
                direction = -1.0 if phase == "lip" else 1.0
                x += direction * cross.x * half
                y += direction * cross.y * half
        p = Vector((x, y, _deck_z(x, y)))
        if idx is not None and LAND[j]:
            draw = {
                "rise": 0.0010,
                "lip": 0.0022,
                "cap": -0.36 * shape[5],
                "throat": -shape[5],
                "recover": -shape[5] * 0.52,
            }[phase]
            p += _die_axis(idx) * draw * LAND[j]
        if idx is not None and j <= 4:
            radius = (0.0, 0.0005, 0.0018, 0.0010, 0.0003)[j]
            crown = {
                "rise": 0.05,
                "lip": 0.75,
                "cap": 1.0,
                "throat": 0.90,
                "recover": 0.15,
            }[phase]
            p += _die_axis(idx) * radius * crown
        points.append(p)
    return points


# The inner half of the rising undertray attaches to the forward turning
# vane. Its span narrows into the lower outgoing branch of the rear fork.
PAN = (
    (FORE, 0.553, 0.612),
    (-0.783, 0.543, 0.610),
    (-0.690, 0.532, 0.600),
    (-0.595, 0.526, 0.581),
    (-0.420, 0.524, 0.452),
    (-0.260, 0.520, 0.375),
    (-0.055, 0.518, 0.322),
    (0.185, 0.526, 0.277),
    (0.404, 0.558, 0.233),
    (0.585, 0.597, 0.205),
    (0.740, 0.618, 0.187),
    (0.899, 0.612, 0.213),
    (1.011, 0.534, 0.235),
    (AFT, 0.515, 0.249),
)


def underside_height(x, y):
    """Installed outer face of the removable sidepod's carbon undertray."""
    _, _, w, z, k, run = _lower(x)
    inner_y, inner_z = _section(PAN, x)
    deck = k + 0.10 * (z - k)
    v = _clamp((w - run - y) / max(0.001, w - run - inner_y))
    bow = 0.0055 * (1.0 - _ease(-0.63, -0.37, x)) + 0.0018
    return _mix(deck, inner_z, v) - 4.0 * bow * v * (1.0 - v)


def _roll(p):
    x = p.x
    _, _, w, z, k, run = _lower(x)
    iy, iz = _section(PAN, x)
    depth = z - k
    return [
        Vector((x, w + 0.041 * run, z - 0.39 * depth)),
        Vector((x, w - 0.33 * run, k - 0.047 * depth)),
        Vector((x, w - run, k + 0.10 * depth)),
        Vector((x, iy, iz)),
    ]


def _interior(collection, material, sign):
    """Inner surface of the carbon laminate and the upward inboard duct wall.

    From the gills the camera sees the back of the strongly incurved shoulder,
    the floor of the cooling passage, or its inboard wall. The passage itself
    stays open at both ends and discharges into the real fork.
    """
    g = _Cage(sign)
    # The bonded carbon duct starts behind the front-wheel discharge. Its
    # longitudinal stations and transverse radius are shared with the shoulder.
    stations = sorted(
        {
            _blade_row(r)[-1].x
            for r in STATIONS
            if -0.402 < r[0] < 0.950 and r[2] not in ("lip", "throat", "cap")
        }
        | {-0.392, 0.973}
    )
    rows = []
    for x in stations:
        yi, zi, w, z, k, run = _lower(x)
        py, pz = _section(PAN, x)
        d = z - k
        taper = 1.0 - _ease(0.850, 1.010, x)
        gauge = 0.0035 + 0.0035 * taper
        bed = w - run
        mid = _mix(bed, py, 0.49)
        p = [
            (w - 0.18 * run, z - 0.10 * d),
            (w - 0.035 * run - gauge, z - 0.41 * d),
            (w - 0.37 * run - gauge, k + 0.09 * d + gauge),
            (bed - 0.003, k + 0.14 * d + gauge),
            (mid, underside_height(x, mid) + 1.8 * gauge),
            (py + 0.008, pz + 1.8 * gauge),
            (py + 0.006, pz + 1.8 * gauge + 0.018 * taper),
            (py + 0.014 * taper, _mix(pz + gauge, zi - 0.025, 0.88 * taper)),
        ]
        # The inboard carbon wall carries the upper outlet and screens the
        # rear wheel bay. Keep its top below the silver mould throughout.
        rise = _ease(0.30, 0.54, x) * (1.0 - _ease(0.850, 0.990, x))
        if rise:
            deck = Vector((x, yi, zi))
            pocket = _web(x, deck)
            wall = min(py + 0.010, min(point.y for point in pocket) - 0.025)
            p[-1] = (
                _mix(p[-1][0], wall, rise),
                _mix(p[-1][1], outer_coedge(x).z - 0.022, rise),
            )
        if x > 0.77:
            # The floor and both edges of its vertical separator turn around
            # the reverse-curved lower tongue together.
            rim = _web(x, Vector((x, yi, zi)))
            envelope = min(vertex.y for vertex in rim) - 0.031
            slip = _ease(0.77, 0.85, x)
            for j in (5, 6, 7):
                y, h = p[j]
                p[j] = (_mix(y, min(y, envelope - 0.001 * (j - 5)), slip), h)
        rows.append([g.vertex(Vector((x, y, h))) for y, h in p])
    for a, b in zip(rows, rows[1:]):
        for j in range(len(a) - 1):
            g.face((a[j + 1], b[j + 1], b[j], a[j]))
    side = "R" if sign > 0 else "L"
    return g.object(
        collection,
        [material],
        name="Inner carbon duct laminate " + side,
        levels=1,
        primary=False,
    )


def _bezier(a, b, c, d, t):
    s = 1 - t
    return s * s * s * a + 3 * s * s * t * b + 3 * s * t * t * c + t * t * t * d


def _web(s, lower):
    u = outer_coedge(s)
    tangent = seat_tangent(s)
    span = (u - lower).length
    # The first strip has exactly the tangent of the physical clamshell at
    # the shared boundary. No false crease is added before the pocket opens.
    simple = [
        _bezier(
            u,
            u + tangent * (span * 0.28),
            lower - Vector((0, 1.0, -0.18)) * (span * 0.27),
            lower,
            t,
        )
        for t in (0.0, 0.12, 0.27, 0.43, 0.58, 0.76, 1.0)
    ]
    if s <= 0.160:
        return simple
    t = _ease(0.160, 0.480, s)
    draw = _section(DRAW, s)[0]
    height = u.z - lower.z
    handle = min(0.028, max(0.004, 0.09 * span))
    free = [
        u,
        u + tangent * handle,
        Vector((s, u.y + 0.28 * handle - 0.06 * draw, u.z - 0.22 * height)),
        Vector((s, _mix(u.y, lower.y, 0.30) - 0.22 * draw, u.z - 0.48 * height)),
        Vector((s, _mix(u.y, lower.y, 0.56) - 0.40 * draw, u.z - 0.68 * height)),
        Vector((s, lower.y - 0.65 * draw, lower.z + 0.12 * height)),
        lower,
    ]
    # The two free edges separate toward the rear wheelhouse and the floor.
    f = _ease(0.715, 0.845, s)
    if f:
        yu, zu = _section(UPPER_CUT, s)
        yl, zl = _section(LOWER_CUT, s)
        roof = Vector((s, yu, zu))
        sill = Vector((s, min(yl, lower.y - 0.016), max(zl, lower.z + 0.009)))
        free[2] = free[2].lerp(Vector((s, _mix(u.y, yu, 0.38), _mix(u.z, zu, 0.36))), f)
        free[3] = free[3].lerp(roof, f)
        turn = roof.lerp(sill, 0.48)
        turn.x -= 0.010
        turn.y -= 0.018
        turn.z += 0.006
        free[4] = free[4].lerp(turn, f)
        free[5] = free[5].lerp(sill, f)
    # The casting continues into the actual rear-wheel jamb. Its final
    # transverse section is shared with the housing on the other side of the
    # parting plane and the lower branch terminates independently below.
    closing = _ease(0.955, AFT, s)
    if closing:
        heel = Vector((s, 0.960, 0.290))
        for j, frac in enumerate((0.0, 0.05, 0.465, 1.0)):
            q = u.lerp(heel, frac)
            q.y += 0.007 * sin(pi * frac)
            free[j] = free[j].lerp(q, closing)
    return [a.lerp(b, t) for a, b in zip(simple, free)]


class _Cage:
    def __init__(self, sign):
        self.sign = sign
        self.verts = []
        self.faces = []
        self.material = []

    def vertex(self, p):
        self.verts.append((p.x, self.sign * p.y, p.z))
        return len(self.verts) - 1

    def face(self, ids, material=0):
        self.faces.append(tuple(ids if self.sign > 0 else reversed(ids)))
        self.material.append(material)

    def object(self, collection, mats, name=None, levels=2, primary=True):
        side = "R" if self.sign > 0 else "L"
        mesh = bpy.data.meshes.new(name or ("Sidepod formed sections " + side))
        # The fork takes out one vertex course at the outlet. Compact the
        # active controls so the editable master contains no loose vertices.
        active = sorted({i for f in self.faces for i in f})
        index = {v: i for i, v in enumerate(active)}
        self.active = index
        mesh.from_pydata(
            [self.verts[i] for i in active],
            [],
            [tuple(index[i] for i in f) for f in self.faces],
        )
        mesh.update()
        obj = bpy.data.objects.new(
            name or ("Sidepod • formed louvres and bifurcated housing " + side), mesh
        )
        collection.objects.link(obj)
        for m in mats:
            mesh.materials.append(m)
        for face, mat in zip(mesh.polygons, self.material):
            face.material_index = mat
            face.use_smooth = True
        sub = obj.modifiers.new("Catmull-Clark • forming tool", "SUBSURF")
        sub.subdivision_type = "CATMULL_CLARK"
        sub.levels = levels
        sub.render_levels = levels
        sub.use_limit_surface = True
        sub.boundary_smooth = "PRESERVE_CORNERS"
        if primary:
            obj["Role"] = "Formed sidepod laminate"
            obj["rb17CoachworkCage"] = True
            obj["construction"] = (
                "Continuous quad cage. Six formed apertures, cooling-bay vent and open rear fork."
            )
        obj["rb17WheelClearance"] = True
        return obj


def pressing(sign):
    g = _Cage(sign)
    grid = []
    removed = {}
    number = len(STATIONS)
    for row in STATIONS:
        s = row[0]
        deck = _blade_row(row)
        web = _web(s, deck[0])
        # The small upper extractor is in the recessed wall, above the bank
        # of six deck pressings. Its two ends are rounded in that wall's plane.
        vector = web[3] - web[2]
        span = max(0.0001, vector.length)
        phase = np.clip((s - 0.578) / (0.783 - 0.578), 0.0, 1.0)
        half = (0.0012 + 0.0068 * np.sqrt(max(0.0, np.sin(np.pi * phase)))) / span
        half = min(0.14, half)
        f = 0.73
        lanes = [
            web[2] + vector * q
            for q in (f - half - 0.035, f - half, f + half, f + half + 0.035)
        ]
        cross = web[:3] + lanes + web[3:-1] + deck + _roll(deck[-1])
        grid.append([g.vertex(p) for p in cross])
    # Identify apertures topologically. Their borders are shared with the
    # parent shell and turn back into the open cooling passage.
    for i, (s, idx, phase) in enumerate(STATIONS[:-1]):
        if phase == "lip":
            removed["louvre " + str(idx)] = {
                (k, j) for k in (i, i + 1) for j in range(12, 18)
            }
    removed["upper extractor"] = {
        (i, 4) for i, r in enumerate(STATIONS[:-1]) if 0.578 <= r[0] < 0.783
    }
    removed["fork"] = {
        (i, j) for i, r in enumerate(STATIONS[:-1]) if r[0] >= 0.860 for j in (7, 8)
    }
    absent = set().union(*removed.values())
    for i in range(number - 1):
        for j in range(len(grid[0]) - 1):
            if (i, j) not in absent and not (STATIONS[i][0] < FRONT_FRAMES[-1] and j < 10):
                g.face(
                    [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]],
                    1 if j == len(grid[0]) - 2 else 0,
                )

    # Fold narrow support and gauge courses from the existing control edge.
    # They remain welded to the deck through subdivision and export.
    used = {v for face in g.faces for v in face}
    for name, cells in removed.items():
        boundary = set()
        for i, j in cells:
            corners = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            for a, b in zip(corners, corners[1:] + corners[:1]):
                if (b, a) in boundary:
                    boundary.remove((b, a))
                else:
                    boundary.add((a, b))
        edges = [
            (a, b)
            for a, b in boundary
            if grid[a[0]][a[1]] in used and grid[b[0]][b[1]] in used
        ]
        # The trailing fork exits into the wheelhouse. Leave its end open.
        edges = [(a, b) for a, b in edges if not a[0] == b[0] == number - 1]
        coords = {q: Vector(g.verts[grid[q[0]][q[1]]]) for edge in edges for q in edge}
        previous = {q: grid[q[0]][q[1]] for q in coords}
        for setback, gauge, mat in (
            (0.00045, 0.00050, 0),
            (0.00135, 0.0022, 0),
            (0.00210, 0.0060, 2),
        ):
            row = {}
            for (i, j), p in coords.items():
                chord = Vector(g.verts[grid[min(i + 1, number - 1)][j]]) - Vector(
                    g.verts[grid[max(0, i - 1)][j]]
                )
                cross = Vector(g.verts[grid[i][min(j + 1, len(grid[i]) - 1)]]) - Vector(
                    g.verts[grid[i][max(j - 1, 0)]]
                )
                normal = chord.cross(cross).normalized() * sign
                incoming = next((a for a, b in edges if b == (i, j)), (i, j))
                outgoing = next((b for a, b in edges if a == (i, j)), (i, j))
                tangent = (coords[outgoing] - coords[incoming]).normalized()
                inward = normal.cross(tangent) * sign
                z = gauge
                if name.startswith("louvre") and gauge > 0.005:
                    die = BLADES[int(name.split()[-1])]
                    z += (
                        0.012
                        * _ease(die[2] + 0.005, die[2] + 0.04, abs(p.y))
                        * (1.0 - _ease(die[3] - 0.04, die[3], abs(p.y)))
                        * max(0.0, inward.x)
                    )
                q = p + setback * inward - z * normal
                row[i, j] = len(g.verts)
                g.verts.append(tuple(q))
            for a, b in edges:
                g.face([previous[a], previous[b], row[b], row[a]], mat)
            previous = row
    return g, grid
