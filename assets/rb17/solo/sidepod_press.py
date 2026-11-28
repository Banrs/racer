"""2026 RB17 formed composite sidepod cassette, in metres.

The forward shoulder shares its control edge with the fender. The outer deck, louvre lands,
rolled sill, recess, housing return and fork share control edges. Six louvres
open through the descending deck. A separate slot opens through the upper
face above the rear fork.
"""

from functools import lru_cache
from math import cos, pi, sin
from mathutils import Vector
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import (
    BSpline,
    CubicHermiteSpline,
    PchipInterpolator,
)
from lighting import new_part

_seats = json.loads(Path(__file__).with_name("sidepod-seats.json").read_text())


def _cubic(name):
    data = _seats[name]
    return BSpline(data["knots"], data["controls"], 3)


_rail = _cubic("breadthAndTangentAngle")
_ledge = np.asarray(_seats["upperLedgeXZMetres"])
_pitch = np.diff(_ledge[:, 1])[0] / np.diff(_ledge[:, 0])[0]
_fore_height, _aft_height = _cubic("foreHeight"), _cubic("aftHeight")


@lru_cache(maxsize=8192)
def seat_section(x):
    if x < _ledge[0, 0]:
        z = _fore_height(x)
    elif x > _ledge[1, 0]:
        z = _aft_height(x)
    else:
        z = _ledge[0, 1] + (x - _ledge[0, 0]) * _pitch
    return float(_rail(x)[0]), float(z)


def outer_coedge(x):
    return Vector((x, *seat_section(x)))


def seat_tangent(x):
    angle = float(_rail(x)[1])
    return Vector((0, cos(angle), sin(angle)))


FORE, AFT = -0.889, 1.070
# These front frame stations continue through the painted clamshell and its
# outer shoulder. Each station has a single shared top vertex at the joint.
FRONT_FRAMES = (
    FORE,
    -0.850,
    -0.780,
    -0.700,
    -0.610,
    -0.520,
    -0.420,
    -0.360,
    -0.300,
    -0.180,
)
# Longitudinal sections. Full breadth of the louvred mould, top of its outer
# roll, keel height, radial distance from shoulder to sill tangent, in metres.
SECTIONS = (
    (FORE, 0.968, 0.629, 0.619, 0.014),
    (-0.780, 0.891, 0.626, 0.611, 0.024),
    (-0.680, 0.829, 0.637, 0.615, 0.036),
    (-0.580, 0.800, 0.640, 0.613, 0.052),
    (-0.450, 0.815, 0.626, 0.601, 0.074),
    (-0.300, 0.844, 0.594, 0.555, 0.094),
    (-0.150, 0.866, 0.551, 0.460, 0.108),
    (0.035, 0.887, 0.491, 0.350, 0.116),
    (0.235, 0.891, 0.423, 0.257, 0.114),
    (0.435, 0.884, 0.348, 0.205, 0.106),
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
# The outboard arch, the inner lip, the back of the tunnel and its lower
# blade have separate three-dimensional control polygons in the mould.
_vault = _seats["vault"]
_vault_rails = BSpline(_vault["knots"], _vault["controlSections"], 3)
SHELF_PLANE = np.array(_vault["shelfPlane"])
HOUSING_ROLL_M = _vault["upperRollRadiusM"]
FORK_START = 0.864
ROOF_COURSE, SILL_COURSE, DECK_COURSE = 15, 21, 25
# Cross section through the actual tool; all interior knots have multiplicity one.
_v_knots = np.r_[np.zeros(4), np.arange(1, 17), np.full(4, 17)]
_v_basis = BSpline(_v_knots, np.eye(20), 3)
_v_samples = np.array(
    [
        0,
        0.24,
        0.55,
        1.0,
        1.6,
        2.3,
        3.05,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
        9.7,
        10.35,
        11.0,
        11.45,
        11.97,
        12.50,
        13.05,
        13.55,
        14.0,
        14.65,
        15.4,
        16.2,
        17.0,
    ]
)
_section_basis = _v_basis(_v_samples)


def _mix(a, b, f):
    return a * (1 - f) + b * f


def _clamp(t):
    return min(1.0, max(0.0, t))


def _ease(a, b, x):
    t = _clamp((x - a) / (b - a))
    return t**3 * (10 + t * (-15 + 6 * t))


@lru_cache(maxsize=None)
def _section_curve(rows):
    table = np.asarray(rows)
    x, values = table[:, 0], table[:, 1:]
    slopes = PchipInterpolator(x, values)(x, 1)
    slopes[0] = (values[1] - values[0]) / (x[1] - x[0])
    slopes[-1] = (values[-1] - values[-2]) / (x[-1] - x[-2])
    return CubicHermiteSpline(x, values, slopes)


@lru_cache(maxsize=12000)
def _section(rows, x):
    return _section_curve(rows)(np.clip(x, rows[0][0], rows[-1][0]))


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
            0.805,
            0.821,
            0.837,
            0.851,
            FORK_START,
            0.878,
            0.895,
            0.910,
            0.933,
            0.955,
            0.976,
            1.000,
            1.040,
            AFT,
        )
    )
    return tuple(sorted(rows, key=lambda row: row[0]))


STATIONS = _stations()
COEDGE_STATIONS = tuple(r[0] for r in STATIONS)


def _draft_lower(x):
    w, shoulder, keel, roll = _section(SECTIONS, x)
    upper = outer_coedge(x)
    y0 = upper.y + (w - upper.y) * 0.055
    z0 = upper.z - _section(DROP, x)[0]
    if x > 0.160:
        y, z = _section(BRANCH, x)
        t = _ease(0.160, 0.302, x)
        y0, z0 = _mix(y0, y, t), _mix(z0, z, t)
    return y0, z0, w, shoulder, keel, roll


def _longitudinal(field):
    # Common cubic basis includes the exact straight-ledge joins. Collocation
    # converts the authored sections once into one tensor-product control net.
    interior = np.unique(
        np.r_[
            _rail.t,
            _fore_height.t,
            _aft_height.t,
            _vault_rails.t,
            -0.18,
            0.16,
            0.302,
            0.39,
            0.78,
            0.855,
        ]
    )
    interior = interior[(interior > FORE + 0.001) & (interior < AFT - 0.001)]
    knots = np.r_[[FORE] * 4, interior, [AFT] * 4]
    n = len(knots) - 4
    greville = np.array([np.mean(knots[i + 1 : i + 4]) for i in range(n)])
    samples = np.asarray([field(float(x)) for x in greville])
    basis = BSpline.design_matrix(greville, knots, 3).toarray()
    controls = np.linalg.solve(basis, samples.reshape(n, -1)).reshape(samples.shape)
    return BSpline(knots, controls, 3)


@lru_cache(maxsize=1)
def _lower_tool():
    return _longitudinal(_draft_lower)


@lru_cache(maxsize=12000)
def _lower(x):
    return _lower_tool()(float(x))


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
        slope = tangent.z / max(0.10, tangent.y)
        outer_slope = _mix(slope - 0.18, -0.14, _ease(-0.520, -0.300, x))
        s = 1 - t
        joined = (
            (1 + 2 * t) * s * s * z0
            + t * t * (3 - 2 * t) * shoulder
            + across_width * t * s * (s * slope - outer_slope * t)
        )
        z = _mix(joined, z, _ease(0.055, 0.245, x))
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
    # One continuous turn connects the deck tangent to the sill and undertray.
    start = Vector((x, w, z))
    end = Vector((x, w - run, k + 0.10 * depth))
    dy = 0.0003
    deck_slope = (_deck_z(x, w) - _deck_z(x, w - dy)) / dy
    pan_slope = (underside_height(x, end.y) - underside_height(x, end.y - dy)) / dy
    # Two cubic arcs share the vertical tangent at the broadest point.
    round_width = min(0.18 * run, 0.28 * depth)
    nose = Vector((x, w + round_width, z - 0.36 * depth))
    c1 = start + Vector((0, 0.70 * round_width, 0.70 * round_width * deck_slope))
    c2 = nose + Vector((0, 0, 0.18 * depth))
    c3 = nose - Vector((0, 0, 0.47 * depth))
    c4 = end + Vector((0, 0.40 * run, 0.40 * run * pan_slope))
    return [
        _bezier(start, c1, c2, nose, 0.55),
        nose,
        _bezier(nose, c3, c4, end, 0.35),
        _bezier(nose, c3, c4, end, 0.70),
        end,
        Vector((x, iy, iz)),
    ]


def inner_duct(collection, material, sign, skin):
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
        # The inboard wall carries the upper outlet and screens the wheel bay.
        wall_height = p[-1][1]
        rise = _ease(0.30, 0.54, x) * (1.0 - _ease(0.850, 0.990, x))
        if rise:
            pocket = _web(x)
            wall = min(py + 0.010, min(point.y for point in pocket) - 0.025)
            p[-1] = (_mix(p[-1][0], wall, rise), wall_height)
        if x > 0.77:
            # The floor and both edges of its vertical separator turn around
            # the reverse-curved lower tongue together.
            rim = _web(x)
            envelope = min(vertex.y for vertex in rim) - 0.031
            slip = _ease(0.77, 0.85, x)
            for j in (5, 6, 7):
                y, h = p[j]
                p[j] = (_mix(y, min(y, envelope - 0.001 * (j - 5)), slip), h)
        if rise:
            # The cover slopes towards the wheel. The ceiling above the duct
            # is at the inboard wall, well below the outboard cassette seat.
            y = p[-1][0]
            roof, normal, _, _ = skin.ray_cast((x, sign * y, 1.45), (0, 0, -1))
            if roof is not None and roof.z > p[-2][1]:
                clearance = 0.012 / max(0.4, abs(normal.z))
                p[-1] = (y, _mix(wall_height, roof.z - clearance, rise))
        rows.append([g.vertex(Vector((x, y, h))) for y, h in p])
    for a, b in zip(rows, rows[1:]):
        for j in range(len(a) - 1):
            g.face((a[j + 1], b[j + 1], b[j], a[j]))
    side = "R" if sign > 0 else "L"
    duct = new_part(
        "Inner carbon duct laminate " + side,
        g.verts,
        g.faces,
        [material],
        collection,
        level=1,
    )
    duct.modifiers[0].boundary_smooth = "PRESERVE_CORNERS"
    duct["rb17WheelClearance"] = True
    return duct


def _bezier(a, b, c, d, t):
    s = 1 - t
    return s * s * s * a + 3 * s * s * t * b + 3 * s * t * t * c + t * t * t * d


def shelf_height(x, y):
    """Height of the underside of the extractor shelf in the body coordinate system."""
    dx, dy, offset = SHELF_PLANE
    return dx * x + dy * y + offset


def _turn(left, edge, right, reach):
    # A regular cubic B-spline at its central knot has weights 1:4:1.
    # Set its two adjacent controls along the physical incoming/outgoing faces.
    a, b = left - edge, right - edge
    run = min(reach, 0.34 * a.length, 0.34 * b.length)
    a, b = edge + run * a.normalized(), edge + run * b.normalized()
    return a, (6 * edge - a - b) / 4, b


def _draft_section(s):
    """Transverse controls of the continuous cubic sidepod loft, in metres."""
    lower = Vector((s, *_lower(s)[:2]))
    top = outer_coedge(s)
    tangent = seat_tangent(s)
    down = Vector((0, tangent.z, -tangent.y))
    rail = [Vector(p) for p in _vault_rails(np.clip(s, 0.15, AFT))]
    outer, lip, wall_top, wall_foot = rail
    # A constant section along the visible edge. The first three controls
    # continue the planar bearing with zero transverse curvature at the joint.
    r = HOUSING_ROLL_M
    after_roll = top + r * (0.05 * tangent + 1.9 * down)
    a, crown, b = _turn(after_roll, outer, lip, 0.027)
    c, nose, d = _turn(b, lip, wall_top, 0.031)
    # The broad shelf runs into the rounded inner opening. Behind its free
    # edge the wall has its own depth and continues down to the lower blade.
    h = 0.0003
    y = lower.y
    z0 = _deck_z(s, y)
    zp, zm = _deck_z(s, y + h), _deck_z(s, y - h)
    slope, curvature = (zp - zm) / (2 * h), (zp + zm - 2 * z0) / (h * h)
    gauge = min(0.012, max(0.001, (lower - wall_foot).length * 0.13))
    first = lower - gauge * Vector((0, 1, slope))
    second = 3 * first - 2 * lower + Vector((0, 0, 3 * gauge * gauge * curvature))
    cage = [
        top,
        top + 0.24 * r * tangent,
        top + 0.72 * r * tangent,
        top + r * (1.11 * tangent + 0.48 * down),
        top + r * (1.03 * tangent + 1.45 * down),
        after_roll,
        a,
        crown,
        b,
        c,
        nose,
        d,
        wall_top,
        wall_top.lerp(wall_foot, 0.24),
        wall_top.lerp(wall_foot, 0.59),
        wall_foot,
        wall_foot.lerp(second, 0.50),
        second,
        first,
        lower,
    ]
    # Ahead of the recess the same clamshell cross section meets the two
    # physical bearings. The transition terminates with zero slope and curvature.
    if s < 0.41:
        weight = _ease(0.15, 0.41, s)
        span = (top - lower).length
        for i, u in enumerate(
            np.mean([_v_knots[k : k + 3] for k in range(1, 21)], axis=1) / 17
        ):
            fore = _bezier(
                top,
                top + 0.28 * span * tangent,
                lower - Vector((0, 1, -0.18)) * (0.27 * span),
                lower,
                float(u),
            )
            cage[i] = fore.lerp(cage[i], weight)
    return np.asarray(cage)


@lru_cache(maxsize=1)
def _tool():
    return _longitudinal(_draft_section)


def _web(s):
    # Trim the *evaluated* wall along the independent inner aperture. The
    # tool surface and its normal field do not move when its trim line moves.
    controls = _tool()(float(s))
    points = _section_basis @ controls
    if 0.819 < s < 0.905:
        taper = _ease(0.819, FORK_START, s) * (1 - _ease(FORK_START, 0.905, s))
        for i in range(ROOF_COURSE + 1, SILL_COURSE):
            a = (i - ROOF_COURSE) / (SILL_COURSE - ROOF_COURSE)
            points[i] = _section_basis[i] @ _tool()(
                float(s - 0.013 * taper * sin(pi * a))
            )
    return [Vector(p) for p in points]


def mounting_return(section, course, s):
    """Turn the short bond flange back under the deck at its cassette seat."""
    start = 32 - course
    tangent = np.asarray(seat_tangent(s))
    down = np.array([0, tangent[2], -tangent[1]])
    seat = section[start - 1].copy()
    for j, u in enumerate(np.linspace(0, 1, len(section) - start)):
        # Fold through the 3 mm gauge and tuck the bonding land under the lid.
        section[start + j] = (
            seat + (0.003 + 0.002 * u) * down - (0.002 + 0.014 * u) * tangent
        )
    return section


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


def pressing(sign):
    g = _Cage(sign)
    grid = []
    removed = {}
    number = len(STATIONS)
    for row in STATIONS:
        s = row[0]
        deck = _blade_row(row)
        web = _web(s)
        cross = [*web[:-1], *deck, *_roll(deck[-1])]
        grid.append([g.vertex(p) for p in cross])
    # Identify apertures topologically. Their borders are shared with the
    # parent shell and turn back into the open cooling passage.
    for i, (s, idx, phase) in enumerate(STATIONS[:-1]):
        if phase == "lip":
            removed["louvre " + str(idx)] = {
                (k, j)
                for k in (i, i + 1)
                for j in range(DECK_COURSE + 2, DECK_COURSE + 8)
            }
    removed["fork"] = {
        (i, j)
        for i, r in enumerate(STATIONS[:-1])
        if r[0] >= FORK_START
        for j in range(ROOF_COURSE, SILL_COURSE)
    }
    absent = set().union(*removed.values())
    for i in range(number - 1):
        for j in range(len(grid[0]) - 1):
            if (i, j) not in absent and not (
                STATIONS[i][0] < FRONT_FRAMES[-1] and j < DECK_COURSE
            ):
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
