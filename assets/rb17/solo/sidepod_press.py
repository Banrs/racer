"""2026 RB17 formed composite sidepod cassette, in metres.

The forward shoulder shares its control edge with the fender. The outer deck, louvre lands,
rolled sill, recess, housing return and fork share control edges. Six louvres
open through the descending deck. A separate slot opens through the upper
face above the rear fork.
"""

from functools import lru_cache
from math import asin, atan2, cos, pi, sin, tan
from mathutils import Vector
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import (
    BSpline,
    CubicHermiteSpline,
    PchipInterpolator,
)
from scipy.optimize import brentq
from lighting import new_part

_seats = json.loads(Path(__file__).with_name("sidepod-seats.json").read_text())


def _cubic(name):
    data = _seats[name]
    return BSpline(data["knots"], data["controls"], 3)


_rail = _cubic("breadthAndTangentAngle")
_ledge = np.asarray(_seats["upperLedgeXZMetres"])
_pitch = np.diff(_ledge[:, 1])[0] / np.diff(_ledge[:, 0])[0]
_fore_height = _cubic("foreHeight")
_contour = _cubic("housingContour")
_aft_roll = _seats["aftLowerRollover"]


@lru_cache(maxsize=8192)
def seat_section(x):
    if x < _ledge[0, 0]:
        z = _fore_height(x)
    else:
        straight = _ledge[0, 1] + (x - _ledge[0, 0]) * _pitch
        q = x - _aft_roll["originXMetres"]
        sweep = _aft_roll["heightMetres"] + q * (
            _aft_roll["slope"] + 0.5 * q * _aft_roll["heightSecondDerivativePerM"]
        )
        z = _mix(
            straight, sweep, _ease(_ledge[0, 0], _aft_roll["fullSectionAtXMetres"], x)
        )
    return float(_rail(x)[0]), float(z)


def contour_position(x):
    """Breadth and elevation of the rising painted shoulder."""
    return _contour(x)


# One cubic sheet crosses the elevated shoulder and runs to the lower roll.
# Its final controls carry the tangent of the extractor wall.
_band_knots = np.r_[np.zeros(4), np.arange(1, 7), np.full(4, 7)]
_band_basis = BSpline(_band_knots, np.eye(10), 3)


def housing_contour(x):
    outer = np.asarray(outer_coedge(x))
    lip = outer - 0.012 * np.asarray(seat_tangent(x))
    if x <= FRONT_FRAMES[-1]:
        return _mix(lip, np.r_[x, _contour(x)], _ease(-0.45, FRONT_FRAMES[-1], x))
    return np.r_[x, _contour(x)]


# How the painted deck breaks over its crest. The crest is a crisp line in the plan and
# side photographs with a flat facet below it: the handles of the crest are short, and
# the skin leaves the crest almost along the facet.
CREST_HANDLE_M = 0.020
CREST_BREAK = 0.42


# Aft of the door the painted deck ends at its crest in a step: a near-vertical wall
# directly under the crest, a concave corner and a shelf out to the outer edge. From
# behind, the crest is the silhouette of the shell; a rounded shoulder would stand
# proud of it.
STEP_FADE = (0.30, 0.45)  # stations over which the step replaces the rounded section
WALL_DRAFT = 0.07  # radians by which the wall leans outward as it drops
STEP_CORNER_M = 0.012  # length of each leg taken up by the concave corner


def _step_section(crest, end, slope):
    """The stepped section from the crest to the outer edge as a function of s in [0, 1]."""
    wall = np.array([0.0, sin(WALL_DRAFT), -cos(WALL_DRAFT)])
    shelf = np.array([0.0, 1.0, slope]) / np.hypot(1.0, slope)
    drop = (crest[2] - end[2] - slope * (crest[1] - end[1])) / (
        cos(WALL_DRAFT) + slope * sin(WALL_DRAFT)
    )
    corner = crest + drop * wall
    if drop < 0.008 or end[1] - corner[1] < 0.008:
        return None  # the crest does not stand clear of the shelf here
    leg = min(STEP_CORNER_M, 0.4 * drop, 0.4 * np.linalg.norm(end - corner))
    a, b = corner - leg * wall, corner + leg * shelf

    def point(s):
        if s <= 1 / 3:
            return _mix(crest, a, 3 * s)
        if s <= 1 / 2:
            t = 6 * (s - 1 / 3)
            return (1 - t) ** 2 * a + 2 * t * (1 - t) * corner + t * t * b
        return _mix(b, end, 2 * s - 1)

    return point


def housing_deck(x, root, slope, fraction):
    end = np.asarray(outer_coedge(x))
    tangent = seat_tangent(x)
    offset = np.array([0, 1, tangent.z / tangent.y])
    crest = housing_contour(x)
    root = np.asarray(root, float)
    start_y = root[1]
    shortened = start_y > crest[1] - 0.010
    if shortened:
        root = np.array([x, crest[1] - 0.055, crest[2] + 0.004])
    span = end[1] - crest[1]
    handle = min(CREST_HANDLE_M, 0.18 * span, 0.17 * (crest[1] - root[1]))
    top_tangent = np.array([0, 1, -0.09 - 0.20 * _ease(0.60, 1.02, x)])
    crossfall = (end - crest) / span
    inward = crest - handle * top_tangent
    outward = crest + handle * _mix(top_tangent, crossfall, CREST_BREAK)
    # The limit of a uniform cubic at the middle knot has weights 1:4:1.
    middle = (6 * crest - inward - outward) / 4
    root_handle = min(0.055, 0.21 * (crest[1] - root[1]))
    a = root + root_handle * np.array([0, 1, slope])
    fin = end - 0.105 * span * offset
    entry = 3 * fin - 2 * end
    controls = np.array(
        [
            root,
            a,
            _mix(a, inward, 0.57),
            inward,
            middle,
            outward,
            _mix(outward, entry, 0.5),
            entry,
            fin,
            end,
        ]
    )
    start = 0.0
    if shortened:
        stop = max(root[1], min(end[1], start_y))
        start = brentq(lambda u: (_band_basis(u) @ controls)[1] - stop, 0, 7)
    u = start + (7 - start) * np.asarray(fraction, float)
    section = _band_basis(u) @ controls
    share = _ease(*STEP_FADE, x)
    step = _step_section(crest, end, tangent.z / tangent.y) if share > 0 and not shortened else None
    if step is not None:
        rows, at = np.atleast_2d(section), np.atleast_1d(u)  # one point or a whole section
        for k in np.flatnonzero(at > 3.0 + 1e-9):
            rows[k] = _mix(rows[k], step((at[k] - 3.0) / 4.0), share)
        section = rows.reshape(section.shape)
    return section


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
# Longitudinal sections of the exposed side. X, maximum half-breadth,
# elevation at the outer deck, deck setback from maximum breadth, and the
# Y/Z of the painted return into the carbon pan. All dimensions are metres.
SECTIONS = (
    (FORE, 0.970, 0.629, 0.003, 0.954, 0.620),
    (-0.780, 0.889, 0.626, 0.004, 0.854, 0.605),
    (-0.680, 0.827, 0.637, 0.006, 0.751, 0.580),
    (-0.580, 0.799, 0.640, 0.007, 0.674, 0.531),
    (-0.450, 0.811, 0.626, 0.008, 0.644, 0.438),
    (-0.320, 0.836, 0.600, 0.009, 0.670, 0.384),
    (-0.150, 0.864, 0.551, 0.010, 0.727, 0.350),
    (0.035, 0.892, 0.491, 0.011, 0.780, 0.313),
    (0.200, 0.900, 0.436, 0.013, 0.806, 0.278),
    (0.380, 0.889, 0.370, 0.013, 0.811, 0.239),
    (0.500, 0.868, 0.323, 0.013, 0.799, 0.213),
    (0.600, 0.840, 0.286, 0.013, 0.775, 0.192),
    (0.740, 0.816, 0.248, 0.012, 0.766, 0.180),
    (0.838, 0.798, 0.252, 0.010, 0.765, 0.197),
    (0.905, 0.779, 0.262, 0.009, 0.731, 0.230),
    (0.950, 0.748, 0.278, 0.008, 0.692, 0.254),
    (1.005, 0.686, 0.280, 0.006, 0.640, 0.256),
    (AFT, 0.609, 0.264, 0.004, 0.581, 0.241),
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
# The outboard arch, the inner lip, the back of the tunnel and its lower
# blade have separate three-dimensional control polygons in the mould.
_vault = _seats["vault"]
_vault_rails = BSpline(_vault["knots"], _vault["controlSections"], 3)
SHELF_PLANE = np.array(_vault["shelfPlane"])
HOUSING_ROLL_M = _vault["upperRollRadiusM"]
WHEELHOUSE_ROLL_M = _vault["wheelhouseRollRadiusM"]
SHOULDER_SPANS = tuple(_seats["shoulderFrameSpans"])
FORK_START = 0.864
ROOF_COURSE, SILL_COURSE, DECK_COURSE = 12, 18, 22
# Cross section through the actual tool; all interior knots have multiplicity one.
_v_knots = np.r_[np.zeros(4), np.arange(1, 17), np.full(4, 17)]
_v_basis = BSpline(_v_knots, np.eye(20), 3)
_v_samples = np.array(
    [
        0,
        0.43,
        1.0,
        1.7,
        2.5,
        3.5,
        4.8,
        6.0,
        7.0,
        8.0,
        9.0,
        10.0,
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


def _draft_lower(x):
    beam, shoulder, setback, heel_y, heel_z = _section(SECTIONS, x)
    w = beam - setback
    upper = outer_coedge(x)
    y0 = upper.y + (w - upper.y) * 0.055
    z0 = upper.z - _section(DROP, x)[0]
    if x > 0.160:
        y, z = _section(BRANCH, x)
        t = _ease(0.160, 0.302, x)
        y0, z0 = _mix(y0, y, t), _mix(z0, z, t)
    return y0, z0, w, shoulder, beam, heel_y, heel_z


def _longitudinal(field):
    # Common cubic basis includes the exact straight-ledge joins. Collocation
    # converts the authored sections once into one tensor-product control net.
    interior = np.unique(
        np.r_[
            _rail.t,
            _fore_height.t,
            _contour.t,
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
    y0, z0, w, shoulder, *_ = _lower(x)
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
    """Outer face of the carbon pan between its two physical bearings."""
    _, _, _, _, _, edge_y, edge_z = _lower(x)
    inner_y, inner_z = _section(PAN, x)
    v = _clamp((edge_y - y) / (edge_y - inner_y))
    return _mix(edge_z, inner_z, v) - 0.0036 * v * (1 - v)


# One cubic section runs from the upper tangent through maximum breadth,
# around the painted underside and into the carbon pan. The interior knots
# are simple; equal neighbouring Y ordinates give a vertical tangent at beam.
_roll_knots = np.r_[np.zeros(4), np.arange(1, 8), np.full(4, 8)]
_roll_basis = BSpline(_roll_knots, np.eye(11), 3)
_roll_samples = _roll_basis([0.75, 1.4, 2, 2.7, 3.5, 4.3, 5.1, 6, 6.9, 8])
_ROLL_PAINT_EDGE = 8


def _draft_roll(x):
    _, _, w, z, beam, yb, zb = _lower(x)
    yi, zi = _section(PAN, x)
    deck = np.array([w, z])
    end = np.array([yb, zb])
    pan = np.array([yi, zi])
    h = 0.0003
    zp, zm = _deck_z(x, w + h), _deck_z(x, w - h)
    z = _deck_z(x, w)
    deck[1] = z
    slope, curvature = (zp - zm) / (2 * h), (zp + zm - 2 * z) / (h * h)
    setback = beam - w
    step = 0.24 * setback
    first = deck + step * np.array([1, slope])
    second = 3 * first - 2 * deck + [0, 3 * step * step * curvature]
    depth = z - zb
    # The blue side face descends directly from the rolled deck. Its two
    # bearings are measured in plan and in the two side elevations.
    max_point = np.array([beam, z - min(0.18 * depth, 0.80 * setback)])
    exit_point = np.array([second[0], max_point[1] - 1.7 * (z - max_point[1])])
    round_control = (6 * max_point - second - exit_point) / 4
    flank = np.array([beam - 0.22 * (beam - yb), z - 0.55 * depth])
    foot_lead = end + np.array([0.31 * (beam - yb), 0.115 * depth])
    radius = min(0.014, 0.28 * (beam - yb), 0.24 * depth)
    approach = end + radius * (foot_lead - end) / np.linalg.norm(foot_lead - end)
    runout = end + radius * (pan - end) / np.linalg.norm(pan - end)
    heel_control = (6 * end - approach - runout) / 4
    pan_mid = np.array([0.5 * (yb + yi), underside_height(x, 0.5 * (yb + yi))])
    return np.array(
        [
            deck,
            first,
            second,
            round_control,
            exit_point,
            flank,
            approach,
            heel_control,
            runout,
            pan_mid,
            pan,
        ]
    )


@lru_cache(maxsize=1)
def _roll_tool():
    return _longitudinal(_draft_roll)


def _roll(p):
    section = _roll_samples @ _roll_tool()(float(p.x))
    return [Vector((p.x, y, z)) for y, z in section]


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
        _, zi, *_ = _lower(x)
        py, pz = _section(PAN, x)
        taper = 1.0 - _ease(0.850, 1.010, x)
        gauge = 0.0035 + 0.0035 * taper
        # The moulded liner follows the inward normal of the actual outer
        # roll. Each longitudinal course is offset from that same section.
        controls = _roll_tool()(float(x))
        u = np.array([0.8, 2.0, 3.3, 4.7, 5.65, 6.5, 7.25, 8.0])
        surface = _roll_basis(u) @ controls
        du = _roll_basis(u, 1) @ controls
        outward = np.column_stack((-du[:, 1], du[:, 0]))
        outward /= np.linalg.norm(outward, axis=1)[:, None]
        p = list(surface - gauge * outward)
        pan_y, pan_z = p[-1]
        p.extend(
            [
                (pan_y + 0.006, pan_z + 0.018 * taper),
                (pan_y + 0.014 * taper, _mix(pan_z, zi - 0.025, 0.88 * taper)),
            ]
        )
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
            for j in range(len(p) - 3, len(p)):
                y, h = p[j]
                p[j] = (_mix(y, min(y, envelope - 0.001 * (j - len(p) + 3)), slip), h)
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
    # The wall from the end of the roll to the shoulder is tangent to the
    # forming radius. Its angle closes toward the wheel. The corresponding
    # tangent setback shortens as the angle closes.
    radius = _mix(HOUSING_ROLL_M, WHEELHOUSE_ROLL_M, _ease(0.72, 1.16, s))
    radius = min(radius, 0.24 * (outer - top).length)
    to_shoulder = outer - (top + radius * down)
    angle = atan2(to_shoulder.dot(down), to_shoulder.dot(tangent))
    angle += asin(radius / to_shoulder.length)
    angle = _mix(pi / 2, angle, _ease(0.34, 0.52, s))
    exit_direction = cos(angle) * tangent + sin(angle) * down
    run = radius * tan(angle / 2)
    after_roll = top + run * (tangent + exit_direction)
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
        top + 0.13 * run * tangent,
        top + 0.39 * run * tangent,
        top + run * (0.77 * tangent + 0.12 * exit_direction),
        top + run * (tangent + 0.54 * exit_direction),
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
    # Ahead of the rear wheel the shoulder turns directly into the drafted
    # side. The tunnel return stays on its own bearing. Distribute the wall
    # along the draw rather than stacking a second roll against the first.
    if s > 0.61:
        weight = _ease(0.61, 0.84, s)
        chord = outer - top
        lead = top + min(0.005, chord.length * 0.045) * tangent
        # Aft rake shortens the undercut's visible reach in the low quarter.
        # The rake dies at the fixed outer arch of the extractor mouth.
        aft = Vector((0.040 * _ease(0.63, 0.83, s), -0.019, 0))
        wall = [top, lead]
        for u in (0.025, 0.13, 0.34, 0.60, 0.84):
            wall.append(lead + u * (outer - lead) + 4 * u * (1 - u) * aft)
        wall[6:] = _turn(wall[6], outer, lip, 0.027)
        cage[:9] = [old.lerp(new, weight) for old, new in zip(cage, wall)]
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


def wheelhouse_frame(x):
    """Continue the aft transverse wall in physical X to its wheel-arch tool."""
    basis = _section_basis[: ROOF_COURSE + 1]
    f = _tool()
    point = basis @ f(AFT)
    tangent = basis @ f(AFT, 1)
    bend = basis @ f(AFT, 2)
    dx = tangent[:, 0, None]
    slope = tangent[:, 1:] / dx
    curvature = (bend[:, 1:] - slope * bend[:, 0, None]) / (dx * dx)
    run = x - AFT
    yz = point[:, 1:] + run * slope + 0.5 * run * run * curvature
    return np.column_stack((np.full(len(yz), x), yz))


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
        self.band = {}
        self.material = []

    def vertex(self, p):
        self.verts.append((p.x, self.sign * p.y, p.z))
        return len(self.verts) - 1

    def face(self, ids, material=0):
        self.faces.append(tuple(ids if self.sign > 0 else reversed(ids)))
        self.material.append(material)


def pressing(sign, crest_stations):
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
    # Each course follows one forming surface. The crest uses the frame
    # spacing of the clamshell. The lower edge shares the extractor vertices.
    first = next(i for i, row in enumerate(STATIONS) if row[0] >= FRONT_FRAMES[-1])
    bands = []
    for i, crest_x in enumerate(crest_stations, first):
        station = STATIONS[i][0]
        cells = []
        for fraction in np.linspace(0, 1, 7)[:-1]:
            x = _mix(crest_x, station, _ease(0, 1, fraction))
            root = housing_contour(x) - np.array([0, 0.12, 0])
            point = housing_deck(x, root, 0, (3 + 4 * fraction) / 7)
            cells.append(g.vertex(Vector(point)))
        cells.append(grid[i][0])
        g.band[station] = cells
        bands.append(cells)
    for a, b in zip(bands, bands[1:]):
        for j in range(len(a) - 1):
            g.face((a[j], b[j], b[j + 1], a[j + 1]))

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
                    1 if j >= DECK_COURSE + 11 + _ROLL_PAINT_EDGE else 0,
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
