"""Installation flange for the RB17 cockpit cassette and rear engine clamshell.

These physical cross-sections are shared by the cabin and both outer body panels.
X is distance aft of the wheelbase midpoint, Y is half breadth, Z is height above
the road. The fore end of the wiper plinth closes on the longitudinal centreline.
"""

from bisect import bisect_right
from math import cos, pi, sin, sqrt

# The front return is a 30 mm quarter-ellipse on each side. The compound
# die widens behind its nose at the same rake as the adjoining plinth flange.
PLINTH_TIP = -1.845
PLINTH_SHOULDER = -1.815
PLINTH_RADIUS_Y = .0589
PLINTH_TAPER = .175


def plinth_section(parameter):
    angle = .5*pi*(parameter-PLINTH_TIP)/(PLINTH_SHOULDER-PLINTH_TIP)
    x = PLINTH_TIP + (PLINTH_SHOULDER-PLINTH_TIP)*(1.-cos(angle))
    y = PLINTH_RADIUS_Y*sin(angle) + PLINTH_TAPER*(x-PLINTH_TIP)
    return x,y


# X, half breadth, sill height. The widest door sections include the bonding
# flange. Their breadth is supported by both raised-front and plan views.
JOIN_SECTIONS = (
    (PLINTH_TIP, 0., .581),
    (PLINTH_SHOULDER, PLINTH_RADIUS_Y + PLINTH_TAPER*(PLINTH_SHOULDER-PLINTH_TIP), .582),
    (-1.770, .0723, .585),
    (-1.540, .1085, .606),
    (-1.365, 0.188, 0.621),
    (-1.120, 0.329, 0.636),
    (-0.870, 0.437, 0.656),
    (-0.620, 0.505, 0.671),
    (-0.260, 0.540, 0.690),
    (0.080, 0.524, 0.710),
    (0.450, 0.408, 0.775),
    (0.720, 0.308, 0.790),
    (1.140, 0.208, 0.737),
    (1.570, 0.174, 0.646),
    (1.870, 0.156, 0.593),
    (2.170, 0.140, 0.554),
)


def interpolation(sections):
    """Return a shape-preserving cubic through engineering cross-sections."""
    xs = tuple(row[0] for row in sections)
    channels = tuple(zip(*(r[1:] for r in sections)))
    derivs = []
    for values in channels:
        hs = [b - a for a, b in zip(xs, xs[1:])]
        secants = [(b - a) / h for a, b, h in zip(values, values[1:], hs)]
        tangents = [secants[0]]
        for i, (a, b) in enumerate(zip(secants, secants[1:])):
            h0, h1 = hs[i : i + 2]
            wa, wb = 2 * h1 + h0, h1 + 2 * h0
            tangents.append(0.0 if a * b <= 0.0 else (wa + wb) / (wa / a + wb / b))
        derivs.append(tangents + [secants[-1]])

    def evaluate(x):
        if x <= xs[0]:
            return tuple(values[0] for values in channels)
        if x >= xs[-1]:
            return tuple(values[-1] for values in channels)
        i = bisect_right(xs, x) - 1
        span = xs[i + 1] - xs[i]
        t = (x - xs[i]) / span
        h = t * t * (3 - 2 * t)
        return tuple(
            v[i] * (1 - h) + v[i + 1] * h + span * (t * (1 - t) ** 2 * m[i] - t * t * (1 - t) * m[i + 1])
            for v, m in zip(channels, derivs)
        )

    return evaluate


_canopy_join = interpolation(JOIN_SECTIONS)


def canopy_join(x):
    breadth, height = _canopy_join(x)
    if PLINTH_TIP < x < PLINTH_SHOULDER:
        radius = (x-PLINTH_SHOULDER)/(PLINTH_SHOULDER-PLINTH_TIP)
        breadth = PLINTH_RADIUS_Y*sqrt(max(0.,1.-radius*radius)) + PLINTH_TAPER*(x-PLINTH_TIP)
    return breadth,height
