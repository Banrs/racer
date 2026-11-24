"""Installation flange for the RB17 cockpit cassette and rear engine clamshell.

These physical cross-sections are shared by the cabin and both outer body panels.
X is distance aft of the wheelbase midpoint, Y is half breadth, Z is height above
the road. The fore end of the wiper plinth closes on the longitudinal centreline.
"""

from bisect import bisect_right
from math import cos, pi, sin, sqrt

# The front return is a 35 mm quarter-ellipse on each side. The compound
# die widens behind its blunt rounded nose into the wiper plinth flange.
PLINTH_TIP = -1.785
PLINTH_SHOULDER = -1.750
PLINTH_RADIUS_Y = .068
PLINTH_TAPER = .125


def plinth_section(parameter):
    angle = .5*pi*(parameter-PLINTH_TIP)/(PLINTH_SHOULDER-PLINTH_TIP)
    x = PLINTH_TIP + (PLINTH_SHOULDER-PLINTH_TIP)*(1.-cos(angle))
    y = PLINTH_RADIUS_Y*sin(angle) + PLINTH_TAPER*(x-PLINTH_TIP)
    return x,y


# X, half breadth, sill height. The widest door sections include the bonding
# flange. Their breadth is supported by both raised-front and plan views.
JOIN_SECTIONS = (
    (PLINTH_TIP, 0., .588),
    (PLINTH_SHOULDER, PLINTH_RADIUS_Y + PLINTH_TAPER*(PLINTH_SHOULDER-PLINTH_TIP), .590),
    (-1.660, .079, .595),
    (-1.530, .114, .608),
    (-1.365, 0.218, 0.623),
    (-1.120, 0.356, 0.639),
    (-0.870, 0.454, 0.657),
    (-0.620, 0.512, 0.673),
    (-0.260, 0.540, 0.690),
    (0.080, 0.522, 0.712),
    (0.450, 0.402, 0.764),
    (0.720, 0.302, 0.780),
    (1.140, 0.205, 0.732),
    (1.570, 0.172, 0.646),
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
