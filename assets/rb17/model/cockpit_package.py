"""Installation flange for the RB17 cockpit cassette and rear engine clamshell.

These physical cross-sections are shared by the cabin and both outer body panels.
X is distance aft of the wheelbase midpoint, Y is half breadth, Z is height above
the road. The fore end of the wiper plinth closes on the longitudinal centreline.
"""

from bisect import bisect_right

# X, half breadth, sill height. The widest door sections include the bonding
# flange. Their breadth is supported by both raised-front and plan views.
JOIN_SECTIONS = (
    (-1.860, 0.000, 0.580),
    (-1.833, 0.043, 0.581),
    (-1.770, 0.065, 0.585),
    (-1.540, 0.096, 0.606),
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


canopy_join = interpolation(JOIN_SECTIONS)
