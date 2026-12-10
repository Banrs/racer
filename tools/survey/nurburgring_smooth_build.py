"""Edge smoothness pass (2026-12-10): smooth guides + 'hold' zones over the edge wobbles that the data invented.

Every span below was triaged on full-resolution close-ups (DOP 2023 registered + LiDAR 2025 reflectance, 8-14 px/m,
both fitted edges and every line / step measurement drawn) of the edge_check.py candidates of the accepted phase-1
planforms: the imagery shows a straight line / constant width there, while the fit bows or kinks where the data is weak
(bridge decks and gaps without LiDAR ground, canopy, side-road mouths, guide junctions, the climb zone, steps only).

The fix uses the existing mechanisms only: for each span a guide (planform.splice; 'snap' run, not fixed) that is the
accepted edge with the span replaced by a smooth interpolation: where one edge is invented, the road width (constant
width is the owner's premise) by a cubic Hermite matched in value and slope (straight-line fit over SLOPE m outside
each end), laid off from the measured other edge along the centre normals (keeps the bend); where both are invented
(bridge gaps), each edge by a cubic Hermite curve in plan, matched in position and direction the same way, starting and ending 15 m outside the span on
measured edge, plus a 'hold' zone over the span (nurburgring_fine: not measured, the fine correction is interpolated
through). Nothing is drawn by hand; the ends come from the measured edge.

The interpolation reads the FROZEN phase-1 planforms (planform_<layout>_phase1.npz, copies of the accepted finals), so
the output does not depend on later runs.

    python nurburgring_smooth_build.py      -> anchors/nurburgring_smooth.json (merged by nurburgring_guides_build.py)
Stations are planform stations of the phase-1 planform of the layout. NS spans are written for the Nordschleife only:
the 24h layout takes the NS edges on the shared part (held guides), so it inherits them.
"""
import json
import re
from pathlib import Path

import numpy as np

from nurburgring_sources import ND, frame, EPSG

HERE = Path(__file__).parent
OUT = HERE / 'anchors' / 'nurburgring_smooth.json'
PAD = 15          # m of accepted (measured) edge kept on the guide outside each end of the span
SLOPE = 15        # m outside each end over which the end slope is read (straight-line fit)
NS = ('nordschleife',)
H24 = ('24h',)

# (layout, side, s0, s1, size m, cause[, 'plan']). Planform stations of planform_<layout>_phase1.npz. 'plan': interpolate
# the edge in plan although the other edge is measured (it is junction geometry there, its width is no guide).
SPANS = [
    ('nordschleife', 'L', 30, 64, 0.15, 'bump at the kerb start / mouth, no line measured'),
    ('nordschleife', 'L', 88, 150, 0.2, 'LiDAR no-ground gap (structure); L dip, DOP weak'),
    ('nordschleife', 'R', 88, 150, 0.2, 'LiDAR no-ground gap (structure); R bump, DOP weak'),
    ('nordschleife', 'L', 1832, 1898, 0.5, 'bridge (LiDAR no-data, DOP sees the deck): owner example 1848-1892'),
    ('nordschleife', 'R', 1832, 1898, 0.1, 'bridge (LiDAR no-data): owner example 1848-1892'),
    ('nordschleife', 'R', 3252, 3288, 0.12, 'wiggle on steps only, line straight'),
    ('nordschleife', 'L', 3538, 3562, 0.15, 'bump on steps only, line straight'),
    ('nordschleife', 'L', 3653, 3682, 0.15, '8 m kink, dashed line straight'),
    ('nordschleife', 'R', 3913, 3977, 0.2, 'canopy, unsupported bow'),
    ('nordschleife', 'R', 4113, 4154, 0.15, 'canopy dip, unsupported'),
    ('nordschleife', 'L', 4913, 4952, 0.15, 'dip carried by steps only, line straight'),
    ('nordschleife', 'L', 8178, 8227, 0.2, 'canopy, unsupported bump'),
    ('nordschleife', 'R', 8638, 8680, 0.2, 'canopy kink, LiDAR line intermittent'),
    ('nordschleife', 'L', 8846, 8907, 0.4, 'spike under canopy, steps only'),
    ('nordschleife', 'R', 9006, 9057, 0.2, 'canopy rise, steps only'),
    ('nordschleife', 'R', 9626, 9687, 0.5, 'inward bow under canopy; LiDAR asphalt edge straight'),
    ('nordschleife', 'L', 11536, 11587, 0.4, 'kink into a side-road mouth; the edge runs on across it'),
    ('nordschleife', 'L', 11841, 11954, 0.35, 'wave under canopy + dip/jump at the Karussell guide junction'),
    ('nordschleife', 'L', 12010, 12060, 0.35, 'kink in the Karussell bowl (kline), line straight'),
    ('nordschleife', 'L', 12083, 12127, 0.2, 'dip at the Karussell bowl exit'),
    ('nordschleife', 'R', 12163, 12230, 0.3, 'canopy dip, unsupported'),
    ('nordschleife', 'L', 12403, 12472, 0.25, 'unsupported bump, line straight'),
    ('nordschleife', 'R', 12496, 12564, 0.4, 'plunge under trees (owner spot R 12540-12560 "small dip")'),
    ('nordschleife', 'L', 14446, 14490, 0.15, 'dip at the end of the lighter-strip guide (14390)'),
    ('nordschleife', 'R', 14670, 14734, 0.25, 'out-bow under canopy, no line measured'),
    ('nordschleife', 'R', 14998, 15047, 0.2, 'dip on steps only, LiDAR edge straight (stale DOP)'),
    ('nordschleife', 'L', 15173, 15257, 0.25, 'climb-zone wobble in the resurfaced Pflanzgarten zone (DOP shows the old '
                                             'kerb dashes; LiDAR 2025 edge straight): owner spot L 15160-15290'),
    ('nordschleife', 'L', 15266, 15314, 0.6, 'spike into the access-road mouth (owner spot L 15160-15290)'),
    ('nordschleife', 'L', 20386, 20434, 0.2, 'kink near the Hohenrain guide start, steps only'),
    ('nordschleife', 'L', 20662, 20712, 0.4, 'kinks at the LiDAR no-ground gap (L 93 bridge / T13 gantry)'),
    ('nordschleife', 'R', 20676, 20706, 0.4, 'kinks at the LiDAR no-ground gap (L 93 bridge / T13 gantry)'),
    ('24h', 'R', 803, 834, 0.15, 'short kink on steps only, line straight'),
    ('24h', 'R', 2020, 2067, 0.4, 'inward spike at the start of the R kerb, unsupported'),
    ('24h', 'R', 2568, 2624, 0.3, 'end of the bridge-deck no-ground gap, DOP line straight'),
    ('24h', 'L', 2913, 2967, 0.4, 'dip + bump on steps only, kerb line straight'),
    ('24h', 'R', 3293, 3327, 0.15, 'short kink, line straight'),
    ('24h', 'R', 4106, 4137, 0.15, 'kink on steps only (GP-NS link, before the held part)'),
    ('24h', 'L', 24893, 24932, 0.4, 'inward dip along the NS-GP link kerb, unsupported', 'plan'),
]


def edges_at_centre(f):
    """Both edges at the centre stations (centre +- normal * width), as edge_check.py reads them."""
    c = f['centre']
    t = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nl = np.c_[-t[:, 1], t[:, 0]]
    return {'L': c + nl * f['wl'][:, None], 'R': c - nl * f['wr'][:, None]}


def hermite(E, s0, s1):
    """E (n, 2) closed, 1 m stations. Replace E over [s0, s1] by the cubic Hermite curve (in x, y) that matches the
    position and the direction / speed of E (straight-line fit over SLOPE m) at both ends."""
    n = len(E)
    x0 = np.arange(s0 - SLOPE, s0 + 1); x1 = np.arange(s1, s1 + SLOPE + 1)
    d0 = np.array([np.polyfit(x0, E[x0 % n, i], 1)[0] for i in (0, 1)])
    d1 = np.array([np.polyfit(x1, E[x1 % n, i], 1)[0] for i in (0, 1)])
    L = float(s1 - s0)
    t = ((np.arange(s0, s1 + 1) - s0) / L)[:, None]
    h00 = 2 * t ** 3 - 3 * t ** 2 + 1; h10 = t ** 3 - 2 * t ** 2 + t; h01 = -2 * t ** 3 + 3 * t ** 2; h11 = t ** 3 - t ** 2
    out = E.copy()
    out[np.arange(s0, s1 + 1) % n] = h00 * E[s0 % n] + h10 * L * d0 + h01 * E[s1 % n] + h11 * L * d1
    return out


def hermite1(v, s0, s1):
    """Scalar version of hermite (circular array v)."""
    return hermite(np.column_stack([v, np.zeros(len(v))]), s0, s1)[:, 0]


BOTH_SIDES = {(lay, sd, a, b) for lay, sd, a, b, *_ in SPANS     # the other edge has an overlapping span too
              if any(q[0] == lay and q[1] != sd and q[2] <= b and q[3] >= a for q in SPANS)}


def main():
    fr = frame()
    guides, zones = [], []
    cache = {}
    for layout, side, s0, s1, size, cause, *opt in SPANS:
        if layout not in cache:
            f = np.load(ND / f'planform_{layout}_phase1.npz')
            cache[layout] = (edges_at_centre(f), f['wl'] + f['wr'])
        EE, w = cache[layout]
        E = EE[side]
        n = len(E)
        d0 = E[s0 % n] - E[(s0 - SLOPE) % n]; d1 = E[(s1 + SLOPE) % n] - E[s1 % n]
        turn = abs(np.degrees(np.arctan2(d0[0] * d1[1] - d0[1] * d1[0], d0 @ d1)))
        if (layout, side, s0, s1) in BOTH_SIDES or 'plan' in opt:      # both edges invented (bridge gaps): each edge in plan
            H = hermite(E, s0, s1)
            how = 'plan'
        else:                                   # one edge: the width, laid off from the measured other edge
            how = 'width'
            O = EE['R' if side == 'L' else 'L']
            u = (E - O) / np.maximum(w, 1e-6)[:, None]
            H = O + u * hermite1(w, s0, s1)[:, None]
        st = np.arange(s0 - PAD, s1 + PAD + 1) % n
        P = H[st]
        Q = np.column_stack(fr.native(EPSG, P[:, 0], P[:, 1]))
        from scipy.spatial import cKDTree
        dev = cKDTree(E).query(H[np.arange(s0, s1 + 1) % n])[0].max()
        lay = NS if layout == 'nordschleife' else H24
        nm = f'Smooth {layout} {side} {s0}-{s1}: {cause}'
        guides.append(dict(side=side, name=nm, layouts=list(lay),
                           evidence=f'edge smoothness pass 2026-12-10: ARTEFACT ~{size} m; the imagery shows a straight '
                                    f'line / constant width; accepted edge moved by up to {dev:.2f} m',
                           check='not traced: the accepted edge with the span interpolated (cubic Hermite, ends on '
                                 'measured edge); the span is held',
                           runs=[dict(mode='snap', pts=[[round(float(e), 2), round(float(nn), 2)] for e, nn in Q])]))
        a = P[PAD]; b = P[-PAD - 1]
        zones.append(dict(side=side, mode='hold', name=f'Smooth {layout} {side} {s0}-{s1} (held, interpolated)',
                          layouts=list(lay), **{'from': [round(float(v), 2) for v in fr.native(EPSG, *a)],
                                                'to': [round(float(v), 2) for v in fr.native(EPSG, *b)]}))
        ii = np.arange(s0, s1 + 1) % n
        wn = np.linalg.norm(H[ii] - EE['R' if side == 'L' else 'L'][ii], axis=1)
        wo = (s0 - SLOPE, s1 + SLOPE)
        print(f'{layout:12s} {side} {s0:5d}-{s1:5d} {how:5s} turn {turn:5.1f} moved max {dev:.2f} m; width ends '
              f'{w[wo[0] % n]:.2f}/{w[wo[1] % n]:.2f}, old {w[ii].min():.2f}-{w[ii].max():.2f}, new {wn.min():.2f}-'
              f'{wn.max():.2f}')
    doc = {'crs': f'EPSG:{EPSG}',
           'note': 'Built by tools/survey/nurburgring_smooth_build.py (edge smoothness pass); merged into '
                   'anchors/nurburgring_guides.json by nurburgring_guides_build.py.',
           'guides': guides, 'zones': zones}
    txt = re.sub(r'\[\s+(-?[\d.]+),\s+(-?[\d.]+)\s+\]', r'[\1, \2]', json.dumps(doc, ensure_ascii=False, indent=1))
    with open(OUT, 'w', encoding='utf-8', newline='') as fh:
        fh.write(txt + '\n')
    print(f'{len(guides)} guides, {len(zones)} zones -> {OUT}')


if __name__ == '__main__':
    main()
