"""24h run-off inventory zones (anchors/nurburgring24h_runoff_inventory.json; built by
`python nurburgring_runoff_seed.py build nurburgring24h`).

Shared part: the Nordschleife inventory (anchors/nordschleife_runoff_inventory.json) mapped zone by zone onto the 24h lap
stations by geometry: every NS station (zone ends and band vertices) goes to the 24h station of its projection on the
24h centreline (nearest point, interpolated; the two laps coincide to 0.3-0.5 m there). The shared run is where the
centrelines are within 1 m of each other: 24h SH0..SH1 = NS NS0..NS1 (found at build time). Band widths are unchanged
(the white lines of the two laps agree to 2 mm median, p99 3.7 cm).

GP part (24h 0..SH0 and SH1..n: the T13 links, the GP pit straight, the Variante 24h and the GP loop with the
Muellenbachschleife): read by eye on the 24h strips (review sheets rv_*.png in SURVEY_DATA/nurburgring24h/review/runoff
and per-row letter dumps: DOP 2023 colour class + LiDAR 2025 reflectance (asphalt < 178) + DOM1 object height),
table GP below. The GP gravel is pale crushed stone (DOP ~205-212 grey-white, LiDAR bright 190-200, flat); summer-dry
grass reads grey-beige ~145 in the DOP with the same LiDAR brightness, so DOP brightness separates the two.
Band specs: 'wall' | x | {'pav': (lo, hi)} (paved run from the line: LiDAR asphalt or grey photo) |
{'pale': (lo, hi), 'start': (a, b)} (pale gravel run starting between a and b m) | {'after': w} (previous band + w).
"""
import json

import numpy as np
from scipy.ndimage import binary_closing, median_filter
from scipy.spatial import cKDTree

from common import DATA

HERE = __import__('pathlib').Path(__file__).parent
CK = ('eye: DOP 2023 RGB + LiDAR 2025 reflectance (24h review sheet {sheet}; per-row letter dumps); '
      'DOM1 2025 object height (barrier)')
G = [('grass', 'wall')]
P = [('paved', 'wall')]
PAV = lambda lo=0.3, hi=8.0: ('paved', {'pav': (lo, hi)})
PALE = lambda a=0.0, b=2.0, lo=1.0, hi=60.0: ('gravel', {'pale': (lo, hi), 'start': (a, b)})
DECK = 'Bridge deck: paved to the parapet.'

# (side, s0, s1, bands, note); stations: 24h lap (station 0 = chequered band on the GP pit straight)
GP = [
    # ------------------------------------------------------------------ L, GP pit straight -> T1 -> Variante ...
    ('L', 0, 440, G, 'GP pit straight, left: grass strip to the wall at ~5 m (shade of the pit building 120-440).'),
    ('L', 440, 500, P, 'Bridge deck (the track over the road at ~460-493): paved to the parapet.'),
    ('L', 500, 640, [PAV(3.0, 9.0), ('grass', 'wall')],
     'Approach to T1: asphalt run-off ~5-7 m (LiDAR asphalt), then grass (in tree shade in the DOP) to the barrier.'),
    ('L', 640, 665, [('green', 5.0), ('paved', 14.0), PALE(10, 16), ('gravel', 'wall')],
     'T1 outside: teal-painted strip (DOP 124/174/168, read as engine green), asphalt, then the pale T1 gravel trap.'),
    ('L', 665, 735, [('green', {'fix': [[665, 6.0], [734.5, 7.0]]}), ('gravel', 'wall')],
     'T1 outside: teal-painted strip, then the pale gravel trap to the tyre wall.'),
    ('L', 735, 790, P, 'Variante 24h: asphalt to the barrier separating it from the T1 area (~6-12 m).'),
    ('L', 790, 840, [('grass', 2.5), ('gravel', 9.0), ('grass', 'wall')],
     'Variante: grass, a pale gravel strip, grass to the barrier at ~12.5 m.'),
    ('L', 840, 925, [PAV(1.5, 5.0), ('grass', 'wall')], 'Asphalt strip, then grass to the barrier (~8-12 m).'),
    ('L', 925, 990, P, DECK + ' (over the B 258)'),
    ('L', 990, 1120, [PAV(1.5, 7.0), ('grass', 'wall')], 'Asphalt strip to 2-7 m, then grass to the barrier at ~10 m.'),
    ('L', 1120, 1140, P, 'Junction mouth: asphalt to the barrier.'),
    ('L', 1140, 1290, G, 'Wide grass to the barrier.'),
    ('L', 1290, 1315, P, 'Asphalt run-off / junction mouth to the barrier.'),
    ('L', 1315, 1510, [PALE(0, 4), ('paved', 'wall')],
     'Gravel trap from the line (teal strip 1400-1450 is the kerb extension), then an asphalt lane to the barrier.'),
    ('L', 1510, 1565, G, 'Grass to the barrier.'),
    ('L', 1565, 1590, [PAV(1.5, 14.0), ('grass', 'wall')], 'Asphalt run-off, then grass.'),
    ('L', 1590, 1765, G, 'Grass to the barrier (~17-25 m).'),
    ('L', 1765, 1790, P, 'Asphalt to the barrier.'),
    ('L', 1790, 1840, [PALE(0, 6, 3.0, 17.0), ('grass', 'wall')], 'Gravel strip, then grass to the barrier.'),
    ('L', 1840, 1895, P, 'Asphalt run-off to the barrier (~14-17 m).'),
    ('L', 1895, 2170, [PAV(0.3, 4.0), ('gravel', 'wall')], 'Large gravel trap to the barrier (asphalt strip at the line).'),
    ('L', 2170, 2225, G, 'Grass to the barrier (~17 m).'),
    ('L', 2225, 2290, [PAV(0.3, 6.0), PALE(0, 6, 5.0, 16.0), ('grass', 'wall')],
     'Asphalt strip, gravel strip, grass to the barrier.'),
    ('L', 2290, 2315, [PALE(0, 2, 5.0, 20.0), ('grass', 'wall')], 'Gravel trap, then grass.'),
    ('L', 2315, 2390, [('grass', 8.5), ('gravel', 'wall')], 'Grass verge, then the gravel trap to the barrier (~24 m).'),
    ('L', 2390, 2415, [('gravel', 'wall')], 'Gravel trap from the line to the barrier.'),
    ('L', 2415, 2515, [PAV(2.0, 30.0), ('grass', 'wall')], 'Asphalt run-off (3-29 m), then grass to the barrier.'),
    ('L', 2515, 2610, [PALE(0, 2, 10.0, 40.0), ('paved', 'wall')], 'Gravel trap, then asphalt (a service road) to the barrier.'),
    ('L', 2610, 2765, [PAV(0.3, 8.0), ('grass', 'wall')], 'Asphalt strip where present, then grass to the barrier (~10-16 m).'),
    ('L', 2765, 2820, P, DECK),
    ('L', 2820, 3065, G, 'Grass to the barrier.'),
    ('L', 3065, 3090, [PAV(1.5, 13.0), ('grass', 'wall')], 'Asphalt run-off, then grass.'),
    ('L', 3090, 3275, [PALE(0, 2, 4.0, 40.0), ('paved', {'after': 4.0}), ('grass', 'wall')],
     'Gravel trap from the line, an asphalt lane (~4 m) behind it, then grass to the barrier.'),
    ('L', 3275, 3545, G, 'Grass to the barrier (~5-12 m).'),
    ('L', 3545, 3790, [('grass', 3.0), PALE(2, 5, 6.0, 42.0), ('paved', 'wall')],
     'Grass verge, the gravel trap, an asphalt lane to the barrier.'),
    ('L', 3790, 3990, [PAV(0.3, 4.0), ('grass', 'wall')], 'Asphalt strip at the line where present, then wide grass.'),
    ('L', 3990, 4012, P, 'NGK chicane: asphalt run-off to the barrier.'),
    ('L', 4012, 4065, [('grass', 17.0), ('paved', 'wall')], 'Grass island, then asphalt run-off to the barrier.'),
    ('L', 4065, 4090, P, 'Asphalt run-off to the barrier.'),
    ('L', 4090, 4345, [PAV(0.3, 6.0), ('grass', 'wall')], 'Asphalt strip at the line where present, then wide grass.'),
    ('L', 4345, 'SH0', G, 'Link to the Nordschleife: grass verge to the barrier (~3 m).'),
    ('L', 'SH1', 25060, G, 'T13 end / link to the GP: grass verge to the barrier.'),
    ('L', 25060, 25230, [PALE(0, 2, 5.0, 25.0), ('paved', 'wall')],
     'Link to the GP: gravel trap from the line, then asphalt to the barrier.'),
    ('L', 25230, 'END', G, 'GP pit straight, left: grass to the wall.'),
    # ------------------------------------------------------------------ R
    ('R', 0, 300, P, 'GP pit straight, right: the pit wall stands ~0.5-1 m from the line; paved to it.'),
    ('R', 300, 460, [PAV(6.0, 14.0), ('grass', 'wall')], 'Pit exit side: asphalt run-off (8-14 m), then grass to the barrier.'),
    ('R', 460, 500, P, DECK),
    ('R', 500, 610, [PAV(1.5, 10.0), ('grass', 'wall')], 'Asphalt run-off, then grass to the barrier.'),
    ('R', 610, 665, P, 'Variante 24h through the Mercedes-Arena: the Arena tarmac to the barrier.'),
    ('R', 665, 690, [PAV(3.0, 8.0), ('grass', 'wall')], 'Asphalt, grass island, barrier.'),
    ('R', 690, 760, P, 'Arena tarmac to the barrier.'),
    ('R', 760, 900, [PAV(0.3, 8.0), ('grass', 'wall')], 'Asphalt strip where present, then grass to the barrier (~9-16 m).'),
    ('R', 900, 990, P, DECK + ' (over the B 258)'),
    ('R', 990, 1065, G, 'Grass to the barrier (~11 m).'),
    ('R', 1065, 1090, P, 'Junction mouth: asphalt to the barrier.'),
    ('R', 1090, 1115, G, 'Grass.'),
    ('R', 1115, 1140, [PAV(3.0, 26.0), ('grass', 'wall')], 'Pale asphalt run-off (LiDAR 165-176), then grass.'),
    ('R', 1140, 1165, G, 'Grass.'),
    ('R', 1165, 1190, [('grass', 2.5), ('gravel', 26.0), ('grass', 'wall')], 'Grass verge, gravel trap, grass.'),
    ('R', 1190, 1215, [('paved', 27.0), ('gravel', 'wall')], 'Asphalt run-off, then the gravel trap to the barrier.'),
    ('R', 1215, 1300, [PAV(0.3, 4.0), ('gravel', 'wall')], 'Asphalt strip, then the gravel trap (to ~43 m) to the barrier.'),
    ('R', 1300, 1320, G, 'Grass.'),
    ('R', 1320, 1390, [('grass', 38.0), ('gravel', 'wall')], 'Wide grass, the gravel trap far out (~38 m) to the barrier.'),
    ('R', 1390, 1415, G, 'Grass to the barrier (~25 m).'),
    ('R', 1415, 1520, [PAV(1.5, 3.0), ('gravel', 5.0), ('grass', 'wall')], 'Asphalt strip, gravel strip, grass to the barrier (~12 m).'),
    ('R', 1520, 1540, P, 'Asphalt run-off to the barrier.'),
    ('R', 1540, 1790, G, 'Grass to the barrier (~17 m).'),
    ('R', 1790, 1895, [PAV(0.3, 13.0), ('grass', 'wall')], 'Asphalt run-off where present, then grass to the barrier.'),
    ('R', 1895, 2045, [PAV(0.3, 7.0), PALE(0, 8, 10.0, 36.0), ('grass', 'wall')], 'Asphalt strip, the large gravel trap, grass.'),
    ('R', 2045, 2065, P, 'Asphalt to the barrier (~8 m).'),
    ('R', 2065, 2320, [PAV(0.3, 7.0), ('grass', 'wall')], 'Asphalt strip where present, then grass to the barrier (~9-10 m).'),
    ('R', 2320, 2530, [PAV(0.3, 2.0), PALE(0, 4, 10.0, 34.0), ('grass', 'wall')],
     'Gravel trap (to ~16-32 m), then grass to the barrier.'),
    ('R', 2530, 2560, P, 'Asphalt run-off to the barrier.'),
    ('R', 2560, 2645, G, 'Grass to the barrier (~10 m).'),
    ('R', 2645, 2665, P, 'Junction mouth: asphalt.'),
    ('R', 2665, 2765, G, 'Grass to the barrier (~10 m).'),
    ('R', 2765, 2820, P, DECK),
    ('R', 2820, 2870, G, 'Grass to the barrier (~9 m).'),
    ('R', 2870, 3045, P, 'Large asphalt run-off to the barrier.'),
    ('R', 3045, 3215, [PAV(0.3, 6.0), ('grass', 'wall')], 'Asphalt strip where present, then summer-dry grass to the barrier.'),
    ('R', 3215, 3820, G, 'Grass to the barrier (~7 m, wider after 3460).'),
    ('R', 3820, 3840, P, 'Junction mouth: asphalt.'),
    ('R', 3840, 3965, G, 'Grass to the barrier.'),
    ('R', 3965, 3995, [PAV(1.5, 16.0), ('grass', 'wall')], 'Asphalt run-off, then grass.'),
    ('R', 3995, 4065, [PALE(0, 3, 5.0, 45.0), ('grass', 'wall')], 'NGK chicane: the gravel trap from the line, then grass.'),
    ('R', 4065, 4115, [('gravel', 'wall')], 'NGK chicane: gravel trap to the barrier.'),
    ('R', 4115, 4165, [('grass', 10.5), ('gravel', 'wall')], 'Grass verge, then the gravel trap.'),
    ('R', 4165, 4190, G, 'Grass.'),
    ('R', 4190, 4290, [PAV(0.3, 15.0), ('grass', 'wall')], 'Asphalt run-off (4-15 m), then grass to the barrier.'),
    ('R', 4290, 'SH0', P, 'Road crossing and the link to the Nordschleife: asphalt to the barrier.'),
    ('R', 'SH1', 25040, P, 'T13 end: the link junction, asphalt to the barrier.'),
    ('R', 25040, 25065, P, 'Asphalt strip to the barrier (~4 m).'),
    ('R', 25065, 25090, [('gravel', 'wall')], 'Gravel to the barrier.'),
    ('R', 25090, 25160, P, 'Asphalt run-off to the barrier (~22 m).'),
    ('R', 25160, 'END', P, 'GP pit straight, right: pit wall ~0.5-1 m from the line; paved to it.'),
]


def shared_map():
    """24h <-> NS station maps over the shared run."""
    A = np.load(DATA / 'nurburgring24h' / 'lap.npz')['centre']
    B = np.load(DATA / 'nordschleife' / 'lap.npz')['centre']
    d, j = cKDTree(B).query(A)
    i = np.flatnonzero(d < 1.0)
    sh0, sh1 = int(i.min()), int(i.max())
    assert np.all(np.diff(i) == 1)
    # NS station -> 24h station: project each NS point on the 24h polyline (nearest segment)
    ns = np.arange(int(np.ceil(j[sh0])), int(np.floor(j[sh1])) + 1)
    dA, iA = cKDTree(A).query(B[ns])
    s24 = []
    for k, a in zip(ns, iA):
        best = None
        for a0 in (a - 1, a):
            p, q = A[a0 % len(A)], A[(a0 + 1) % len(A)]
            t = float(np.clip(np.dot(B[k] - p, q - p) / np.dot(q - p, q - p), 0, 1))
            dd = np.hypot(*(p + t * (q - p) - B[k]))
            if best is None or dd < best[0]:
                best = (dd, a0 + t)
        s24.append(best[1])
    return ns.astype(float), np.array(s24), sh0, sh1


def _rows(S, side, s0, s1, e1=60.0):
    st, e, rgb, refl, h = S.window(side, s0, s1 - 0.5, -1, e1)
    return st, e, rgb, refl, h


def _measure(S, side, s0, s1, spec, prev):
    import nurburgring_runoff_seed as N
    st, e, rgb, refl, h = _rows(S, side, s0, s1)
    if 'pav' in spec:
        c = N.cell_class(rgb, refl)
        c = median_filter(c, size=(7, 3), mode='nearest')
        ok = binary_closing(c == 1, structure=np.ones((1, 3)))
        x = N._run_end(ok[:, e >= 0.25], e[e >= 0.25], 1.0)
        lo, hi = spec['pav']
    elif 'pale' in spec:
        f = rgb.astype(float); v = f.max(-1); sat = (v - f.min(-1)) / np.maximum(v, 1)
        pale = (v > 175) & (sat < 0.16) & ((refl >= 180) | (refl == 0))
        pale = median_filter(pale.astype(np.int8), size=(7, 3), mode='nearest') > 0
        pale = binary_closing(pale, structure=np.ones((1, 5)))
        a, b = spec['start']
        m = e >= a
        x = N._run_end(pale[:, m], e[m], b)
        lo, hi = spec['pale']
    else:
        raise ValueError(spec)
    x = np.where(x <= 0, lo, x)
    x = np.clip(N.smooth_line(None, x, 21, 6), lo, hi)
    if prev is not None:
        x = np.maximum(x, np.interp(st, [p[0] for p in prev], [p[1] for p in prev]))
    return N.thin(st, x, 0.08)


def _gp_zone(S, side, s0, s1, bands, note, n):
    out, prev = [], None
    for cls, spec in bands:
        surf, paint = (cls, None) if cls in ('paved', 'gravel', 'grass') else ('paved', cls)
        if spec == 'wall':
            o = 'wall'
        elif isinstance(spec, dict) and 'fix' in spec:
            o = [[float(a), float(b)] for a, b in spec['fix']]
        elif isinstance(spec, dict) and 'after' in spec:
            o = [[p[0], round(p[1] + spec['after'], 2)] for p in prev]
        elif isinstance(spec, dict):
            o = _measure(S, side, s0, s1, spec, prev)
        else:
            o = [[float(s0), float(spec)], [float(s1) - 0.5, float(spec)]]
        out.append({'surface': surf, 'paint': paint, 'out': o})
        if o != 'wall':
            prev = o
    a = int(s0 // 1000) * 1000
    return {'id': f'{side}{int(s0)}', 'side': side, 's0': float(s0), 's1': float(s1), 'bands': out,
            'checked': CK.format(sheet=f'rv_{a}_{a + 1000}.png' if s0 < 24000 else 'rv_24500_25360.png') +
            ' ; GP part, read on the 24h strips', 'notes': note}


def zones(S):
    n = S.n
    ns, s24, sh0, sh1 = shared_map()
    NS0, NS1 = float(ns[0]), float(ns[-1])
    to24 = lambda s: float(np.interp(s, ns, s24))
    SH0, SH1 = round(to24(NS0), 1), round(to24(NS1), 1)
    inv = json.load(open(HERE / 'anchors' / 'nordschleife_runoff_inventory.json', encoding='utf-8'))
    out = []
    for z in inv['zones']:
        if z['s1'] <= NS0 or z['s0'] >= NS1:
            continue
        a, b = max(z['s0'], NS0), min(z['s1'], NS1)
        z2 = json.loads(json.dumps(z))
        z2['s0'] = SH0 if a == NS0 else round(to24(a), 1)
        z2['s1'] = SH1 if b == NS1 else round(to24(b), 1)
        for bd in z2['bands']:
            if bd['out'] != 'wall':
                ss = [p[0] for p in bd['out']]; ee = [p[1] for p in bd['out']]
                pts = [[a, float(np.interp(a, ss, ee))]] + [p for p in bd['out'] if a < p[0] < b - 0.5] + \
                      [[b - 0.5, float(np.interp(b - 0.5, ss, ee))]]
                bd['out'] = [[round(to24(s), 1), round(e, 2)] for s, e in pts]
        z2['id'] = f"{z2['side']}{int(z2['s0'])}"
        z2['checked'] = z['checked'] + f' ; shared part: NS zone {z["id"]} mapped to 24h stations by nearest point'
        out.append(z2)
    for side, s0, s1, bands, note in GP:
        s0 = {'SH0': SH0, 'SH1': SH1, 'END': n}.get(s0, s0)
        s1 = {'SH0': SH0, 'SH1': SH1, 'END': n}.get(s1, s1)
        out.append(_gp_zone(S, side, s0, s1, bands, note, n))
    print('shared: 24h %.1f..%.1f = NS %.0f..%.0f (24h centre index %d..%d)' % (SH0, SH1, NS0, NS1, sh0, sh1))
    return out
