"""Builds anchors/nurburgring24h_kerbs_inventory.json (run from tools/survey, after kerb_build.py nordschleife).

1. The Nordschleife part: every kerb of anchors/nordschleife_kerbs.json is carried over IDENTICAL (shape, width,
   bodies), each station moved by geometry: the point of that side's white line at the NS station, projected onto the
   same side's white line of the 24h lap (nearest point, fractional station; not a constant offset). Every vertex must
   land within MAP_TOL of the 24h line, else the kerb is not mapped. Exception: 'T13 straight left', which on the NS
   starts on the GP-link mouth: on the 24h that mouth is the 24h's own road, so only its part from NS 108 (on the line)
   is carried over and the 24h link kerb before it is measured on the 24h strips; likewise 'Hohenrain 4 left' up to
   NS 20720 (CUT), its last 22 m measured on the 24h strips.
2. The GP part (24h only), read by eye on the 24h DOP 2023 strips like the NS (nurburgring_kerbs_work/kerb_overview.py,
   kerb_tiles.py) and checked against the catalogue's GP entries (anchors/nurburgring_kerb_evidence.json, layout gp).
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
from common import DATA

MAP_TOL = 0.3
EV = json.load(open('anchors/nurburgring_kerb_evidence.json', encoding='utf-8'))['kerbs']


def lines(lap):
    c = lap['centre']; t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    nl = np.stack([-t[:, 1], t[:, 0]], 1)
    return {'L': c + nl * lap['wl'][:, None], 'R': c - nl * lap['wr'][:, None]}, float(lap['ds'])


NS, H = np.load(DATA / 'nordschleife' / 'lap.npz'), np.load(DATA / 'nurburgring24h' / 'lap.npz')
LN, dsn = lines(NS)
LH, dsh = lines(H)


def to24(side, s):
    """NS station -> (24h station, distance) via the side's white line."""
    P = LN[side]; n = len(P)
    i = s / dsn; i0 = int(np.floor(i)) % n; f = i - np.floor(i)
    p = P[i0] * (1 - f) + P[(i0 + 1) % n] * f
    Q = LH[side]
    j = int(np.argmin(((Q - p) ** 2).sum(1)))
    best = None
    for a in (j - 1, j):
        a %= len(Q); b = (a + 1) % len(Q)
        v = Q[b] - Q[a]; u = np.clip(np.dot(p - Q[a], v) / np.dot(v, v), 0, 1)
        d = np.linalg.norm(Q[a] + u * v - p)
        if best is None or d < best[1]:
            best = ((a + u) * dsh, d)
    return best


# NS kerbs that run off the common white line: carried over only between these NS stations (the 24h's L line leaves the
# NS one before NS 108 (GP-link mouth, 0.45 m at 104) and after NS 20720 (Hohenrain, up to 0.7 m at 20735))
CUT = {'T13 straight left': (108.0, 1e9), 'Hohenrain 4 left': (0, 20720.0)}
K = []
nsk = json.load(open('anchors/nordschleife_kerbs.json', encoding='utf-8'))['kerbs']
nsinv = {k['id']: k for k in json.load(open('anchors/nordschleife_kerbs_inventory.json', encoding='utf-8'))['kerbs']}
skipped = []
for k in nsk:
    shape = [list(v) for v in k['shape']]
    if k['id'] in CUT:                       # only the part on the common white line is carried over
        lo, hi = CUT[k['id']]
        v = np.asarray(shape, float)
        keep = [list(x) for x in v if lo <= x[0] <= hi]
        if v[0, 0] < lo:
            keep.insert(0, [lo, float(np.interp(lo, v[:, 0], v[:, 1])), float(np.interp(lo, v[:, 0], v[:, 2]))])
        if v[-1, 0] > hi:
            keep.append([hi, float(np.interp(hi, v[:, 0], v[:, 1])), float(np.interp(hi, v[:, 0], v[:, 2]))])
        shape = keep
    m = [to24(k['side'], v[0]) for v in shape]
    if max(d for _, d in m) > MAP_TOL or np.any(np.diff([s for s, _ in m]) < 0):
        skipped.append((k['id'], round(max(d for _, d in m), 2)))
        continue
    sh = [[round(s, 2), v[1], v[2]] for (s, _), v in zip(m, shape)]
    bodies = []
    for b in k['bodies']:
        b = dict(b); b['s'] = [round(to24(k['side'], x)[0], 2) for x in b['s']]; bodies.append(b)
    inv = nsinv[k['id']]
    K.append(dict(id=k['id'], side=k['side'], scheme=k['scheme'], shape=sh, width=k['width'], bodies=bodies,
                  **({'profile': k['profile']} if 'profile' in k else {}),
                  mapped_from='nordschleife %s %.1f-%.1f (max line distance %.3f m)' % (
                      k['id'], shape[0][0], shape[-1][0], max(d for _, d in m)),
                  evidence=inv['evidence'], checked=inv['checked'], notes=inv['notes']))
if skipped:
    print('NOT mapped (line distance > %.2f m):' % MAP_TOL, skipped)

SRC = 'DOP 2023 24h strips by eye (4 px/m sheets, 12 px/m end tiles)'


def k(id, side, s0, s1, ev, notes='', tin=0, tout=0, eye=None):
    d = dict(id=id, side=side, s0=s0, s1=s1)
    if tin:
        d['tin'] = tin
    if tout:
        d['tout'] = tout
    a, b = s0 + tin + 1, s1 - tout - 1
    n = max(1, int(round((b - a) / 120)))
    cut = [round(a + (b - a) * i / n, 1) for i in range(n + 1)]
    d['bodies'] = [[cut[i], cut[i + 1]] for i in range(n)]
    d['scheme'] = 'redWhite'
    if eye:
        d['eye'] = eye
        notes = (notes + ', ' if notes else '') + 'by eye e %.2f..%.2f (kerb_build falls back to it)' % tuple(eye)
    chk = []
    for i in ev:
        for x in EV[i]['seen_in']:
            tag = x['src'] + ('@%gs' % x['t'] if x.get('t') is not None else '')
            if tag not in chk:
                chk.append(tag)
    d['evidence'] = ev
    d['checked'] = 'onboard' if any(c.startswith('dm:') for c in chk) else 'photo' if chk else 'DOP only'
    d['notes'] = SRC + (', ' + notes if notes else '') + ('; catalogue %s (%s): %s' % (
        ', '.join('#%d %s %s' % (i, EV[i]['seg'], EV[i]['side']) for i in ev),
        ', '.join(sorted(set(EV[i]['confidence'] for i in ev))), ' '.join(chk)) if ev else '; not in the catalogue')
    K.append(d)


t13 = next(x for x in K if x['id'] == 'T13 straight left')
link_end = round(t13['shape'][0][0] - 0.1, 1)
# ---- GP part, 24h lap stations (m from the chequered start/finish band)
k('GP T1 outside', 'L', 499, 618, [111], 'start in shadow +-2 m; green-painted run-off beyond its end')
k('GP T1 apex', 'R', 618.5, 657, [112])
k('Variante 24h right', 'R', 776, 846.5, [114], 'comes in off the curve of the Variante junction (10 m entry taper)', tin=10)
k('Muellenbach link left', 'L', 1126.5, 1266.5, [116])
k('Ford-Kurve right', 'R', 1267, 1398, [118])
k('Ford-Kurve left', 'L', 1356, 1481, [119], 'green-painted run-off beyond')
k('Goodyear-Kehre right', 'R', 1846.5, 2026, [120], 'catalogue: thick, looks raised (profile not set: unresolved)')
k('Goodyear-Kehre left', 'L', 1999, 2094, [121], 'on green-painted run-off')
k('Michael-Schumacher-S 1 right', 'R', 2233, 2305.5, [122])
k('Michael-Schumacher-S 2 left', 'L', 2289, 2505, [124], 'green paint beyond')
k('Michael-Schumacher-S 2 right', 'R', 2445, 2520, [123], 'faint start +-5 m')
k('Sprintstrecke 8 left', 'L', 2662, 2747, [125])
k('Sprintstrecke 10 right', 'R', 2905, 3006, [127], 'green-painted run-off beyond; ends at the junction')
k('Sprintstrecke 11 right', 'R', 3048, 3181.5, [128], 'catalogue: thick-striped, raised-looking (profile not set: unresolved)')
k('Sprintstrecke 11 left', 'L', 3111, 3171, [129], 'green paint after it')
k('Sprintstrecke 13 right', 'R', 3500, 3596, [130])
k('NGK-Schikane right', 'R', 4043.5, 4166.5, [132, 135], 'one kerb in 2023; a pale concrete wedge beyond', eye=[0.08, 1.05])
k('GP link left', 'L', 4096, link_end, [133, 134], 'comes in off the curve of the NGK junction (12 m entry taper), '
  'then one kerb with the NS "T13 straight left" (mapped from the NS, it continues it from NS 108)', tin=12)
h4 = next(x for x in K if x['id'] == 'Hohenrain 4 left')
k('Hohenrain 4 left, 24h end', 'L', round(h4['shape'][-1][0] + 0.1, 1), 25002.5, [108, 110], 'the last 22 m of the NS '
  '"Hohenrain 4 left" (carried over up to NS 20720), where the 24h white line leaves the NS one into the GP link; '
  'measured on the 24h strips')
k('Sprintstrecke 16 left', 'L', 25123, 25221, [109], 'green paint in its middle')
k('S/F approach right 1', 'R', 25140, 25237, [], 'red/white blocks along the right edge before the start/finish (pit entry '
  'side); not in any onboard of the catalogue')
k('S/F approach right 2', 'R', 25260, 25311, [], 'as the first; start +-3 m', eye=[0.08, 1.0])

K.sort(key=lambda x: (x['shape'][0][0] if 'shape' in x else x['s0']))
ABOUT = ('Nuerburgring 24h layout (game layout nurburgring24h) kerbs. Lap stations from the chequered start/finish band. '
         'The Nordschleife part carries the Nordschleife kerbs IDENTICAL (shape, width, bodies copied from '
         'anchors/nordschleife_kerbs.json; every vertex moved by geometry onto the 24h white line of its side, '
         'nurburgring_kerbs_work/make_inv_24h.py; `mapped_from`); their notes are the NS ones. The GP part was read by eye '
         'on the 24h 2023 DOP strips like the Nordschleife and checked against the catalogue GP entries (2023/2024 24h '
         'onboards, NLS 2025, Mapillary 2023). All red/white. Not logged: kerbs on junction mouths that curve away from the '
         'race edge (GP-link and Sprint short-cut junctions), the painted NGK-Schikane left island (green/white, a short '
         'red/white piece ~4019-4024; catalogue: yellow element, type unknown), the Variante left diagonal-striped element '
         '(catalogue #113: not on the race edge within 3 m in the 2023 photo), the Sprintstrecke 10 left green-painted '
         'shape (catalogue #126 kerb not seen in 2023), the Muellenbach link right (catalogue #117, junction lines only).')
json.dump(dict(about=ABOUT, kerbs=K), open('anchors/nurburgring24h_kerbs_inventory.json', 'w', encoding='utf-8', newline='\n'),
          indent=1, ensure_ascii=False)
print(len(K), 'kerbs:', sum('shape' in x for x in K), 'mapped from NS,', sum('shape' not in x for x in K), 'GP part;',
      sum(x['side'] == 'L' for x in K), 'L', sum(x['side'] == 'R' for x in K), 'R')
