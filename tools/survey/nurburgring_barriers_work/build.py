"""build.py: runs/<layout>_<side><n>.py -> ../anchors/<layout>_barriers.json, with the Spa/Le Mans checks.

    python nurburgring_barriers_work/build.py nordschleife
    python nurburgring_barriers_work/build.py nurburgring24h

Run files hold RUNS = [(type, [(s, e), ...][, note]), ...], GAPS, FENCE in LAP stations of their layout. The 24h file is
the Nordschleife's runs mapped by geometry onto the 24h lap over the shared part (24h lap SH0..SH1: the 24h centre within
0.15 m of the NS centre; the stations are carried through the world position of the centre point, e unchanged, as the
white lines are the same to p95 22 mm), plus runs/nurburgring24h_<side><n>.py over the GP part and the T13 links.
The JSON is written in PLANFORM stations (s_plan = (s_lap + s0_index) mod n), as the exporter reads it.
"""
import glob, os, re, sys
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from common import write_anchor
TYPES = {'armco', 'wall', 'tires', 'pitwall', 'none'}
SD = os.environ.get('SURVEY_DATA', '')
LAYOUT = sys.argv[1]
lap = np.load(os.path.join(SD, LAYOUT, 'lap.npz'))
S0I, N = float(lap['s0_index']), len(lap['centre'])
NOTE = ('Nürburgring %s, first trackside barrier per side. Run limits, types and gaps set by hand on the straightened '
        'lap strips (DOP20 2023 colour, 2025 LiDAR ground reflectance) beside the 2025 LiDAR object height (raw returns '
        're-fetched and cut for this: nurburgring_barriers_work/cut_objects.py); positions traced from numbers (LiDAR '
        'object face, 0.25 m cell max). Types checked against race-day evidence (anchors/nurburgring_raceday.json) and '
        'race onboards. See tools/survey/HANDOFF_nurburgring.md (Barriers).' % LAYOUT)


def read_runs(layout):
    res = {'L': [], 'R': [], 'gaps': {'L': [], 'R': []}, 'fence': {'L': [], 'R': []}}
    for side in 'LR':
        files = sorted(glob.glob(os.path.join(HERE, 'runs', f'{layout}_{side}*.py')),
                       key=lambda p: int(re.findall(r'(\d+)\.py$', p)[0]))
        for p in files:
            ns = {}
            exec(open(p).read(), ns)
            for item in ns['RUNS']:
                r = {'type': item[0], 'pts': [[float(s), float(e)] for s, e in item[1]]}
                if len(item) > 2 and item[2]:
                    r['note'] = item[2]
                res[side].append(r)
            res['gaps'][side] += [list(map(float, g)) for g in ns.get('GAPS', [])]
            res['fence'][side] += [list(map(float, g)) for g in ns.get('FENCE', [])]
    return res


def ns_to_24h():
    """NS lap station -> 24h lap station over the shared part (and the shared range on the 24h lap)."""
    a = np.load(os.path.join(SD, 'nordschleife', 'lap.npz'))
    A, B = a['centre'], lap['centre']
    t = np.roll(B, -1, 0) - np.roll(B, 1, 0); t /= np.hypot(*t.T)[:, None]
    d, j = cKDTree(B).query(A)
    v = A - B[j]
    perp = np.abs(v[:, 0] * t[j, 1] - v[:, 1] * t[j, 0])
    s24 = j + np.einsum('ij,ij->i', v, t[j])
    ok = perp < 0.15
    idx = np.flatnonzero(ok)
    g = max(np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1), key=len)
    ns0, ns1 = g[0] + 2, g[-1] - 2                     # NS lap stations of the shared run, 2 m inside its ends
    f = lambda s: np.interp(s, np.arange(ns0, ns1 + 1), s24[ns0:ns1 + 1])
    return f, (ns0, ns1), (float(f(ns0)), float(f(ns1)))


def clip_run(pts, a, b):
    p = np.asarray(pts, float)
    if p[-1, 0] < a or p[0, 0] > b:
        return None
    s = p[:, 0]
    inner = [q for q in p.tolist() if a < q[0] < b]
    out = []
    if s[0] <= a:
        out.append([a, float(np.interp(a, s, p[:, 1]))])
    out += inner
    if s[-1] >= b:
        out.append([b, float(np.interp(b, s, p[:, 1]))])
    return out if len(out) >= 2 else None


res_lap = read_runs(LAYOUT)
if LAYOUT == 'nurburgring24h':
    f, (ns0, ns1), (h0, h1) = ns_to_24h()
    print(f'shared: NS lap {ns0}..{ns1} -> 24h lap {h0:.1f}..{h1:.1f}')
    for side in 'LR':                              # own runs only outside the shared part
        own = []
        for r in res_lap[side]:
            for a_, b_ in ((h1, N), (0, h0)):
                c = clip_run(r['pts'], a_, b_)
                if c:
                    own.append(dict(r, pts=c))
        res_lap[side] = own
        for key in ('gaps', 'fence'):
            res_lap[key][side] = [g for g in res_lap[key][side] if g[0] >= h1 or g[1] <= h0]
    NSR = read_runs('nordschleife')
    for side in 'LR':
        for r in NSR[side]:
            c = clip_run(r['pts'], ns0, ns1)
            if c:
                rr = {'type': r['type'], 'pts': [[round(float(f(s)), 2), e] for s, e in c]}
                if 'note' in r: rr['note'] = r['note']
                res_lap[side].append(rr)
        for key in ('gaps', 'fence'):
            for a, b in NSR[key][side]:
                if b > ns0 and a < ns1:
                    res_lap[key][side].append([round(float(f(max(a, ns0))), 2), round(float(f(min(b, ns1))), 2)])
ok = True
for side in 'LR':
    res_lap[side].sort(key=lambda r: r['pts'][0][0])
    prev = None
    cov = np.zeros(N, bool)
    for r in res_lap[side]:
        pts = r['pts']
        assert r['type'] in TYPES, r['type']
        for a, b in zip(pts, pts[1:]):
            assert b[0] >= a[0], (side, r['type'], a, b)
            assert b[0] - a[0] <= 25.01, ('vertex spacing', side, a, b)
        for s, e in pts:
            assert -1 <= e <= 70, (side, s, e)
        if prev is not None and pts[0][0] - prev > 1:
            print(f'{side}: coverage break {prev} -> {pts[0][0]}'); ok = False
        prev = pts[-1][0] if prev is None else max(prev, pts[-1][0])
        cov[np.arange(int(np.ceil(pts[0][0])), int(np.floor(pts[-1][0])) + 1) % N] = True
    cnt = {}
    for r in res_lap[side]:
        cnt[r['type']] = cnt.get(r['type'], 0) + r['pts'][-1][0] - r['pts'][0][0]
    print(f'{side}: {len(res_lap[side])} runs, coverage {cov.mean():.2%} | ' + ', '.join(f'{k} {v / 1000:.2f} km' for k, v in sorted(cnt.items()))
          + f" | fence {sum(b - a for a, b in res_lap['fence'][side]) / 1000:.2f} km, gaps {len(res_lap['gaps'][side])}")

to_plan = lambda s: round((s + S0I) % N, 2)
res = {'note': NOTE, 'units': ('s = PLANFORM station (m; lap station = (s - s0_index) mod n, s0_index %.4f, n %d), '
                               'e = m beyond the white-line centre of that side' % (S0I, N)),
       'L': [], 'R': [], 'gaps': {'L': [], 'R': []}, 'fence': {'L': [], 'R': []}}
for side in 'LR':
    res[side] = [dict({'type': r['type'], 'pts': [[to_plan(s), round(e, 2)] for s, e in r['pts']]}, **({'note': r['note']} if 'note' in r else {}))
                 for r in res_lap[side]]
    res['gaps'][side] = [[to_plan(a), to_plan(b)] for a, b in res_lap['gaps'][side]]
    fl = []
    for a, b in res_lap['fence'][side]:            # fence ranges are applied without unwrapping: split at the seam
        pa, pb = (a + S0I) % N, (b + S0I) % N
        fl += [[round(pa, 2), round(pb, 2)]] if pb > pa else [[round(pa, 2), N - 0.01], [0.0, round(pb, 2)]]
    res['fence'][side] = fl
OUT = os.path.join(HERE, '..', 'anchors', f'{LAYOUT}_barriers.json')
write_anchor(OUT, res)
print('wrote', os.path.normpath(OUT))
