"""Overhead structures from the raw LiDAR HD points (January 2024): for each candidate lap station, the points over
the carriageway within +-20 m along, split into the road surface and the structure above it.

    python sarthe_barriers_work/structures.py [s s ...]

Per structure: along-extent of the part over the road (where the points over 2.5 m sit), top (95th percentile of
height above the road), underside (5th percentile of the heights over the road, which on a lattice portal is the
bottom chord seen through the lattice; on a deck the LiDAR sees mostly the top, so the underside is a lower bound only
where the side faces are seen), and the posts/abutments: columns of points from 0.5 m up to the structure just outside
the road edges (their across positions give the span). Heights are above the local road surface (surface.npz z).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sarthe_sources import frame, SDATA, EPSG  # noqa: E402
from sarthe_lidar import lidar_tile_for  # noqa: E402

CANDIDATES = [188, 1043, 1783, 7270, 8526.5, 9091.5, 9969.5, 10382, 11849, 12768, 13001.5]


def points(fr, cx, cy, r):
    import laspy
    X, Y = fr.native(EPSG, np.array([cx]), np.array([cy]))
    X, Y = float(X[0]), float(Y[0])
    files = {lidar_tile_for(X + dx, Y + dy) for dx in (-r, 0, r) for dy in (-r, 0, r)} - {None}
    out = []
    for f in files:
        with laspy.CopcReader.open(f) as rd:
            p = rd.query(laspy.copc.Bounds(mins=np.array([X - r, Y - r]), maxs=np.array([X + r, Y + r])))
            if len(p):
                out.append(np.column_stack([np.asarray(p.x), np.asarray(p.y), np.asarray(p.z),
                                            np.asarray(p.classification)]))
    P = np.concatenate(out)
    x, y = fr.local(EPSG, P[:, 0], P[:, 1])
    return np.column_stack([x, y, P[:, 2], P[:, 3]])


def main(cands, layers=False):
    fr = frame()
    lap = np.load(SDATA / 'lap.npz'); su = np.load(SDATA / 'surface.npz')
    C = lap['centre']; n = len(C); ds = float(lap['ds'])
    for sa in cands:
        s, AH = (float(sa.split('/')[0]), float(sa.split('/')[1])) if '/' in str(sa) else (float(sa), 20.0)
        i = int(round(s / ds)) % n
        t = C[(i + 2) % n] - C[(i - 2) % n]; t /= np.hypot(*t)
        nl = np.array([-t[1], t[0]])                       # left normal
        wl, wr = float(lap['wl'][i]), float(lap['wr'][i])
        P = points(fr, C[i, 0], C[i, 1], 32.0)
        d = P[:, :2] - C[i]
        a = d @ t; c = d @ nl                              # along, across (left +)
        zrow = su['z'][i]
        if not np.isfinite(zrow).all():                     # the surface is masked under decks: bridge the rows
            k0 = next(k for k in range(1, 200) if np.isfinite(su['z'][(i - k) % n]).all())
            k1 = next(k for k in range(1, 200) if np.isfinite(su['z'][(i + k) % n]).all())
            zrow = (su['z'][(i - k0) % n] * k1 + su['z'][(i + k1) % n] * k0) / (k0 + k1)
        zr = np.interp(c, su['off'][i], zrow)               # off is left-positive like c; clamped beyond the edges
        zr = zr + (a * 0)                                   # (level along the +-32 m window; grades are small here)
        h = P[:, 2] - zr
        cl = P[:, 3]
        over = (np.abs(a - (s - round(s))) < AH) & (c < wl) & (c > -wr) & (h > 2.5) & (cl != 2) & (cl != 65)
        if over.sum() < 5:
            print(f's {s}: no structure over the road ({over.sum()} pts)')
            continue
        a0, a1 = np.percentile(a[over], [2, 98])
        hb, hm, ht = np.percentile(h[over], [5, 50, 95])
        # posts: points 0.5 m .. (hb - 0.3) high, within the along-extent +-1.5 m, outside the carriageway
        band = (a > a0 - 1.5) & (a < a1 + 1.5) & (h > 0.6) & (h < hb - 0.3) & (cl != 2)
        cs = np.sort(c[band])
        postL = cs[cs >= wl][:].tolist(); postR = cs[cs <= -wr].tolist()
        def first(v, sign):
            if not v:
                return None
            v = np.array(v) * sign
            hist, edges = np.histogram(v, bins=np.arange(0, 40.5, 0.5))
            k = np.flatnonzero(hist >= 15)
            return None if not len(k) else round(float(edges[k[0]] + 0.25) * sign, 1)
        pl, pr = first(postL, 1), first(postR, -1)
        span = (pl - pr) if pl is not None and pr is not None else None
        # how far across does the structure itself reach (beyond the road)?
        hi = (np.abs(a - (a0 + a1) / 2) < max(3, (a1 - a0) / 2 + 1)) & (h > hb - 0.5) & (h < ht + 1.5) & (cl != 2)
        cx0, cx1 = np.percentile(c[hi], [1, 99])
        print(f's {s}: over-road pts {over.sum()}, along {a0:+.1f}..{a1:+.1f} (centre s {s + (a0 + a1) / 2:.1f}, depth {a1 - a0:.1f} m); '
              f'h underside(p5) {hb:.2f} median {hm:.2f} top(p95) {ht:.2f}; road wl {wl:.1f} wr {wr:.1f}; '
              f'posts L {pl} R {pr} span {span if span is None else round(span, 1)}; structure across {cx1:+.1f}..{cx0:+.1f}; '
              f'classes {dict(zip(*np.unique(cl[over].astype(int), return_counts=True)))}')
        # height profile across the road under the structure: min h of structure points per 2 m across
        prof = []
        for cc in np.arange(-wr, wl + 0.01, 2.0):
            m = over & (np.abs(c - cc) < 1.0)
            prof.append(f'{cc:+.0f}:{np.percentile(h[m], 5):.1f}' if m.sum() > 2 else f'{cc:+.0f}:-')
        print('    underside across (p5 per 2 m):', ' '.join(prof))
        if layers:   # height layers of the structure over the road, and side-face returns just beyond the road edges
            hist, ed = np.histogram(h[over], bins=np.arange(2.5, ht + 1.0, 0.5))
            print('    layers over road (h: count):', ' '.join(f'{e:.1f}:{k}' for e, k in zip(ed, hist) if k))
            side = (np.abs(a - (a0 + a1) / 2) < (a1 - a0) / 2 + 0.5) & ((c > wl) | (c < -wr)) & (np.abs(c) < 9) & (h > 2.5) & (cl != 2)
            hist, ed = np.histogram(h[side], bins=np.arange(2.5, ht + 1.0, 0.5))
            print('    beside road |c|<9 (h: count):', ' '.join(f'{e:.1f}:{k}' for e, k in zip(ed, hist) if k))


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--layers']
    main(a or CANDIDATES, '--layers' in sys.argv)
