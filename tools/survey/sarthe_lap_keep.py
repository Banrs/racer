"""Rebuild SURVEY_DATA/sarthe/lap.npz after a local planform change WITHOUT moving any other station.

    python sarthe_lap_keep.py <old_lap.npz>

sarthe_lap.py re-samples the whole closed centreline at equal arc length, so a local change that alters the length
(a removed edge wobble moves the medial centre) shifts every station after it by up to the length change. Here the
old lap points that still lie on the new centreline (< 1 cm) are kept as they are (same station, same position,
same wl/wr); only the stretches where the centreline really changed are re-sampled, between the first and last
unchanged point, with the same number of stations (spacing differs by well under 1 mm). L and ds are kept from the
old file so station <-> metre stays as the kerb / run-off / barrier anchors were built."""
import sys
import numpy as np
from scipy.spatial import cKDTree

import lap
import planform
from common import tangents_closed
from sarthe_sources import SDATA

TH = 0.01       # m: an old lap point is "unchanged" if it lies within this of the new centreline (dense copy every 1 cm)
PAD = 2         # stations re-sampled either side of the changed stretch
RAYPAD = 20     # stations whose wl/wr are re-measured either side (rays reach the changed edge ~ a few m)


def run(old_path):
    old = np.load(old_path)
    P = np.load(SDATA / 'planform.npz')
    new = lap.build(P, float(old['s0_index']))
    co = old['centre']; n = len(co)
    sp = lap.periodic_spline(new['centre'])
    u = np.linspace(0, n, n * 100 + 1)[:-1]
    D = sp(u)
    arc = np.r_[0, np.cumsum(np.hypot(*(np.roll(D, -1, 0) - D).T))]       # arc length at u (closed)
    d, di = cKDTree(D).query(co)
    changed = d > TH
    idx = np.flatnonzero(changed)
    runs = []
    for i in idx:
        if runs and i - runs[-1][1] <= 6:
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i)])
    cc = co.copy()
    for a, b in runs:
        a -= PAD; b += PAD
        i0, i1 = (a - 1) % n, (b + 1) % n
        assert not changed[[i0, i1]].any()
        s_a = arc[di[i0]]; s_b = arc[di[i1]]
        if s_b < s_a:
            s_b += arc[-1]
        k = np.arange(a, b + 1)
        sk = s_a + (s_b - s_a) * (k - (a - 1)) / (b + 1 - (a - 1))
        sk = sk % arc[-1]
        cc[k % n] = np.c_[np.interp(sk, arc[:-1], D[:, 0], period=arc[-1]), np.interp(sk, arc[:-1], D[:, 1], period=arc[-1])]
        print(f'stretch {a}-{b}: {b - a + 1} stations re-sampled; old length {np.hypot(*np.diff(co[a - 1:b + 2], axis=0).T).sum():.3f} m, '
              f'new {np.hypot(*np.diff(cc[(np.arange(a - 1, b + 2)) % n], axis=0).T).sum():.3f} m')
    t, nv = tangents_closed(cc)
    wl = planform.ray_hits(cc, nv, P['EL']); wr = planform.ray_hits(cc, -nv, P['ER'])
    assert not (np.isnan(wl).any() or np.isnan(wr).any())
    keep = np.ones(n, bool)
    for a, b in runs:
        keep[np.arange(a - PAD - RAYPAD, b + PAD + RAYPAD + 1) % n] = False
    print(f'outside the re-measured stretches, rays vs old wl/wr: max {np.abs(wl - old["wl"])[keep].max() * 1000:.2f} / '
          f'{np.abs(wr - old["wr"])[keep].max() * 1000:.2f} mm (chord-level; old values kept there)')
    wl = np.where(keep, old['wl'], wl); wr = np.where(keep, old['wr'], wr)
    np.savez(SDATA / 'lap.npz', centre=cc, wl=wl, wr=wr, C0=old['C0'], s0_index=old['s0_index'], L=old['L'], ds=old['ds'])
    print('written', SDATA / 'lap.npz', f'(actual closed length {np.hypot(*(np.roll(cc, -1, 0) - cc).T).sum():.3f} m; L/ds kept at '
          f'{float(old["L"]):.3f} / {float(old["ds"]):.6f})')


if __name__ == '__main__':
    run(sys.argv[1])
