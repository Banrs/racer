"""Structures over the track from the raw 2025 LiDAR returns (ND/objects/*.npz 'over' points, 2.5-25 m above the
DGM1, within 14 m of a centreline): project them on the layout's lap, keep those over the carriageway (between the
white lines + 0.5 m), and print the along-track clusters with their heights above the road (DGM1 = the road under a
bridge/gantry; checked against surface.npz where the LiDAR has ground) and class mix.
    python nurburgring_barriers_work/structures.py <layout> [s0 s1]      (LAP stations)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nurburgring_ground as NG
from nurburgring_sources import ND, frame, EPSG


def lap_points(name):
    fr = frame()
    P = np.load(NG.out_dir(name) / 'lap.npz')
    c = P['centre']
    E, N = fr.native(EPSG, c[:, 0], c[:, 1])
    C = np.column_stack([E, N])
    t = np.roll(C, -1, 0) - np.roll(C, 1, 0); t /= np.hypot(*t.T)[:, None]
    nv = np.column_stack([-t[:, 1], t[:, 0]])          # left normal (native E/N is right-handed like local)
    A = [np.load(f) for f in sorted((ND / 'objects').glob('*.npz'))]
    X = np.concatenate([a['x'] for a in A]); Y = np.concatenate([a['y'] for a in A])
    Z = np.concatenate([a['z'] for a in A]); H = np.concatenate([a['hag'] for a in A]); K = np.concatenate([a['cls'] for a in A])
    d, j = cKDTree(C).query(np.column_stack([X, Y]))
    v = np.column_stack([X, Y]) - C[j]
    s = j + np.einsum('ij,ij->i', v, t[j]); off = np.einsum('ij,ij->i', v, nv[j])
    inside = (off <= P['wl'][j] + 0.5) & (off >= -P['wr'][j] - 0.5)
    return P, s, off, Z, H, K, inside, j


def main(name, r0=None, r1=None):
    P, s, off, Z, H, K, inside, j = lap_points(name)
    n = len(P['centre'])
    veg = np.isin(K, (3, 4, 5))
    m = inside & ~veg
    if r0 is not None:
        m &= (s >= r0) & (s <= r1)
    hist = np.bincount(np.floor(s[m]).astype(int) % n, minlength=n)
    occ = hist >= 3
    idx = np.flatnonzero(occ)
    if not len(idx):
        print('nothing'); return
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 3) + 1)
    for g in groups:
        a, b = g[0], g[-1]
        sel = m & (s >= a) & (s < b + 1)
        cls = np.bincount(K[sel], minlength=20)
        cover = np.ptp(off[sel]) if sel.sum() > 2 else 0
        w = P['wl'][a] + P['wr'][a]
        print(f'{name} s {a:6d}-{b:6d} ({b - a + 1:3d} m): n {sel.sum():5d} hag p5 {np.percentile(H[sel], 5):5.2f} '
              f'p50 {np.median(H[sel]):5.2f} p95 {np.percentile(H[sel], 95):5.2f}; across {off[sel].min():+6.1f}..{off[sel].max():+6.1f} '
              f'(road {-P["wr"][a]:+.1f}..{P["wl"][a]:+.1f}); classes ' +
              ' '.join(f'{c}:{cls[c]}' for c in np.flatnonzero(cls)) + f'; centre s {np.median(s[sel]):.1f}')


if __name__ == '__main__':
    a = sys.argv[1:]
    main(NG.layout_name(a[0]), *(float(x) for x in a[1:3]))
