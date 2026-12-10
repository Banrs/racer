"""Building fronts beside the track from the DOM1 2025 (1 m first-return surface) minus the DGM1 2025:
per station, the first e (0.25 m steps, nearest DOM1 cell) where DOM1 - DGM1 exceeds H (default 2.5 m), and the
band-raster ridge (top_lap.npz) for comparison.   (1 m cells: +-0.5 m; used for the pit garages.)
    python nurburgring_barriers_work/dom_front.py <layout> <L|R> s0 s1 [every] [--h 2.5] [--e0 0]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nurburgring_ground as NG
from nurburgring_sources import RAW, EPSG, frame
from nurburgring_strips import row_frames, E
from raster import GeoTiffMosaic

a = sys.argv[1:]
opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
pos = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or not a[i - 1].startswith('--'))]
name, side, s0, s1 = NG.layout_name(pos[0]), pos[1], float(pos[2]), float(pos[3])
every = float(pos[4]) if len(pos) > 4 else 10.0
H, e0 = opt('--h', 2.5), opt('--e0', 0.0)
fr = frame()
P = np.load(NG.out_dir(name) / 'lap.npz')
n = len(P['centre'])
st = np.arange(s0, s1 + 1e-9, every) % n
s, cc, nn, wl, wr = row_frames(P['centre'], P['wl'], P['wr'])
i = np.round(st / 0.5).astype(int) % len(s)
sg = 1 if side == 'L' else -1
w = (wl if side == 'L' else wr)[i]
ee = E[E >= e0]
Q = cc[i][:, None, :] + nn[i][:, None, :] * (sg * (w[:, None] + ee[None, :]))[..., None]
Xn, Yn = fr.native(EPSG, Q[..., 0].ravel(), Q[..., 1].ravel())
Xn = np.asarray(Xn); Yn = np.asarray(Yn)
files = lambda p: sorted(set(RAW / p / f'{p}_32_{int(x // 1000)}_{int(y // 1000)}_1_rp_2025.tif' for x, y in zip(Xn[::50], Yn[::50])))
dom = GeoTiffMosaic([f for f in files('dom1') if f.exists()], EPSG, fr).sample_native(np.floor(Xn) + 0.5, np.floor(Yn) + 0.5)
dgm = GeoTiffMosaic([f for f in files('dgm1') if f.exists()], EPSG, fr).sample_native(Xn, Yn)
h = (dom - dgm).reshape(Q.shape[:2])
for k, x in enumerate(st):
    j = np.flatnonzero(h[k] > H)
    print(f'{side} {x:8.1f}: DOM front e {ee[j[0]] if len(j) else np.nan:6.2f}  (h there {h[k, j[0]] if len(j) else np.nan:5.1f}, max {np.nanmax(h[k]):5.1f})')
