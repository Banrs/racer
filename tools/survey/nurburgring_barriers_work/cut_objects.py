"""Barrier/structure LiDAR products from the 2025 LAZ tiles (the pipeline kept only ground points).

    python nurburgring_barriers_work/cut_objects.py [tile names ...]   (default: every tile in ND/lidar_tiles.txt)

Per 1 km tile (downloaded through netgate into ND/laz_dl/, deleted after the cut) -> ND/objects/<E>_<N>.npz:
  band raster: 0.25 m cells (native EPSG:25832, index = floor(E*4), floor(N*4)) holding the MAX z of the non-ground
      returns (all classes except 2 ground, 7/18 noise) 0.10-3.5 m above the DGM1 2025, within 82 m of either
      planform centreline (barriers, walls, tyre walls, fences, gantry legs).  keys ix, iy (int32), zmax (f32), cnt.
  over: raw returns 2.5-25 m above the DGM1 within 14 m of either centreline (bridges, gantries, canopy): x, y (f64), z,
      hag (f32), cls (u8).
"""
import subprocess
import sys
import time
from pathlib import Path

import laspy
import numpy as np
import rasterio
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nurburgring_ground as NG
from nurburgring_sources import ND, RAW, frame, EPSG

OUT = ND / 'objects'
DL = ND / 'laz_dl'
URL = 'https://geobasis-rlp.de/data/las/current/las/{}'
CELL = 0.25


def centre_tree():
    fr = frame()
    pts = []
    for name in ('nordschleife', 'nurburgring24h'):
        c = NG.planform(name)['centre']
        E, N = fr.native(EPSG, c[:, 0], c[:, 1])
        pts.append(np.column_stack([E, N]))
    return cKDTree(np.vstack(pts))


def cut(path, tree, e0, n0):
    with rasterio.open(RAW / 'dgm1' / f'dgm1_32_{e0 // 1000}_{n0 // 1000}_1_rp_2025.tif') as ds:
        D = ds.read(1).astype(np.float64); tr = ds.transform
    band = {}
    over = []
    with laspy.open(path) as fh:
        for las in fh.chunk_iterator(5_000_000):
            c = np.asarray(las.classification)
            X = np.asarray(las.x); Y = np.asarray(las.y)
            k = np.nonzero((c != 2) & (c != 7) & (c != 18) & (X >= e0) & (X < e0 + 1000) & (Y >= n0) & (Y < n0 + 1000))[0]
            if not len(k):
                continue
            x, y = X[k], Y[k]
            d, _ = tree.query(np.column_stack([x, y]), distance_upper_bound=83)
            m = np.isfinite(d) & (d <= 82)
            k, x, y, d = k[m], x[m], y[m], d[m]
            z = np.asarray(las.z)[k]
            # DGM1 bilinear (pixel centres at tr*(col+0.5,row+0.5))
            fc = (x - tr.c) / tr.a - 0.5; fr_ = (y - tr.f) / tr.e - 0.5
            c0 = np.clip(np.floor(fc).astype(int), 0, D.shape[1] - 2); r0 = np.clip(np.floor(fr_).astype(int), 0, D.shape[0] - 2)
            u = np.clip(fc - c0, 0, 1); v = np.clip(fr_ - r0, 0, 1)
            g = (D[r0, c0] * (1 - u) * (1 - v) + D[r0, c0 + 1] * u * (1 - v) + D[r0 + 1, c0] * (1 - u) * v
                 + D[r0 + 1, c0 + 1] * u * v)
            h = z - g
            b = (h >= 0.10) & (h <= 3.5)
            if b.any():
                ix = np.floor(x[b] / CELL).astype(np.int64); iy = np.floor(y[b] / CELL).astype(np.int64)
                key = ix * 10_000_000 + iy
                zz = z[b].astype(np.float32)
                o = np.lexsort((zz, key)); key, zz = key[o], zz[o]
                last = np.r_[key[1:] != key[:-1], True]
                cnt = np.diff(np.r_[-1, np.flatnonzero(last)])
                for kk, zm, cn in zip(key[last], zz[last], cnt):
                    old = band.get(kk)
                    band[kk] = (max(zm, old[0]), old[1] + cn) if old else (zm, cn)
            o = (h > 2.5) & (h <= 25) & (d <= 14)
            if o.any():
                over.append(np.column_stack([x[o], y[o], z[o], h[o], c[k][o]]))
    keys = np.fromiter(band.keys(), np.int64, len(band))
    vals = np.array(list(band.values()), np.float64).reshape(-1, 2)
    O = np.vstack(over) if over else np.zeros((0, 5))
    np.savez_compressed(OUT / f'{e0 // 1000}_{n0 // 1000}.npz', ix=(keys // 10_000_000).astype(np.int32),
                        iy=(keys % 10_000_000).astype(np.int32), zmax=vals[:, 0].astype(np.float32),
                        cnt=vals[:, 1].astype(np.int32), x=O[:, 0], y=O[:, 1], z=O[:, 2].astype(np.float32),
                        hag=O[:, 3].astype(np.float32), cls=O[:, 4].astype(np.uint8))
    return len(keys), len(O)


def main(names):
    OUT.mkdir(parents=True, exist_ok=True); DL.mkdir(parents=True, exist_ok=True)
    tree = centre_tree()
    for name in names:
        e, n = map(int, name.split('_')[2:4])
        if (OUT / f'{e}_{n}.npz').exists():
            continue
        t = time.time()
        f = DL / name
        r = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'netgate.py'), 'stream', URL.format(name),
                            str(f)], capture_output=True, text=True)
        if not f.exists():
            print(name, 'DOWNLOAD FAILED', r.stdout[-300:], r.stderr[-300:], flush=True); continue
        t1 = time.time()
        nb, no = cut(f, tree, e * 1000, n * 1000)
        f.unlink()
        print(f'{name}: {nb} band cells, {no} overhead pts; dl {t1 - t:.0f} s, cut {time.time() - t1:.0f} s', flush=True)


if __name__ == '__main__':
    names = sys.argv[1:] or [l.split()[0] for l in open(ND / 'lidar_tiles.txt') if l.strip()]
    main(names)
