"""Cut the LVermGeoRP 2025 LiDAR tiles (LAZ, 1 km, EPSG:25832) into compact corridor blocks.

For every 1 km tile: the ground points (class 2) within CORRIDOR m of either OSM lap (both layouts), stored per 250 m
block as SURVEY_DATA/nurburgring/lidar/<E>_<N>.npz (E, N = block's lower-left corner, metres); the ground points from
CORRIDOR to WIDE m (run-off, phase 2) go to SURVEY_DATA/nurburgring/lidar_ring/<E>_<N>.npz in the same format, so the
planform stages read only the narrow set:
    dx, dy   uint16  position in the block (cm)
    z        float32 height (DHHN2016, m)
    refl     int16   RIEGL reflectance (0.01 dB; -20..0 for ordinary targets, paint is the brightest ground return)
    inten    uint16  LAS intensity
    strip    uint16  point source id (flight strip)
    ret      uint8   return number * 16 + number of returns
    scan     int8    scan angle rank (deg)
    pw       uint16  RIEGL echo pulse width (0.1 ns): hard surfaces (asphalt, paint, concrete) ~5.2-5.4 ns, grass
                     ~5.7-5.8 ns; 0 = not available
    ud       uint8   LAS user data (provider code; 20 on asphalt, 22 on grass in the samples looked at)
The tiles are read one at a time, in chunks of CHUNK points (RAYON_NUM_THREADS threads; memory stays ~1-2 GB), and
never kept: 17 GB of LAZ become a few hundred MB.

    python nurburgring_lidar.py [tile.laz ...]     (default: every RAW/lidar/*.laz; skips tiles already cut)
"""
import os
os.environ.setdefault('RAYON_NUM_THREADS', '4')
import sys
import time
from pathlib import Path

import numpy as np
import laspy
from scipy.spatial import cKDTree

from nurburgring_sources import ND, RAW, frame, osm_lap, EPSG

CORRIDOR = 40.0
WIDE = 150.0
CHUNK = 5_000_000
BLOCK = 250
OUT = ND / 'lidar'
RING = ND / 'lidar_ring'


def corridor_tree():
    fr = frame()
    pts = []
    for lay in ('nordschleife', '24h'):
        R, _ = osm_lap(fr, lay, step=2.0)
        E, N = fr.native(EPSG, R[:, 0], R[:, 1])
        pts.append(np.column_stack([E, N]))
    return cKDTree(np.vstack(pts))


def cut_tile(path, tree, e0, n0):
    """Returns (points within CORRIDOR, points from CORRIDOR to WIDE)."""
    keys = ('x', 'y', 'z', 'refl', 'inten', 'strip', 'ret', 'scan', 'pw', 'ud', 'd')
    acc = {k: [] for k in keys}
    with laspy.open(path) as fh:
        for las in fh.chunk_iterator(CHUNK):
            c = np.asarray(las.classification)
            X = np.asarray(las.x); Y = np.asarray(las.y)
            # ground points inside the tile's nominal km square (so a block is only ever written from one tile)
            g = np.nonzero((c == 2) & (X >= e0) & (X < e0 + 1000) & (Y >= n0) & (Y < n0 + 1000))[0]
            x = X[g]; y = Y[g]
            d, _ = tree.query(np.column_stack([x, y]), distance_upper_bound=WIDE + 2.5)
            k = np.isfinite(d) & (d <= WIDE + 1.5)          # OSM lap at 2 m steps: +1 m slack
            g = g[k]
            if not len(g):
                continue
            acc['x'].append(x[k]); acc['y'].append(y[k]); acc['d'].append(d[k])
            acc['z'].append(np.asarray(las.z)[g].astype(np.float32))
            acc['refl'].append(np.round(np.asarray(las['Reflectance'])[g] * 100).astype(np.int16))
            acc['inten'].append(np.asarray(las.intensity)[g].astype(np.uint16))
            acc['strip'].append(np.asarray(las.point_source_id)[g].astype(np.uint16))
            acc['ret'].append(np.asarray(las.return_number)[g].astype(np.uint8) * 16
                              + np.asarray(las.number_of_returns)[g].astype(np.uint8))
            acc['scan'].append(np.asarray(las.scan_angle_rank)[g].astype(np.int8))
            acc['pw'].append(np.round(np.asarray(las['Pulse width'])[g] * 10).astype(np.uint16))
            acc['ud'].append(np.asarray(las.user_data)[g].astype(np.uint8))
    if not acc['x']:
        return 0, 0
    A = {k: np.concatenate(acc[k]) for k in keys}
    narrow = A['d'] <= CORRIDOR + 1.5
    return _write(A, narrow, OUT), _write(A, ~narrow, RING)


def _write(A, sel, out):
    out.mkdir(parents=True, exist_ok=True)
    x, y = A['x'][sel], A['y'][sel]
    bx = (np.floor(x / BLOCK) * BLOCK).astype(np.int64); by = (np.floor(y / BLOCK) * BLOCK).astype(np.int64)
    n = 0
    for key in set(zip(bx.tolist(), by.tolist())):
        s = (bx == key[0]) & (by == key[1])
        np.savez(out / f'{key[0]}_{key[1]}.npz',
                 dx=np.round((x[s] - key[0]) * 100).clip(0, 25000).astype(np.uint16),
                 dy=np.round((y[s] - key[1]) * 100).clip(0, 25000).astype(np.uint16),
                 **{k: A[k][sel][s] for k in ('z', 'refl', 'inten', 'strip', 'ret', 'scan', 'pw', 'ud')})
        n += int(s.sum())
    return n


def main(paths=None):
    OUT.mkdir(parents=True, exist_ok=True)
    tree = corridor_tree()
    files = [Path(p) for p in paths] if paths else sorted((RAW / 'lidar').glob('*.laz'))
    for f in files:
        e, nn = map(int, f.stem.split('_')[2:4])
        done = OUT / f'.done_{e}_{nn}'
        if done.exists():
            continue
        t = time.time()
        n, nr = cut_tile(f, tree, e * 1000, nn * 1000)
        done.write_text(f'{n} {nr}')
        print(f'{f.name}: {n} corridor ground points (+{nr} in the {CORRIDOR:g}-{WIDE:g} m ring), {time.time() - t:.1f} s',
              flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
