"""LiDAR HD intensity rasters along the Sarthe lap: a third, independent view of the paint and the asphalt edges.

IGN LiDAR HD (Jan 2024, 23-61 pts/m2 here). Ground points (class 2) within CORRIDOR m of the OSM lap are splatted
(bilinear) onto a 0.1 m grid in Lambert-93 and normalised by a Gaussian (sigma 0.2 m), so the effective resolution
is ~0.4 m: enough to place a paint line's centre (a symmetric blur does not move it), not to resolve kerb detail. Asphalt returns ~100, grass/verge ~200-300, white paint 500-700 (raw units).
Written as 8-bit greyscale PNG tiles on the orthophoto grid (500 m, 5000 px): value = intensity / 4 (clipped), so
raster.TileMosaic(..., px=5000, bands=1) reads them like a flight. The LiDAR's absolute plan accuracy is 0.5 m (spec),
so it is used to check the shape of the fitted edges (offsets differ by a constant per region), never to place them.

    python sarthe_lidar.py          -> SURVEY_DATA/sarthe/lidar_int/<x0>_<y0>.png
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from common import resample_closed, circular_smooth
from raster import TileMosaic
from sarthe_sources import frame, osm_lap, lidar_files, SDATA, EPSG, tile_keys, LRUTileMosaic

OUT = SDATA / 'lidar_int'
CORRIDOR = 30.0
CELL = 0.1
SIGMA = 2.0         # cells (0.2 m)
PX = int(500 / CELL)


def lidar_tile_for(x, y):
    xk = int(x // 1000); yk = int(y // 1000) + 1
    p = [f for f in lidar_files() if f.name.startswith(f'LHD_FXX_{xk:04d}_{yk:04d}_')]
    return p[0] if p else None


def build():
    import laspy
    fr = frame()
    lap, _ = osm_lap(fr)
    lap, _ = resample_closed(circular_smooth(lap, 4), 2.0)
    X, Y = fr.native(EPSG, lap[:, 0], lap[:, 1])
    OUT.mkdir(parents=True, exist_ok=True)
    keys = tile_keys('2025')
    for (x0, y0) in keys:
        out = OUT / f'{x0}_{y0}.png'
        if out.exists():
            continue
        near = (X > x0 - CORRIDOR) & (X < x0 + 500 + CORRIDOR) & (Y > y0 - CORRIDOR) & (Y < y0 + 500 + CORRIDOR)
        if not near.any():
            continue
        acc = np.zeros((PX, PX)); wsum = np.zeros((PX, PX))
        # 50 m blocks along the lap inside this tile
        blocks = set()
        for x, y in zip(X[near], Y[near]):
            for dx in (-CORRIDOR, 0, CORRIDOR):
                for dy in (-CORRIDOR, 0, CORRIDOR):
                    bx = int((x + dx) // 50 * 50); by = int((y + dy) // 50 * 50)
                    if x0 <= bx < x0 + 500 and y0 <= by < y0 + 500:
                        blocks.add((bx, by))
        npts = 0
        IDX, WI, WW = [], [], []
        byfile = {}
        for bx, by in blocks:
            f = lidar_tile_for(bx + 25, by + 25)
            if f is not None:
                byfile.setdefault(f, []).append((bx, by))
        for f, bl in byfile.items():
            with laspy.CopcReader.open(f) as r:
                for bx, by in bl:
                    b = laspy.copc.Bounds(mins=np.array([bx, by], float), maxs=np.array([bx + 50.0, by + 50.0]))
                    p = r.query(b)
                    if len(p) == 0:
                        continue
                    c = np.asarray(p.classification)
                    g = c == 2
                    px = (np.asarray(p.x)[g] - x0) / CELL - 0.5
                    py = (y0 + 500 - np.asarray(p.y)[g]) / CELL - 0.5
                    I = np.asarray(p.intensity)[g].astype(float)
                    npts += g.sum()
                    c0 = np.floor(px).astype(int); r0 = np.floor(py).astype(int)
                    u = px - c0; v = py - r0
                    for dc, dr, w in ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)):
                        cc = c0 + dc; rr = r0 + dr
                        ok = (cc >= 0) & (cc < PX) & (rr >= 0) & (rr < PX)
                        IDX.append(rr[ok] * PX + cc[ok]); WI.append((w * I)[ok]); WW.append(w[ok])
        if IDX:
            idx = np.concatenate(IDX)
            acc = np.bincount(idx, np.concatenate(WI), PX * PX).reshape(PX, PX)
            wsum = np.bincount(idx, np.concatenate(WW), PX * PX).reshape(PX, PX)
        # normalised convolution with a Gaussian of SIGMA cells: the scan lines are up to ~0.8 m apart where only one
        # strip covers the road (13 pts/m2), so every cell is a weighted mean of its neighbourhood (a symmetric blur:
        # a paint line's ridge centre does not move)
        ga = gaussian_filter(acc, SIGMA); gw = gaussian_filter(wsum, SIGMA)
        val = np.where(gw > 0.02, ga / np.maximum(gw, 1e-9), 0)
        img = np.clip(val / 4.0, 0, 255).astype(np.uint8)
        Image.fromarray(img, 'L').save(out)
        print(out.name, 'ground points', npts, 'blocks', len(blocks), flush=True)


def mosaic(fr):
    return LRUTileMosaic(OUT, EPSG, 500, PX, fr, bands=1)      # bounded cache: 100 MB per decoded tile


if __name__ == '__main__':
    build()
