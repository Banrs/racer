"""Nurburgring terrain: ONE bare-earth heightfield and forest mask covering both layouts (Nordschleife and 24h).

Run with `python3 -I` (the downloads it reads are untrusted data); OMP_NUM_THREADS=1, peak memory ~1.5 GB.

  python3 -I nurburgring_terrain.py tiles               the 1 km tiles the extent needs (EPSG:25832 km keys)
  python3 -I nurburgring_terrain.py fetch               DGM1 + DOM1 2025 tiles through the session gate (env NETGATE =
                                                        path of netgate.py); skips tiles already on disk
  python3 -I nurburgring_terrain.py native              native products (EPSG:25832, 1 m): forest mask from DOM1 - DGM1
                                                        -> ND/terrain_native_forest.npz
  python3 -I nurburgring_terrain.py local [sp [margin]]   FINAL, re-runnable: reads nurburgring_sources.frame() NOW,
                                                        builds the node grid in the local frame (default 6 m, laps'
                                                        box + 1000 m), block-medians the 1 m DGM1 at each node,
                                                        aggregates the native forest mask, cuts the track corridor
                                                        -> ND/terrain.npz
  python3 -I nurburgring_terrain.py check               cross-checks of ND/terrain.npz (old game heightfield, LAZ ground
                                                        points, DOP20 greenness)
  python3 -I nurburgring_terrain.py write               heightfield.write('nurburgring', ...) from ND/terrain.npz

Extent: both layouts plus a 1000 m margin (EXTENT_MARGIN; at 6 m nodes heights.bin is ~2.0 MB, while 5 m nodes would
fit 2.5 MB only with the margin cut to 700 m). The lap positions come from the current game layouts (dumped by
old_layout.mjs to ND/terrain_old_{ns,n24}.json), rigidly fitted to the lat/lon of the race-day findings
(anchors/nurburgring_raceday.json, on the OSM centreline): 0.4 m median residual.

Sources (GeoBasis-RLP open data, dl-de/by-2-0, EPSG:25832, heights DHHN2016):
  DGM1  https://geobasis-rlp.de/data/dgm1/current/tif/dgm1_32_<E>_<N>_1_rp_2025.tif  (1 m ground model, 1 km tiles)
  DOM1  https://geobasis-rlp.de/data/dom1/current/tif/dom1_32_<E>_<N>_1_rp_2025.tif  (1 m surface model, 1 km tiles)
  raw downloads under SURVEY_ARCHIVE/research_data/nurburgring/{dgm1,dom1}.

Forest: canopy (DOM1 - DGM1) >= CANOPY_MIN m on a rough surface (roofs are planar: ROUGH_MIN), closed and opened at
1 m, patches and holes under MIN_PATCH m2 dropped; a node is forest if most of its cell is; no forest within CORRIDOR m
of either layout's centreline; node patches under MIN_PATCH dropped again.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # run with -I: the survey modules sit next to this file

import numpy as np

import pyproj
import nurburgring_sources as ns
from common import DATA

pyproj.network.set_network_enabled(False)                    # no PROJ CDN traffic outside the gate (none is needed)

EPSG = ns.EPSG
ND = DATA / 'nurburgring'
RAW = ns.RAW
DIRS = {'dgm1': RAW / 'dgm1', 'dom1': RAW / 'dom1'}
URL = 'https://geobasis-rlp.de/data/{p}/current/tif/{p}_32_{e}_{n}_1_rp_2025.tif'
EXTENT_MARGIN = 1000.0        # m beyond the laps' bounding box (local frame)
CANOPY_MIN, ROUGH_MIN, MIN_PATCH, CORRIDOR = 3.0, 0.15, 1000.0, 15.0
OLD_OFFSET_24H = (-388.492, -424.175)    # N24_LAYOUT.offset in src/world/circuits/nurburgring_layout.js


def tile_path(prod, e, n):
    return DIRS[prod] / f'{prod}_32_{e}_{n}_1_rp_2025.tif'


# ------------------------------------------------------------------------------------------------------- lap positions
def old_laps(fr):
    """The current game's two laps (old map frame, T13 origin) rigidly fitted onto the race-day findings in the local
    frame of `fr`. Returns ([ns_xy, n24_xy], residuals at the findings)."""
    from scipy.spatial import cKDTree
    o_ns = np.array(json.load(open(ND / 'terrain_old_ns.json'))['pts'], float)
    o_24 = np.array(json.load(open(ND / 'terrain_old_n24.json'))['pts'], float) + OLD_OFFSET_24H
    P = np.vstack([o_ns, o_24])
    d = json.load(open(Path(__file__).resolve().parent / 'anchors' / 'nurburgring_raceday.json', encoding='utf-8'))
    F = np.array([fr.ll(f['lon'], f['lat']) for f in d['findings'] if f.get('lat') is not None])
    th, t = 0.0, np.array(fr.ll(ns.NS_START[1], ns.NS_START[0]))
    for _ in range(60):                                       # ICP: rotation + translation
        c, s = np.cos(th), np.sin(th)
        Q = P @ np.array([[c, -s], [s, c]]).T + t
        A = Q[cKDTree(Q).query(F)[1]]
        ma, mf = A.mean(0), F.mean(0)
        U, _, Vt = np.linalg.svd((A - ma).T @ (F - mf))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1; R = Vt.T @ U.T
        th += np.arctan2(R[1, 0], R[0, 0]); t = R @ (t - ma) + mf
    c, s = np.cos(th), np.sin(th); R = np.array([[c, -s], [s, c]])
    laps = [o_ns @ R.T + t, o_24 @ R.T + t]
    res = cKDTree(np.vstack(laps)).query(F)[0]
    return laps, res, (float(np.degrees(th)), t)


def extent(fr, margin=EXTENT_MARGIN):
    laps, res, _ = old_laps(fr)
    P = np.vstack(laps)
    lo, hi = P.min(0) - margin, P.max(0) + margin
    return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])), laps, res


def tile_keys(fr=None):
    fr = fr or ns.frame()
    bb, _, _ = extent(fr)
    g = lambda a, b: np.arange(a - 50, b + 51, 25.0)
    X, Y = np.meshgrid(g(bb[0], bb[2]), g(bb[1], bb[3]))
    E, N = fr.native(EPSG, X.ravel(), Y.ravel())
    return sorted(set(zip((np.floor(E / 1000)).astype(int).tolist(), (np.floor(N / 1000)).astype(int).tolist())))


# ------------------------------------------------------------------------------------------------------------- fetch
def fetch():
    gate = os.environ.get('NETGATE')
    if not gate:
        sys.exit('set NETGATE to the session gate (netgate.py)')
    keys = tile_keys()
    first = [(353, 5577), (356, 5581)]                       # GP paddock + buildings; the LAZ check tile
    keys = [k for k in first if k in keys] + [k for k in keys if k not in first]
    n_req = 0
    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
    for k, (e, n) in enumerate(keys):                       # both products per tile: canopy testable early
        for prod in ('dgm1', 'dom1'):
            p = tile_path(prod, e, n)
            if p.exists():
                continue
            part = p.with_name(p.name + '.part')
            for attempt in range(3):                      # a transient 502/504 from the server: wait, at most 2 retries
                r = subprocess.run([sys.executable, '-I', gate, 'get', URL.format(p=prod, e=e, n=n), str(part)],
                                   capture_output=True, text=True)
                n_req += 1
                out = (r.stdout + r.stderr).strip()
                if r.returncode == 0 and out.startswith('ok'):
                    break
                if 'RATE LIMITED' in out or 'HOST BLOCKED' in out or 'REFUSED' in out:
                    print('STOP', prod, e, n, out[-400:], flush=True)
                    sys.exit(3)
                if attempt == 2 or not ('Error 502' in out or 'Error 504' in out):
                    print('STOP', prod, e, n, out[-400:], flush=True)
                    sys.exit(1)
                print('retry after', out.splitlines()[-1], flush=True)
                time.sleep(30)
            with open(part, 'rb') as f:
                magic = f.read(4)
            if magic not in (b'II*\x00', b'MM\x00*', b'II+\x00'):
                sys.exit(f'not a TIFF: {part}')
            part.replace(p)
            print(prod, k + 1, '/', len(keys), p.name, out, 'requests', n_req, time.strftime('%H:%M:%S'), flush=True)
    print('fetch done, requests', n_req)


# ---------------------------------------------------------------------------------------------- native 1 m products
class Mosaic:
    """The 1 km tiles of one product as one 1 m raster in EPSG:25832: pixel (r, c) covers
    E0 + c .. E0 + c + 1, N1 - r - 1 .. N1 - r (pixel-is-area, as the GeoTIFFs; centres on half metres)."""

    def __init__(self, keys):
        self.keys = sorted(keys)
        self.e0 = min(e for e, _ in self.keys); self.e1 = max(e for e, _ in self.keys) + 1
        self.n0 = min(n for _, n in self.keys); self.n1 = max(n for _, n in self.keys) + 1
        self.E0, self.N1 = self.e0 * 1000, self.n1 * 1000
        self.shape = ((self.n1 - self.n0) * 1000, (self.e1 - self.e0) * 1000)

    def slot(self, e, n):
        r = (self.n1 - 1 - n) * 1000; c = (e - self.e0) * 1000
        return slice(r, r + 1000), slice(c, c + 1000)

    def load(self, prod, dtype=np.float32):
        import rasterio
        A = np.full(self.shape, np.nan, dtype)
        for e, n in self.keys:
            p = tile_path(prod, e, n)
            if not p.exists():
                continue
            with rasterio.open(p) as d:
                tf = d.transform
                assert (tf.a, tf.e, tf.c, tf.f) == (1, -1, e * 1000, (n + 1) * 1000), p
                a = d.read(1).astype(dtype)
                if d.nodata is not None:
                    a[a == d.nodata] = np.nan
            A[self.slot(e, n)] = a
        return A

    def rc(self, E, N):
        """Fractional pixel coordinates (row, col) of points, pixel centres on integers."""
        return (self.N1 - np.asarray(N)) - 0.5, (np.asarray(E) - self.E0) - 0.5


def _read_window(prod, E0, N1, w, h):
    """w x h 1 m pixels from (E0, N1) (NW corner) assembled from the 1 km tiles (NaN where none)."""
    import rasterio
    from rasterio.windows import Window
    out = np.full((h, w), np.nan, np.float32)
    for e in range(int(np.floor(E0 / 1000)), int(np.floor((E0 + w - 1) / 1000)) + 1):
        for n in range(int(np.floor((N1 - h) / 1000)), int(np.floor((N1 - 1) / 1000)) + 1):
            p = tile_path(prod, e, n)
            if not p.exists():
                continue
            c0 = max(E0, e * 1000); c1 = min(E0 + w, e * 1000 + 1000)
            r0 = max(N1 - h, n * 1000); r1 = min(N1, n * 1000 + 1000)          # northing range
            with rasterio.open(p) as d:
                a = d.read(1, window=Window(c0 - e * 1000, (n + 1) * 1000 - r1, c1 - c0, r1 - r0)).astype(np.float32)
                if d.nodata is not None:
                    a[a == d.nodata] = np.nan
            out[N1 - r1:N1 - r0, c0 - E0:c1 - E0] = a
    return out


def canopy_tile(e, n, pad=8):
    """Tree pixels of one 1 km tile at 1 m: canopy height (DOM1 - DGM1) >= CANOPY_MIN on a rough surface. Roofs are
    planes: the median (5 x 5) of the DOM's absolute Laplacian stays near 0 on them (edges and ridges are thin lines the
    median drops), while crowns, leaf-off or not, are rough throughout."""
    from scipy import ndimage
    E0, N1, w = e * 1000 - pad, (n + 1) * 1000 + pad, 1000 + 2 * pad
    dom = _read_window('dom1', E0, N1, w, w); dgm = _read_window('dgm1', E0, N1, w, w)
    chm = dom - dgm
    d = np.where(np.isfinite(dom), dom, np.nanmedian(dom) if np.isfinite(dom).any() else 0.0)
    P = np.pad(d, 1, mode='edge')
    lap = d - (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 4
    rough = ndimage.median_filter(np.abs(lap), size=5)
    tree = (chm >= CANOPY_MIN) & (chm < 60) & (rough >= ROUGH_MIN)
    s = slice(pad, pad + 1000)
    return tree[s, s], chm[s, s], rough[s, s]


def _disk(r):
    g = np.arange(-r, r + 1)
    return (g[:, None] ** 2 + g[None, :] ** 2) <= r * r + 0.5


def native():
    """Forest mask at 1 m in EPSG:25832 over all tiles -> ND/terrain_native_forest.npz."""
    from scipy import ndimage
    keys = [k for k in tile_keys() if tile_path('dgm1', *k).exists() and tile_path('dom1', *k).exists()]
    M = Mosaic(tile_keys())
    T = np.zeros(M.shape, bool)
    chm_hist = np.zeros(80, np.int64)
    t0 = time.time()
    for i, (e, n) in enumerate(keys):
        tree, chm, _ = canopy_tile(e, n)
        T[M.slot(e, n)] = tree
        chm_hist += np.histogram(chm[np.isfinite(chm)], bins=80, range=(-2, 38))[0]
        if i % 10 == 0:
            print('canopy', i + 1, '/', len(keys), '%.0f s' % (time.time() - t0), flush=True)
    raw_frac = T.mean()
    T = ndimage.binary_closing(T, _disk(2))             # crown gaps (leaf-off returns through the branches)
    T = ndimage.binary_opening(T, _disk(3))             # single trees, hedges, roof edges
    n_px = int(round(MIN_PATCH))
    lab, nl = ndimage.label(T)
    sz = np.bincount(lab.ravel()); sz[0] = 0
    T = (sz >= n_px)[lab]; del lab
    lab, nl = ndimage.label(~T)
    sz = np.bincount(lab.ravel()); sz[0] = 0
    T |= ((sz < n_px) & (sz > 0))[lab]; del lab         # small clearings inside the stands
    have = np.zeros(M.shape, bool)
    for k in keys:
        have[M.slot(*k)] = True
    ND.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ND / 'terrain_native_forest.npz', forest=np.packbits(T, axis=None), shape=np.array(M.shape),
                        E0=M.E0, N1=M.N1, keys=np.array(M.keys), chm_hist=chm_hist,
                        params=json.dumps(dict(canopy_min=CANOPY_MIN, rough_min=ROUGH_MIN, min_patch=MIN_PATCH)))
    print('native forest: raw tree px %.1f %%, cleaned %.1f %% of the tiles' % (100 * raw_frac / have.mean(),
          100 * T[have].mean()))


def load_native_forest():
    z = np.load(ND / 'terrain_native_forest.npz')
    shp = tuple(int(v) for v in z['shape'])
    return np.unpackbits(z['forest'], count=shp[0] * shp[1]).reshape(shp).astype(bool), int(z['E0']), int(z['N1'])


# ------------------------------------------------------------------------------- local frame (FINAL, re-runnable step)
def _windows(M, E, N, s):
    """Row/col index arrays (len(E), s*s) of the s x s 1 m pixels centred on each point."""
    r, c = M.rc(E, N)
    r0 = np.round(r - (s - 1) / 2).astype(np.int64); c0 = np.round(c - (s - 1) / 2).astype(np.int64)
    o = np.arange(s)
    R = np.broadcast_to(r0[:, None, None] + o[None, :, None], (len(E), s, s)).reshape(len(E), -1)
    C = np.broadcast_to(c0[:, None, None] + o[None, None, :], (len(E), s, s)).reshape(len(E), -1)
    ok = (R >= 0) & (R < M.shape[0]) & (C >= 0) & (C < M.shape[1])
    return np.clip(R, 0, M.shape[0] - 1), np.clip(C, 0, M.shape[1] - 1), ok


def lap_lines(fr, step=1.0):
    from common import resample_closed
    laps, res, fit = old_laps(fr)
    return [resample_closed(p, step)[0] for p in laps], res, fit


def local(spacing, margin=EXTENT_MARGIN):
    """Node grid in the CURRENT local frame (nurburgring_sources.frame() read now), the laps' bounding box plus `margin`
    (<= EXTENT_MARGIN, the fetched tiles) -> ND/terrain.npz."""
    import warnings
    from scipy import ndimage
    from scipy.spatial import cKDTree
    import heightfield
    fr = ns.frame()
    assert margin <= EXTENT_MARGIN
    bb, _, res = extent(fr, margin)
    x0 = np.floor(bb[0] / spacing) * spacing; y0 = np.floor(bb[1] / spacing) * spacing
    nx = int(np.ceil((bb[2] - x0) / spacing)) + 1; ny = int(np.ceil((bb[3] - y0) / spacing)) + 1
    xs = x0 + np.arange(nx) * spacing
    M = Mosaic(tile_keys(fr))
    G = M.load('dgm1')
    F, fE0, fN1 = load_native_forest()
    assert (fE0, fN1, F.shape) == (M.E0, M.N1, M.shape)
    s = int(round(spacing))
    H = np.empty((ny, nx)); frac = np.empty((ny, nx), np.float32)
    for j in range(ny):                                   # row 0 = south
        E, N = fr.native(EPSG, xs, np.full(nx, y0 + j * spacing))
        R, C, ok = _windows(M, np.asarray(E), np.asarray(N), s)
        g = np.where(ok, G[R, C], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            H[j] = np.nanmedian(g, axis=1)
        frac[j] = np.where(ok, F[R, C], False).mean(1)
    del G, F
    holes = int((~np.isfinite(H)).sum())
    H = heightfield.fill_holes(H)
    forest = frac >= 0.5
    # the track corridor: no forest within CORRIDOR m of either layout's centreline
    lines, _, fit = lap_lines(fr)
    tree = cKDTree(np.vstack(lines))
    X, Y = np.meshgrid(xs, y0 + np.arange(ny) * spacing)
    dist = tree.query(np.column_stack([X.ravel(), Y.ravel()]), distance_upper_bound=CORRIDOR + spacing)[0]
    dist = dist.reshape(ny, nx)
    cut = int((forest & (dist < CORRIDOR)).sum())
    forest &= dist >= CORRIDOR
    lab, _ = ndimage.label(forest)
    sz = np.bincount(lab.ravel()); sz[0] = 0
    forest = (sz * spacing * spacing >= MIN_PATCH)[lab]
    notes = ('Nurburgring terrain (Nordschleife + 24h; laps bounding box + %.0f m), local frame of '
             'nurburgring_sources.frame() at ORIGIN %s (%s); row 0 south, x0/y0 = south-west node. Ground: '
             'GeoBasis-RLP DGM1 2025 (1 m, DHHN2016, %d tiles dgm1_32_<E>_<N>_1_rp_2025.tif, E %d-%d km, '
             'N %d-%d km, EPSG:25832), block median of the %dx%d 1 m pixels '
             'round each node, %d holes filled. Forest: DOM1 2025 - DGM1 2025 >= %.0f m on a rough surface (median 5x5 '
             '|Laplacian| of the DOM >= %.2f m), closed (r 2 m) and opened (r 3 m) at 1 m, patches/holes < %.0f m2 '
             'dropped, node = forest if >= 50 %% of its cell; none within %.0f m of either layout centreline '
             '(current game layouts fitted to the race-day findings, %.2f m median); node patches < %.0f m2 dropped. '
             '(c) GeoBasis-DE / LVermGeoRP 2026, dl-de/by-2-0.'
             % (margin, tuple(round(v, 8) for v in ns.ORIGIN), ns.ORIGIN_NOTE, len(M.keys), M.e0, M.e1 - 1, M.n0,
                M.n1 - 1, s, s, holes, CANOPY_MIN, ROUGH_MIN, MIN_PATCH, CORRIDOR, float(np.median(res)), MIN_PATCH))
    np.savez_compressed(ND / 'terrain.npz', H=H.astype(np.float32), forest=forest, x0=float(x0), y0=float(y0),
                        spacing=float(spacing), notes=notes, origin=np.array(ns.ORIGIN),
                        canopy_frac=frac.astype(np.float16))
    b, _ = heightfield.pack_heights(H, 'uint16', 0.02)
    print('local grid %d x %d at %g m, x0 %.1f y0 %.1f (local; x1 %.1f y1 %.1f), %.1f..%.1f m, holes %d, '
          'heights.bin %.0f KB, forest %.1f %% (corridor cut %d nodes), origin %s'
          % (nx, ny, spacing, x0, y0, xs[-1], y0 + (ny - 1) * spacing, H.min(), H.max(), holes, len(b) / 1024,
             100 * forest.mean(), cut, ns.ORIGIN))


# ------------------------------------------------------------------------------------------------------------- checks
def bilinear(H, x0, y0, spacing, x, y):
    u = (np.asarray(x) - x0) / spacing; v = (np.asarray(y) - y0) / spacing
    ok = (u >= 0) & (v >= 0) & (u <= H.shape[1] - 1) & (v <= H.shape[0] - 1)
    u = np.clip(u, 0, H.shape[1] - 1.001); v = np.clip(v, 0, H.shape[0] - 1.001)
    i = v.astype(int); j = u.astype(int); fu = u - j; fv = v - i
    z = (H[i, j] * (1 - fu) + H[i, j + 1] * fu) * (1 - fv) + (H[i + 1, j] * (1 - fu) + H[i + 1, j + 1] * fu) * fv
    return np.where(ok, z, np.nan)


def _stats(d):
    d = d[np.isfinite(d)]; a = np.abs(d)
    return 'n %d: signed median %+.2f m, |d| median %.2f m, p95 %.2f m, max %.2f m' % (
        d.size, np.median(d), np.median(a), np.percentile(a, 95), a.max())


def old_eifel():
    """The current game's heightfield (EIFEL_HEIGHTS, 25 m, uint16 at 5 cm above 290 m, old map frame = T13 origin)."""
    import heightfield
    js = (heightfield.CIRCUITS / 'nurburgring_layout.js').read_text(encoding='utf-8')
    h = json.loads(js.split('const EIFEL_HEIGHTS = ')[1].split(';')[0])
    Z = heightfield.unpack_heights((heightfield.ASSETS / h['asset']).read_bytes(), h['nx'], h['ny'], 'uint16',
                                   h['zMin'], h['zStep'])
    return Z.astype(np.float64), h


def check():
    from scipy.spatial import cKDTree
    z = np.load(ND / 'terrain.npz')
    H, forest, x0, y0, sp = z['H'].astype(np.float64), z['forest'], float(z['x0']), float(z['y0']), float(z['spacing'])
    fr = ns.frame()
    lines, res, (th, t) = lap_lines(fr, 10.0)
    L = np.vstack(lines)
    print('grid', H.shape, 'spacing', sp, 'origin in npz', z['origin'], 'now', ns.ORIGIN)
    # 1. the current game's heightfield, through the rigid fit old map frame -> local (findings): old = R^T (new - t)
    Z, h = old_eifel()
    c, s = np.cos(np.radians(th)), np.sin(np.radians(th)); R = np.array([[c, -s], [s, c]])
    def old_at(P, d=(0.0, 0.0)):
        o = (P - t - d) @ R                                 # = R^T (P - t - d) row-wise
        return bilinear(Z, h['x0'], h['y0'], h['spacing'], o[:, 0], o[:, 1])
    print('old layout fit: rotation %.4f deg, old origin at local (%.2f, %.2f)' % (th, t[0], t[1]))
    gx, gy = np.meshgrid(np.arange(x0 + 400, x0 + (H.shape[1] - 1) * sp - 400, 50.0),
                         np.arange(y0 + 400, y0 + (H.shape[0] - 1) * sp - 400, 50.0))
    G = np.column_stack([gx.ravel(), gy.ravel()]); hn = bilinear(H, x0, y0, sp, G[:, 0], G[:, 1])
    best = min(((np.nanmedian(np.abs(hn - old_at(G, (dx, dy)))), dx, dy) for dx in np.arange(-30, 31, 3.0)
                for dy in np.arange(-30, 31, 3.0)))
    print('old heightfield vs new: height-based best shift (%+.0f, %+.0f) m on top of the layout fit, median |d| %.2f m'
          % (best[1], best[2], best[0]))
    print('  along both laps (10 m):', _stats(bilinear(H, x0, y0, sp, L[:, 0], L[:, 1]) - old_at(L)))
    print('  whole grid (50 m):     ', _stats(hn - old_at(G)))
    # 2. LiDAR 2025 ground points (class 2), a random 5 % of tile 356_5581 (Karussell / Hohe Acht)
    p = ND / 'terrain_check_laz_356_5581.npz'
    if p.exists():
        q = np.load(p)
        E, N, Zg = q['E'], q['N'], q['Z'].astype(np.float64)
        x, y = fr.local(EPSG, E, N); x = np.asarray(x); y = np.asarray(y)
        near = cKDTree(np.vstack(lap_lines(fr, 1.0)[0])).query(np.column_stack([x, y]))[0] < 30
        W = _read_window('dgm1', 356000, 5582000, 1000, 1000).astype(np.float64)
        dg = bilinear(W[::-1], 356000.5, 5581000.5, 1.0, E, N) - Zg   # flipped: row 0 south, centres on .5
        dn = bilinear(H, x0, y0, sp, x, y) - Zg
        print('LAZ ground points (5 %% of tile 356_5581, %d pts, %d within 30 m of a lap):' % (Zg.size, near.sum()))
        print('  DGM1 1 m (bilinear) - LAZ, all:     ', _stats(dg))
        print('  grid %g m (bilinear) - LAZ, all:     ' % sp, _stats(dn))
        print('  grid %g m (bilinear) - LAZ, <30 m lap:' % sp, _stats(dn[near]))
    # 3. forest vs the DOP20 2023 photos (leaf-on RGB) where they are on disk
    dop_check(fr, forest, x0, y0, sp, z['canopy_frac'].astype(np.float32))
    overview(H, forest, x0, y0, sp, lines)


def dop_check(fr, forest, x0, y0, sp, frac, px=2.0, br_max=75.0):
    """Forest mask vs the DOP20 2023 RGB photos (leaf-on) where they are on disk, per node: a node looks wooded on the
    photo if its cell is dark (mean brightness < br_max of 255) and green (mean G - R > 0); meadow, fields, asphalt and
    roofs are brighter or grey. Writes ND/review/terrain_forest_dop.png (photo at node resolution, mask outlined)."""
    import rasterio
    from PIL import Image
    from scipy import ndimage
    files = sorted((RAW / 'dop20').glob('dop20rgb_32_*_2_rp_*.jp2'))
    ny, nx = forest.shape
    acc = np.zeros((4, ny * nx))                          # count, brightness, G - R, (R, G, B packed below)
    rgb = np.zeros((3, ny * nx))
    n = int(2000 / px)
    for f in files:
        e, nn = map(int, f.stem.split('_')[2:4])
        with rasterio.open(f) as d:
            a = d.read(out_shape=(3, n, n)).astype(np.float64)
        E = e * 1000 + (np.arange(n) + 0.5) * px; N = nn * 1000 + 2000 - (np.arange(n) + 0.5) * px
        EE, NN = np.meshgrid(E, N)
        x, y = fr.local(EPSG, EE.ravel(), NN.ravel())
        i = np.round((np.asarray(y) - y0) / sp).astype(int); j = np.round((np.asarray(x) - x0) / sp).astype(int)
        ok = a.any(0).ravel() & (i >= 0) & (j >= 0) & (i < ny) & (j < nx)
        k = i[ok] * nx + j[ok]
        R, G, B = (a[c].ravel()[ok] for c in range(3))
        acc[0] += np.bincount(k, minlength=ny * nx)
        acc[1] += np.bincount(k, (R + G + B) / 3, minlength=ny * nx)
        acc[2] += np.bincount(k, G - R, minlength=ny * nx)
        for c, v in enumerate((R, G, B)):
            rgb[c] += np.bincount(k, v, minlength=ny * nx)
    cnt = acc[0]
    valid = (cnt >= 0.8 * (sp / px) ** 2).reshape(ny, nx)
    br = (acc[1] / np.maximum(cnt, 1)).reshape(ny, nx); gr = (acc[2] / np.maximum(cnt, 1)).reshape(ny, nx)
    wood = (br < br_max) & (gr > 0)
    canopy = frac >= 0.5
    for name, m in (('final mask (corridor cut)', forest), ('canopy >= 50 % of cell', canopy)):
        f_, w_ = m[valid], wood[valid]
        print('DOP20 check, %s: %d nodes with photo cover (%.0f %% of the grid): mask %.1f %%, photo-wooded %.1f %%, '
              'agreement %.1f %%; P(wooded | mask) %.1f %%, P(wooded | not mask) %.1f %%, P(mask | wooded) %.1f %%'
              % (name, valid.sum(), 100 * valid.mean(), 100 * f_.mean(), 100 * w_.mean(), 100 * (f_ == w_).mean(),
                 100 * w_[f_].mean(), 100 * w_[~f_].mean(), 100 * f_[w_].mean()))
    img = np.clip(rgb / np.maximum(cnt, 1), 0, 255).reshape(3, ny, nx).transpose(1, 2, 0)[::-1].copy()
    edge = (forest ^ ndimage.binary_erosion(forest))[::-1]
    img[edge] = (255, 0, 255)
    img[~valid[::-1]] = 40
    (ND / 'review').mkdir(parents=True, exist_ok=True)
    Image.fromarray(img.astype(np.uint8)).save(ND / 'review' / 'terrain_forest_dop.png')


def overview(H, forest, x0, y0, sp, lines):
    """ND/review/terrain_overview.png: hillshade, forest tinted green, both laps in red (north up)."""
    from PIL import Image
    gy, gx = np.gradient(H, sp)
    az, alt = np.radians(315), np.radians(40)
    sh = np.clip(np.sin(alt) - np.cos(alt) * (gx * np.sin(az) + gy * np.cos(az)), 0, None)
    sh /= np.sqrt(1 + gx ** 2 + gy ** 2)
    v = (sh / sh.max() * 230).astype(np.uint8)
    img = np.stack([v, v, v], -1).astype(np.float32)
    img[forest] = img[forest] * np.array([0.55, 0.85, 0.5])
    for L in lines:
        j = np.round((L[:, 0] - x0) / sp).astype(int); i = np.round((L[:, 1] - y0) / sp).astype(int)
        img[i, j] = (230, 20, 20)
    (ND / 'review').mkdir(parents=True, exist_ok=True)
    Image.fromarray(img[::-1].astype(np.uint8)).save(ND / 'review' / 'terrain_overview.png')


def write():
    import heightfield
    z = np.load(ND / 'terrain.npz')
    if tuple(z['origin']) != tuple(ns.ORIGIN):
        sys.exit('terrain.npz was built for ORIGIN %s, nurburgring_sources.ORIGIN is now %s: re-run `local`'
                 % (tuple(z['origin']), ns.ORIGIN))
    H = z['H'].astype(np.float64)
    comment = ('Nurburgring (Nordschleife + 24h) ground heightfield and forest mask, local frame of '
               'nurburgring_sources.frame() (x0/y0 relative to the GP S/F line; each layout sets its own offset). '
               'GeoBasis-RLP DGM1 2025 (block median) and DOM1 2025 - DGM1 canopy >= 3 m; (c) GeoBasis-DE / LVermGeoRP '
               '2026, dl-de/by-2-0. Built by tools/survey/nurburgring_terrain.py.')
    sp = float(z['spacing'])
    sp = int(sp) if sp.is_integer() else sp
    heightfield.write('nurburgring', 'NURBURGRING', H, float(z['x0']), float(z['y0']), sp,
                      z['forest'].astype(bool), encoding='uint16', z_step=0.02, comment=comment)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'tiles':
        fr = ns.frame()
        bb, laps, res = extent(fr)
        print('findings residual: median %.2f max %.2f m' % (np.median(res), res.max()))
        print('extent (local):', np.round(bb, 1))
        k = tile_keys(fr)
        print(len(k), 'tiles, E', min(a for a, _ in k), '..', max(a for a, _ in k), 'N', min(b for _, b in k), '..',
              max(b for _, b in k))
    elif cmd == 'fetch':
        fetch()
    elif cmd == 'native':
        native()
    elif cmd == 'local':
        local(float(sys.argv[2]) if len(sys.argv) > 2 else 6.0,
              float(sys.argv[3]) if len(sys.argv) > 3 else EXTENT_MARGIN)
    elif cmd == 'check':
        check()
    elif cmd == 'write':
        write()
    else:
        print(__doc__)
