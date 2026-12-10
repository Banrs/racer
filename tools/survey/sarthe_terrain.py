"""Circuit de la Sarthe: terrain heightfield (bare earth) and forest mask for the game (phase 2).

  python3 -I sarthe_terrain.py fetch [what...]   downloads through the network gate (SURVEY_NETGATE) into
                                                ARCHIVE/sarthe/terrain/; what = mnt mnh rgealti rgealti_src bati foret
                                                (default all; files already there are not fetched again)
  python3 -I sarthe_terrain.py build            grid + forest mask + cross-checks; writes the heightfield assets
                                                (heightfield.write 'sarthe') and SDATA/terrain.npz
  python3 -I sarthe_terrain.py review           review images in SDATA/review/terrain_*.png
Environment: SURVEY_ARCHIVE, SURVEY_DATA (as sarthe_sources / common), SURVEY_NETGATE (fetch only), OMP_NUM_THREADS=1.

Extent: the OSM 24h lap (relation 2126739, sarthe_sources.osm_lap_raw) plus MARGIN on every side, in the local frame
(sarthe_sources.frame(): TM on ETRS89, origin = the finish line), nodes every SPACING m, snapped outward to the spacing.

Sources (IGN Geoplateforme, data.geopf.fr, all Lambert-93 / IGN69, fetched as a few large WMS-R GetMap GeoTIFFs):
  ground   LiDAR HD MNT (IGNF_LIDAR-HD_MNT_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93; mission 23LHD2HG, flown Jan 2024,
           edition 2024-12-20; native 0.5 m), requested at 1 m with pixel centres on whole metres (native nodes, no
           resampling), 2 x 3 tiles. Reduced to the 5 m nodes by a 5 x 5 px (5 m) block median, sampled bilinearly
           at each node (the local frame is ~2.1 deg from Lambert-93, so the blocks are Lambert-93 aligned).
  canopy   LiDAR HD MNH (canopy height = MNS - MNT, same survey) at 2 m, one GetMap.
  check    RGE ALTI 1 m (ELEVATION.ELEVATIONGRIDCOVERAGE.HIGHRES) served at 5 m, one GetMap, split by its source mask
           (ELEVATIONGRIDCOVERAGE.HIGHRES.QUALITY, styled PNG at 10 m + the IGN legend image): "laser topo" over most
           of the area (an earlier airborne LiDAR: RGE ALTI keeps BD ALTI and winter image correlation in the SE
           although LiDAR HD covers it all, so it was not rebuilt from LiDAR HD here), winter image correlation and
           BD ALTI in the SE; and the game's current elevation profile (sarthe_layout.js, itself from RGE ALTI).
  bati     BD TOPO V3 buildings (WFS BDTOPO_V3:batiment): roofs are taken out of the canopy (the MNH has them too).
  foret    BD Foret V2 (WFS LANDCOVER.FORESTINVENTORY.V2:formation_vegetale): an independent check of the mask.
Forest mask: MNH >= CANOPY_M, minus buildings; a node is canopy where at least half of its 5 m cell is; closing then
opening (3 x 3), patches under MIN_PATCH_HA dropped, holes under it filled; none within CORRIDOR m of the OSM centreline.
It is checked against the 2025 orthophoto (BD ORTHO 20 cm, 9 Jul 2025) tiles on disk (ARCHIVE/sarthe/ortho, a 150 m
corridor around the lap) and BD Foret V2.

Downloads are untrusted data: run this with python3 -I (the script's own directory is put on sys.path below).
"""
import json
import os
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                                               # noqa: E402
import pyproj                                                                    # noqa: E402

import sarthe_sources as S                                                       # noqa: E402

pyproj.network.set_network_enabled(False)      # no PROJ CDN: every request of this script goes through the gate

TDIR = S.ARCHIVE / 'sarthe' / 'terrain'        # raw downloads (untrusted)
OUT_NPZ = S.SDATA / 'terrain.npz'
NETGATE = os.environ.get('SURVEY_NETGATE')
WMS = 'https://data.geopf.fr/wms-r/wms?'
WFS = 'https://data.geopf.fr/wfs/ows?'
EPSG = S.EPSG

MARGIN, SPACING, Z_STEP = 700.0, 5.0, 0.02
CANOPY_M, MIN_PATCH_HA, CORRIDOR = 3.0, 0.1, 15.0
MNT_LAYER = 'IGNF_LIDAR-HD_MNT_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93'
MNH_LAYER = 'IGNF_LIDAR-HD_MNH_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93'
ALTI_LAYER = 'ELEVATION.ELEVATIONGRIDCOVERAGE.HIGHRES'
MNT_TILES = (2, 3)                             # columns, rows of the 1 m MNT request
NODATA_MIN = -1000.0                           # anything below is a no-data value (IGN uses -99999)


# ------------------------------------------------------------------------------------------------------------- extent
def lap_local():
    fr = S.frame()
    return fr, S.osm_lap_raw(fr)


def grid_box(p):
    """(x0, y0, nx, ny) of the node grid: lap bbox + MARGIN, snapped outward to SPACING (as heightfield.grid)."""
    x0 = np.floor((p[:, 0].min() - MARGIN) / SPACING) * SPACING
    y0 = np.floor((p[:, 1].min() - MARGIN) / SPACING) * SPACING
    nx = int(np.ceil((p[:, 0].max() + MARGIN - x0) / SPACING)) + 1
    ny = int(np.ceil((p[:, 1].max() + MARGIN - y0) / SPACING)) + 1
    return float(x0), float(y0), nx, ny


def l93_box(fr, x0, y0, nx, ny, pad=10.0):
    """Lambert-93 box (whole 10 m) holding the node grid's rectangle + pad (local frame), its outline transformed."""
    xa, xb = x0 - pad, x0 + (nx - 1) * SPACING + pad
    ya, yb = y0 - pad, y0 + (ny - 1) * SPACING + pad
    g = np.linspace(0, 1, 101)
    bx = np.concatenate([xa + (xb - xa) * g, np.full_like(g, xb), xa + (xb - xa) * g, np.full_like(g, xa)])
    by = np.concatenate([np.full_like(g, ya), ya + (yb - ya) * g, np.full_like(g, yb), ya + (yb - ya) * g])
    E, N = fr.native(EPSG, bx, by)
    return (int(np.floor(E.min() / 10) * 10), int(np.floor(N.min() / 10) * 10),
            int(np.ceil(E.max() / 10) * 10), int(np.ceil(N.max() / 10) * 10))


def extent():
    fr, p = lap_local()
    x0, y0, nx, ny = grid_box(p)
    return fr, p, (x0, y0, nx, ny), l93_box(fr, x0, y0, nx, ny)


# ---------------------------------------------------------------------------------------------------------- downloads
class GateStop(RuntimeError):
    pass


def gate(url, out, mode='stream'):
    """One request through the network gate into `out` (skipped if it exists). Logs every request made."""
    out = Path(out)
    if out.exists():
        return False
    if not NETGATE:
        raise SystemExit('SURVEY_NETGATE is not set: every download goes through the network gate')
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    p = subprocess.run([sys.executable, NETGATE, mode, url, str(out)], capture_output=True, text=True)
    msg = (p.stdout + p.stderr).strip()
    with open(TDIR / 'requests.log', 'a', encoding='utf-8', newline='') as f:
        f.write(json.dumps(dict(t=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), url=url, out=out.name,
                                s=round(time.time() - t, 1), rc=p.returncode, msg=msg[-200:])) + '\n')
    if any(k in msg for k in S.GATE_STOP):
        raise GateStop(msg[-500:])
    if p.returncode != 0:
        raise RuntimeError(f'gate exit {p.returncode}: {msg[-500:]}')
    print(out.name, msg[-80:], '%.1f s' % (time.time() - t), flush=True)
    return True


def sidecar(out, **meta):
    with open(str(out) + '.json', 'w', encoding='utf-8', newline='') as f:
        json.dump(dict(fetched=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **meta), f, indent=1)


def is_tiff(path):
    with open(path, 'rb') as f:
        return f.read(4) in (b'II*\x00', b'MM\x00*')


def getmap(layer, e0, n0, w, h, mpp, out):
    """GeoTIFF of `layer`: w x h px of mpp metres, the lower-left corner at e0, n0 (Lambert-93). Pixel edges on whole
    metres put the 1 m and 2 m pixel centres on the LiDAR HD 0.5 m nodes (x.5 / odd metres): no resampling."""
    bbox = (e0, n0, e0 + w * mpp, n0 + h * mpp)
    q = urllib.parse.urlencode(dict(SERVICE='WMS', VERSION='1.3.0', EXCEPTIONS='text/xml', REQUEST='GetMap',
                                    LAYERS=layer, FORMAT='image/geotiff', STYLES='', CRS='EPSG:2154',
                                    BBOX=','.join('%.2f' % v for v in bbox), WIDTH=w, HEIGHT=h))
    url = WMS + q
    if gate(url, out):
        if not is_tiff(out):
            bad = Path(str(out) + '.err')
            os.replace(out, bad)
            raise RuntimeError(f'not a GeoTIFF: {bad} ({bad.read_bytes()[:300]!r})')
        sidecar(out, layer=layer, url=url, bbox=bbox, mpp=mpp, crs='EPSG:2154')


def mnt_tiles(box):
    """(name, e0, n0, w, h) of the 1 m MNT tiles over the Lambert-93 box (lower-left corners)."""
    E0, N0, E1, N1 = box
    nc, nr = MNT_TILES
    w = int(np.ceil((E1 - E0) / nc)); h = int(np.ceil((N1 - N0) / nr))
    return [(f'mnt_1m_{E0 + i * w}_{N0 + j * h}.tif', E0 + i * w, N0 + j * h, w, h) for j in range(nr) for i in range(nc)]


def wfs(typename, box, out_stem, page=5000):
    """All features of `typename` meeting the Lambert-93 box, GeoJSON in EPSG:2154, paged."""
    E0, N0, E1, N1 = box
    k = 0
    while True:
        out = TDIR / 'wfs' / f'{out_stem}_{k}.json'
        q = urllib.parse.urlencode(dict(SERVICE='WFS', VERSION='2.0.0', REQUEST='GetFeature', TYPENAMES=typename,
                                        SRSNAME='EPSG:2154', BBOX=f'{E0},{N0},{E1},{N1},urn:ogc:def:crs:EPSG::2154',
                                        OUTPUTFORMAT='application/json', COUNT=page, STARTINDEX=k * page))
        url = WFS + q
        if gate(url, out, 'get'):
            with open(out, 'rb') as f:
                head = f.read(1)
            if head != b'{':
                bad = Path(str(out) + '.err'); os.replace(out, bad)
                raise RuntimeError(f'not GeoJSON: {bad}')
            sidecar(out, typename=typename, url=url)
        n = len(json.load(open(out, encoding='utf-8'))['features'])
        print(typename, 'page', k, n, 'features', flush=True)
        if n < page:
            return
        k += 1


def fetch(what):
    fr, p, g, box = extent()
    TDIR.mkdir(parents=True, exist_ok=True)
    print('grid', g, 'L93 box', box, flush=True)
    E0, N0, E1, N1 = box
    if 'mnt' in what:
        for name, e0, n0, w, h in mnt_tiles(box):
            getmap(MNT_LAYER, e0, n0, w, h, 1.0, TDIR / 'mnt' / name)
    if 'mnh' in what:                          # 2 m, two halves (south, north)
        w = int(np.ceil((E1 - E0) / 2)); h = int(np.ceil((N1 - N0) / 4))
        for k in range(2):
            getmap(MNH_LAYER, E0, N0 + 2 * h * k, w, h, 2.0, TDIR / 'mnh' / f'mnh_2m_{E0}_{N0 + 2 * h * k}.tif')
    if 'rgealti' in what:                      # 5 m, the cross-check
        w = int(np.ceil((E1 - E0) / 5)); h = int(np.ceil((N1 - N0) / 5))
        getmap(ALTI_LAYER, E0, N0, w, h, 5.0, TDIR / 'rgealti' / f'rgealti_5m_{E0}_{N0}.tif')
    if 'rgealti_src' in what:                  # RGE ALTI source mask (styled) at 10 m and its legend
        d = TDIR / 'rgealti_src'
        w = int(np.ceil((E1 - E0) / 10)); h = int(np.ceil((N1 - N0) / 10))
        bbox = (E0, N0, E0 + 10 * w, N0 + 10 * h)
        q = urllib.parse.urlencode(dict(SERVICE='WMS', VERSION='1.3.0', EXCEPTIONS='text/xml', REQUEST='GetMap',
                                        LAYERS='ELEVATIONGRIDCOVERAGE.HIGHRES.QUALITY', FORMAT='image/png', STYLES='',
                                        CRS='EPSG:2154', BBOX=','.join('%.2f' % v for v in bbox), WIDTH=w, HEIGHT=h))
        out = d / f'rgealti_quality_10m_{E0}_{N0}.png'
        if gate(WMS + q, out, 'get'):
            sidecar(out, url=WMS + q, bbox=bbox, mpp=10, crs='EPSG:2154')
        url = 'https://data.geopf.fr/annexes/ressources/legendes/ELEVATIONGRIDCOVERAGE.HIGHRES.QUALITY.png'
        if gate(url, d / 'legend_quality.png', 'get'):
            sidecar(d / 'legend_quality.png', url=url)
    if 'bati' in what:
        wfs('BDTOPO_V3:batiment', box, 'bdtopo_batiment')
    if 'foret' in what:
        wfs('LANDCOVER.FORESTINVENTORY.V2:formation_vegetale', box, 'bdforet_v2')


# ------------------------------------------------------------------------------------------------------------ rasters
class Raster:
    """A north-up Lambert-93 raster in memory (row 0 = north), pixel centres e0 + i*mpp, n_top - j*mpp."""

    def __init__(self, a, e0, ntop, mpp):
        self.a, self.e0, self.ntop, self.mpp = a, e0, ntop, mpp

    @classmethod
    def mosaic(cls, paths, mpp):
        import rasterio
        meta = []
        for pth in paths:
            with rasterio.open(pth) as src:
                t = src.transform
                assert abs(t.a - mpp) < 1e-6 and abs(t.e + mpp) < 1e-6 and t.b == 0 and t.d == 0, (pth, t)
                meta.append((pth, t.c + mpp / 2, t.f - mpp / 2, src.width, src.height))
        e0 = min(m[1] for m in meta); ntop = max(m[2] for m in meta)
        e1 = max(m[1] + (m[3] - 1) * mpp for m in meta); nbot = min(m[2] - (m[4] - 1) * mpp for m in meta)
        W = int(round((e1 - e0) / mpp)) + 1; H = int(round((ntop - nbot) / mpp)) + 1
        a = np.full((H, W), np.nan, np.float32)
        for pth, ce, cn, w, h in meta:
            with rasterio.open(pth) as src:
                b = src.read(1).astype(np.float32)
                nd = src.nodata
            bad = ~np.isfinite(b) | (b < NODATA_MIN)
            if nd is not None:
                bad |= b == nd
            b[bad] = np.nan
            i0 = int(round((ce - e0) / mpp)); j0 = int(round((ntop - cn) / mpp))
            sub = a[j0:j0 + h, i0:i0 + w]
            np.copyto(sub, b, where=np.isnan(sub))
        return cls(a, e0, ntop, mpp)

    def frac_ij(self, E, N):
        return (np.asarray(E) - self.e0) / self.mpp, (self.ntop - np.asarray(N)) / self.mpp

    def bilinear(self, E, N, a=None):
        a = self.a if a is None else a
        fi, fj = self.frac_ij(E, N)
        H, W = a.shape
        ok = (fi >= 0) & (fj >= 0) & (fi <= W - 1) & (fj <= H - 1)
        i0 = np.clip(np.floor(fi).astype(np.int64), 0, W - 2); j0 = np.clip(np.floor(fj).astype(np.int64), 0, H - 2)
        u = np.clip(fi - i0, 0, 1); v = np.clip(fj - j0, 0, 1)
        z = (a[j0, i0] * (1 - u) * (1 - v) + a[j0, i0 + 1] * u * (1 - v)
             + a[j0 + 1, i0] * (1 - u) * v + a[j0 + 1, i0 + 1] * u * v)
        return np.where(ok, z, np.nan)


def nodes_l93(fr, x0, y0, nx, ny):
    """Lambert-93 coordinates of every node, (ny, nx) each, row 0 south."""
    xs = x0 + np.arange(nx) * SPACING
    E = np.empty((ny, nx)); N = np.empty((ny, nx))
    for j in range(ny):
        E[j], N[j] = fr.native(EPSG, xs, np.full(nx, y0 + j * SPACING))
    return E, N


def block_median(r, k=5):
    """k x k median of a raster with NaN holes; NaN where more than half the block is a hole."""
    from scipy import ndimage
    a = r.a
    hole = np.isnan(a)
    if hole.any():                             # fill holes with the nearest valid value for the filter only
        idx = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
        a = a[tuple(idx)]
    m = ndimage.median_filter(a, size=k, mode='nearest')
    if hole.any():
        m[ndimage.uniform_filter(hole.astype(np.float32), size=k, mode='nearest') > 0.5] = np.nan
    return m


# ----------------------------------------------------------------------------------------------------------- vectors
def load_features(stem):
    feats = []
    for pth in sorted((TDIR / 'wfs').glob(f'{stem}_*.json')):
        if pth.name.endswith('.json.json'):    # sidecars
            continue
        feats += json.load(open(pth, encoding='utf-8'))['features']
    return feats


def rasterize(feats, r, shape, pred=lambda props: True):
    """Burn polygon features (EPSG:2154 GeoJSON) onto a raster of r's grid (shape), all touched pixels."""
    from rasterio import features
    from rasterio.transform import from_origin
    tr = from_origin(r.e0 - r.mpp / 2, r.ntop + r.mpp / 2, r.mpp, r.mpp)
    geoms = [f['geometry'] for f in feats if f.get('geometry') and pred(f.get('properties') or {})]
    if not geoms:
        return np.zeros(shape, bool)
    return features.rasterize(((g, 1) for g in geoms), out_shape=shape, transform=tr, fill=0, all_touched=True,
                              dtype='uint8').astype(bool)


# ------------------------------------------------------------------------------------------------------- forest mask
def morph_clean(m, min_nodes):
    from scipy import ndimage
    st = np.ones((3, 3), bool)
    m = ndimage.binary_closing(m, st, border_value=0)
    m = ndimage.binary_opening(m, st, border_value=0)
    lab, n = ndimage.label(m)
    if n:
        sz = ndimage.sum(np.ones_like(m, np.int32), lab, index=np.arange(1, n + 1))
        m = np.isin(lab, 1 + np.where(sz >= min_nodes)[0])
    lab, n = ndimage.label(~m)                 # fill small clearings inside a stand (not the open land)
    if n:
        sz = ndimage.sum(np.ones_like(m, np.int32), lab, index=np.arange(1, n + 1))
        small = 1 + np.where(sz < min_nodes)[0]
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        small = np.setdiff1d(small, edge)
        m |= np.isin(lab, small)
    return m


def corridor_mask(p, x0, y0, nx, ny, d):
    """Nodes within d m of the closed polyline p (local frame)."""
    from scipy.spatial import cKDTree
    from common import resample_closed
    q, _ = resample_closed(p, 0.5)
    xs = x0 + np.arange(nx) * SPACING; ys = y0 + np.arange(ny) * SPACING
    X, Y = np.meshgrid(xs, ys)
    dist, _ = cKDTree(q).query(np.column_stack([X.ravel(), Y.ravel()]), distance_upper_bound=d + 1)
    return (dist <= d).reshape(ny, nx)


# ------------------------------------------------------------------------------------------------------- game profile
def game_profile():
    """The previous game layout's elevation control points (sarthe_layout.js, kept as SURVEY_DATA/oldlayouts/
    sarthe_layout.js since the game moved to the survey): (lap fraction from the control line, metres)."""
    import re
    from common import DATA
    src = Path(__file__).resolve().parents[2] / 'src' / 'world' / 'circuits' / 'sarthe_layout.js'
    js = (src if src.exists() else DATA / 'oldlayouts' / 'sarthe_layout.js').read_text(encoding='utf-8')
    segs, s0 = {}, 0.0
    for m in re.finditer(r'\{id: "([^"]+)", (?:s: ([-\d.]+)|r: ([-\d.]+), a: ([-\d.]+), ease: ([-\d.]+))', js):
        i, s, r, a, e = m.groups()
        L = float(s) if s else abs(float(a)) * np.pi / 180 * float(r) + float(e)
        segs[i] = (s0, s0 + L); s0 += L
    body = js.split('elev: [')[1].split(']\n')[0] if 'elev: [' in js else ''
    pts = [(segs[i][0] + (segs[i][1] - segs[i][0]) * float(f), float(z))
           for i, f, z in re.findall(r'\["([^"]+)", ([-\d.]+), ([-\d.]+)\]', body)]
    return np.array([(s / s0, z) for s, z in pts]), s0


# RGE ALTI source mask (styled GetMap of ELEVATIONGRIDCOVERAGE.HIGHRES.QUALITY at 10 m, legend read off the IGN legend
# image): colour -> source
SRC_NAMES = ('laser', 'winter_correlation', 'bd_alti')
SRC_RGB = np.array([(193, 213, 155), (198, 217, 242), (148, 53, 52)], np.float32)


def rgealti_source(E, N):
    """Index into SRC_NAMES at Lambert-93 points (the nearest classed pixel; tile borders drawn in the mask are
    skipped), or None if the mask was not fetched."""
    pth = sorted((TDIR / 'rgealti_src').glob('rgealti_quality_10m_*.png'))
    if not pth:
        return None
    from PIL import Image
    from scipy import ndimage
    meta = json.load(open(str(pth[0]) + '.json', encoding='utf-8'))
    e0, n0, e1, n1 = meta['bbox']; mpp = meta['mpp']
    a = np.asarray(Image.open(pth[0]).convert('RGB'), np.float32)
    d = np.linalg.norm(a[:, :, None, :] - SRC_RGB[None, None], axis=-1)
    cls = np.argmin(d, -1)
    ok = d.min(-1) < 12
    idx = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    cls = cls[tuple(idx)]
    i = np.clip(((np.asarray(E) - e0) / mpp).astype(int), 0, cls.shape[1] - 1)
    j = np.clip(((n1 - np.asarray(N)) / mpp).astype(int), 0, cls.shape[0] - 1)
    return cls[j, i]


# -------------------------------------------------------------------------------------------------------------- build
def stats(d):
    d = d[np.isfinite(d)]
    a = np.abs(d)
    return dict(n=int(d.size), median=round(float(np.median(d)), 3), median_abs=round(float(np.median(a)), 3),
                p95_abs=round(float(np.percentile(a, 95)), 3), max_abs=round(float(a.max()), 3))


def ortho_patches(fr, x0, y0, nx, ny):
    """Per node, statistics of the 5 x 5 m patch (25 x 25 px) of the 2025 orthophoto tiles on disk (BD ORTHO 20 cm,
    9 Jul 2025, 500 m tiles around the lap): mean luminance, G/R ratio, luminance std. NaN off the tiles."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    E, N = nodes_l93(fr, x0, y0, nx, ny)
    lum = np.full((ny, nx), np.nan, np.float32); gr = lum.copy(); tex = lum.copy()
    off = np.arange(-12, 13)
    for (bx, by) in S.tile_keys('2025'):
        sel = (E >= bx + 2.5) & (E < bx + 497.5) & (N >= by + 2.5) & (N < by + 497.5)
        if not sel.any():
            continue
        im = np.asarray(Image.open(S.FLIGHT_DIRS['2025'] / f'{bx}_{by}.png').convert('RGB'), np.float32) / 255.0
        jj, ii = np.where(sel)
        c = ((E[sel] - bx) / 0.2).astype(int); r = ((by + 500 - N[sel]) / 0.2).astype(int)
        C = np.clip(c[:, None, None] + off[None, None, :], 0, 2499)
        R = np.clip(r[:, None, None] + off[None, :, None], 0, 2499)
        px = im[R, C]                          # (n, 25, 25, 3)
        L = px.mean(-1)
        m = px.mean((1, 2))
        lum[jj, ii] = L.mean((1, 2)); tex[jj, ii] = L.std((1, 2)); gr[jj, ii] = m[:, 1] / np.maximum(m[:, 0], 1e-3)
        del im, px, L
    return lum, gr, tex


# Canopy in the July 2025 orthophoto (a dry summer: grass and fields are buff, canopy is dark), set from patches read
# off by eye (pine stand lum 0.16-0.23, std 0.033-0.040; tree clumps 0.23-0.25; dry grass 0.43-0.50; asphalt 0.36-0.53;
# water lum 0.20 but std 0.002): a 5 m patch is "dark textured" if its mean luminance < 0.28 and its std >= 0.02.
# G/R barely separates here (the pine canopy is bluish, G/R 1.03-1.09 against 0.92-1.02 for dry grass) and is only
# reported.
ORTHO_TREE = dict(lum_max=0.28, tex_min=0.02)


def ortho_check(forest, corr, lum, gr, tex):
    cov = np.isfinite(lum) & ~corr
    t = ORTHO_TREE
    tree_o = (lum < t['lum_max']) & (tex >= t['tex_min'])
    f = forest & cov; o = ~forest & cov
    r = lambda a, b: round(float(a.sum() / max(1, b.sum())), 3)
    med = lambda a, m: round(float(np.median(a[m])), 3) if m.any() else None
    return dict(nodes=int(cov.sum()), mask_frac=r(f, cov), ortho_dark_frac=r(tree_o & cov, cov),
                mask_dark=r(tree_o & f, f), open_dark=r(tree_o & o, o), dark_in_mask=r(tree_o & f, tree_o & cov),
                agree=r((tree_o & f) | (~tree_o & o), cov), lum_median_mask=med(lum, f), lum_median_open=med(lum, o),
                gr_median_mask=med(gr, f), gr_median_open=med(gr, o)), tree_o


def build():
    from scipy import ndimage
    import heightfield
    fr, p, (x0, y0, nx, ny), box = extent()
    print('grid %d x %d at %g m, x %.0f..%.0f, y %.0f..%.0f (local); L93 box %s' % (
        nx, ny, SPACING, x0, x0 + (nx - 1) * SPACING, y0, y0 + (ny - 1) * SPACING, box), flush=True)
    E, N = nodes_l93(fr, x0, y0, nx, ny)

    # ---- ground: 1 m LiDAR HD MNT, 5 x 5 m block median, bilinear at the nodes
    mnt = Raster.mosaic(sorted((TDIR / 'mnt').glob('mnt_1m_*.tif')), 1.0)
    print('MNT mosaic', mnt.a.shape, 'holes %.4f %%' % (100 * np.isnan(mnt.a).mean()),
          '%.2f..%.2f m' % (np.nanmin(mnt.a), np.nanmax(mnt.a)), flush=True)
    med = block_median(mnt)
    H = mnt.bilinear(E, N, med)
    holes = int((~np.isfinite(H)).sum())
    H = heightfield.fill_holes(H)
    # quantise to the asset's 2 cm steps here (as heightfield.pack_heights does: from zMin = floor(min / step)):
    # what the game decodes, and heightfield.write's round-trip test then sees float32 rounding only
    z_min = np.floor(H.min() / Z_STEP) * Z_STEP
    H = z_min + np.round((H - z_min) / Z_STEP) * Z_STEP
    print('holes filled:', holes, flush=True)

    # ---- canopy: 2 m MNH >= CANOPY_M, minus BD TOPO buildings (+2 m); node canopy where >= half its cell is
    mnh = Raster.mosaic(sorted((TDIR / 'mnh').glob('mnh_2m_*.tif')), 2.0)
    can = np.nan_to_num(mnh.a, nan=0.0) >= CANOPY_M
    bati = rasterize(load_features('bdtopo_batiment'), mnh, mnh.a.shape)
    bati = ndimage.binary_dilation(bati, np.ones((3, 3), bool))
    can_all = can.mean()
    can &= ~bati
    frac = mnh.bilinear(E, N, ndimage.uniform_filter(can.astype(np.float32), size=3, mode='nearest'))
    raw = np.nan_to_num(frac) >= 0.5
    min_nodes = int(np.ceil(MIN_PATCH_HA * 1e4 / SPACING ** 2))
    corr = corridor_mask(p, x0, y0, nx, ny, CORRIDOR)
    forest = morph_clean(raw & ~corr, min_nodes) & ~corr
    print('canopy >= %g m: %.1f %% of px (%.1f %% after buildings); nodes raw %.1f %%, forest %.1f %%' % (
        CANOPY_M, 100 * can_all, 100 * can.mean(), 100 * raw.mean(), 100 * forest.mean()), flush=True)

    # ---- cross-checks along the lap (OSM centreline at 1 m)
    from common import resample_closed
    q, L = resample_closed(p, 1.0)
    k0 = int(np.argmin(np.hypot(q[:, 0], q[:, 1]))); q = np.roll(q, -k0, axis=0)
    Eq, Nq = fr.native(EPSG, q[:, 0], q[:, 1])
    fi = (q[:, 0] - x0) / SPACING; fj = (q[:, 1] - y0) / SPACING
    i0 = np.floor(fi).astype(int); j0 = np.floor(fj).astype(int); u = fi - i0; v = fj - j0
    Hq = (H[j0, i0] * (1 - u) * (1 - v) + H[j0, i0 + 1] * u * (1 - v) + H[j0 + 1, i0] * (1 - u) * v
          + H[j0 + 1, i0 + 1] * u * v)
    Mq = mnt.bilinear(Eq, Nq)                  # the raw 1 m MNT at the centreline
    chk = {'grid_vs_mnt1m': stats(Hq - Mq)}
    alti_p = sorted((TDIR / 'rgealti').glob('rgealti_5m_*.tif'))
    Aq = None
    if alti_p:
        alti = Raster.mosaic(alti_p, 5.0)
        Aq = alti.bilinear(Eq, Nq)
        chk['grid_vs_rgealti'] = stats(Hq - Aq)
        chk['mnt1m_vs_rgealti'] = stats(Mq - Aq)
        # whole grid, off the lap too
        Ag = alti.bilinear(E, N)
        chk['grid_vs_rgealti_all_nodes'] = stats((H - Ag).ravel())
        # by RGE ALTI source (its source mask, ELEVATIONGRIDCOVERAGE.HIGHRES.QUALITY): laser (an earlier airborne
        # LiDAR: the LiDAR HD survey covers the whole area, yet RGE ALTI keeps older sources in the SE, so it was not
        # rebuilt from LiDAR HD here), winter image correlation (emq < 0.7 m), BD ALTI (emq 2-8 m)
        src = rgealti_source(Eq, Nq)
        if src is not None:
            for k, nm in enumerate(SRC_NAMES):
                if (src == k).any():
                    chk[f'grid_vs_rgealti_{nm}'] = stats((Hq - Aq)[src == k])
            chk['lap_m_by_rgealti_source'] = {nm: int((src == k).sum()) for k, nm in enumerate(SRC_NAMES)}
            srcg = rgealti_source(E, N)
            for k, nm in enumerate(SRC_NAMES):
                if (srcg == k).any():
                    chk[f'grid_vs_rgealti_all_nodes_{nm}'] = stats((H - Ag)[srcg == k])
        # 500 m bins of the signed difference along the lap
        b = (np.arange(len(q)) // 500)
        chk['rgealti_bins_500m'] = [round(float(np.nanmedian((Hq - Aq)[b == k])), 2) for k in range(b.max() + 1)]
    gp, Lg = game_profile()
    if len(gp):
        sg = gp[:, 0] * L                      # lap fraction -> OSM station (both from the control line)
        Hg = np.interp(sg, np.arange(len(q)), Hq, period=len(q))
        chk['grid_vs_game_profile'] = stats(Hg - gp[:, 1])
        chk['game_profile_points'] = int(len(gp)); chk['game_layout_length'] = round(float(Lg), 1)
    print(json.dumps(chk, indent=1), flush=True)

    # ---- forest checks: orthophoto 2025 (on disk), BD Foret V2 (WFS)
    lum, gr, tex = ortho_patches(fr, x0, y0, nx, ny)
    och, tree_o = ortho_check(forest, corr, lum, gr, tex)
    print('ortho 2025 check', json.dumps(och), flush=True)
    fch = {}
    bdf = load_features('bdforet_v2')
    if bdf:
        # BD Foret burnt onto the 2 m MNH grid, read at the nodes
        def treed(pr):                         # closed / open forest and poplar stands; not FF0 (closed forest
            c = str(pr.get('code_tfv', ''))    # without tree cover: felled), heath (LA4) or grassland (LA6)
            return c[:2] in ('FF', 'FO', 'FP') and not c.startswith('FF0')
        fb = rasterize(bdf, mnh, mnh.a.shape, treed).astype(np.float32)
        fbn = mnh.bilinear(E, N, fb) >= 0.5
        ok = ~corr
        fch = dict(polygons=len(bdf), bdforet_frac=round(float(fbn[ok].mean()), 3),
                   mask_in_bdforet=round(float((forest & fbn)[ok].sum() / max(1, forest[ok].sum())), 3),
                   bdforet_in_mask=round(float((forest & fbn)[ok].sum() / max(1, fbn[ok].sum())), 3),
                   treed_polygons=sum(treed(f.get('properties') or {}) for f in bdf))
        print('BD Foret V2 check', json.dumps(fch), flush=True)

    # ---- write
    req = [json.loads(l) for l in open(TDIR / 'requests.log', encoding='utf-8')] if (TDIR / 'requests.log').exists() else []
    notes = ('Sarthe terrain, %s. Ground: IGN LiDAR HD MNT (%s; mission 23LHD2HG flown Jan 2024, edition 2024-12-20, '
             'native 0.5 m), WMS-R GeoTIFF at 1 m (native nodes), 5 x 5 m block median, bilinear at the nodes; %d '
             'holes filled (heightfield.fill_holes). Canopy: LiDAR HD MNH (%s) at 2 m >= %g m, minus BD TOPO V3 '
             'buildings (WFS BDTOPO_V3:batiment, dilated 2 m); node = canopy where >= 50 %% of its cell; 3x3 closing '
             '+ opening, patches/clearings < %g ha removed/filled, none within %g m of the OSM centreline (relation '
             '%d). Cross-checks: RGE ALTI 1 m (%s) served at 5 m; game profile sarthe_layout.js; forest vs BD ORTHO '
             '2025 RGB (9 Jul 2025) on disk and BD Foret V2. Local frame: sarthe_sources.frame() (TM, ETRS89, origin '
             'the finish line). Requests: %d. Checks: %s; ortho: %s; BD Foret: %s' % (
                 time.strftime('%Y-%m-%d'), MNT_LAYER, holes, MNH_LAYER, CANOPY_M, MIN_PATCH_HA, CORRIDOR, S.OSM_REL,
                 ALTI_LAYER, len(req), json.dumps(chk), json.dumps(och), json.dumps(fch)))
    S.SDATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, H=H.astype(np.float32), forest=forest, x0=x0, y0=y0, spacing=SPACING, notes=notes,
                        corridor=corr, canopy_frac=np.nan_to_num(frac).astype(np.float32))
    print('saved', OUT_NPZ, flush=True)
    comment = ('Circuit de la Sarthe ground: IGN LiDAR HD MNT (Jan 2024 survey) 1 m, 5 m block median; forest: LiDAR '
               'HD MNH >= 3 m minus BD TOPO buildings, patches >= 0.1 ha, clear of a 15 m track corridor. Local frame '
               '(origin the finish line); uint16 heights, 2 cm steps, byte-shuffled and deflated; forest 1 bit/node.')
    obj = heightfield.write('sarthe', 'SARTHE', H, x0, y0, SPACING, forest, encoding='uint16', z_step=Z_STEP,
                            comment=comment)
    for nm in ('sarthe_heights.bin', 'sarthe_forest.bin'):
        print(nm, (heightfield.ASSETS / nm).stat().st_size, 'bytes')
    print(json.dumps(obj))


def review(tiles=('493500_6761500', '491500_6763500', '492000_6765500', '494000_6762000', '491000_6764000')):
    """Review images in SDATA/review: terrain_overview.png (hillshade, forest tint, OSM lap) and terrain_ortho_<tile>.png
    (the 2025 orthophoto at 1 m with the forest mask outline in yellow, the 15 m corridor in red)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    Z = np.load(OUT_NPZ)
    H, forest, x0, y0 = Z['H'].astype(np.float64), Z['forest'], float(Z['x0']), float(Z['y0'])
    ny, nx = H.shape
    out = S.SDATA / 'review'; out.mkdir(parents=True, exist_ok=True)
    gy, gx = np.gradient(H, SPACING)
    az, alt = np.radians(315), np.radians(35)
    sl = np.arctan(3 * np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    hs = np.clip(np.sin(alt) * np.cos(sl) + np.cos(alt) * np.sin(sl) * np.cos(az - asp), 0, 1)
    t = (H - H.min()) / (H.max() - H.min())
    rgb = np.stack([0.55 + 0.4 * t, 0.5 + 0.3 * t, 0.45 + 0.2 * t], -1) * (0.35 + 0.65 * hs[..., None])
    rgb[forest] = rgb[forest] * np.array([0.45, 0.8, 0.45])
    fr, p = lap_local()
    from common import resample_closed
    q, _ = resample_closed(p, 2.0)
    ii = np.round((q[:, 0] - x0) / SPACING).astype(int); jj = np.round((q[:, 1] - y0) / SPACING).astype(int)
    rgb[jj, ii] = (1, 0.1, 0.1)
    Image.fromarray((np.clip(rgb[::-1], 0, 1) * 255).astype(np.uint8)).save(out / 'terrain_overview.png')
    for key in tiles:
        bx, by = map(int, key.split('_'))
        pth = S.FLIGHT_DIRS['2025'] / f'{key}.png'
        if not pth.exists():
            continue
        im = Image.open(pth).convert('RGB').resize((500, 500), Image.BOX)
        a = np.asarray(im, np.float32) / 255
        ee = bx + 0.5 + np.arange(500); nn = by + 500 - 0.5 - np.arange(500)
        EE, NN = np.meshgrid(ee, nn)
        lx, ly = fr.local(EPSG, EE.ravel(), NN.ravel())
        i = np.clip(np.round((lx - x0) / SPACING).astype(int), 0, nx - 1)
        j = np.clip(np.round((ly - y0) / SPACING).astype(int), 0, ny - 1)
        f = forest[j, i].reshape(500, 500)
        c = Z['corridor'][j, i].reshape(500, 500)
        edge = np.zeros_like(f)
        edge[1:] |= f[1:] != f[:-1]; edge[:, 1:] |= f[:, 1:] != f[:, :-1]
        a[c] = a[c] * 0.6 + np.array([0.4, 0, 0])
        a[edge] = (1, 1, 0)
        Image.fromarray((a * 255).astype(np.uint8)).save(out / f'terrain_ortho_{key}.png')
    print('review images in', out)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'build'
    if cmd == 'fetch':
        fetch(sys.argv[2:] or ['mnt', 'mnh', 'rgealti', 'rgealti_src', 'bati', 'foret'])
    elif cmd == 'extent':
        print(extent()[2:])
    elif cmd == 'build':
        build()
    elif cmd == 'review':
        review()
