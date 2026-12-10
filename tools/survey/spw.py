"""Service public de Wallonie (SPW) open data for Spa-Francorchamps (CC BY 4.0).

  MNT / MNS 2021-2022, 0.5 m (airborne LiDAR flown 28 Feb - 3 Mar 2022 over the circuit; MNT 0.12 m absolute): read
  cell by cell through the MapServer identify operation with multipoint geometries (5000 points per request), which
  returns the raster's float value at each point. There is no WCS or ImageServer.
  MNT 2013-2014, 1 m: an independent, older LiDAR flight, used to check the 2022 heights.
  Orthophotos (0.25 m, RGB and near infrared) through WMS GetMap in EPSG:31370.

    python tools/survey/spw.py grid MNT_2021_2022 <blocks.json>    (blocks written by the circuit script)
"""
import json
import sys
import time
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import DATA

REST = 'https://geoservices.wallonie.be/arcgis/rest/services'
WMS = 'https://geoservices.wallonie.be/arcgis/services/IMAGERIE/{layer}/MapServer/WMSServer'
SERVICES = {
    'MNT_2021_2022': ('RELIEF/WALLONIE_MNT_2021_2022', 0.5),
    'MNS_2021_2022': ('RELIEF/WALLONIE_MNS_2021_2022', 0.5),
    'MNT_2013_2014': ('RELIEF/WALLONIE_MNT_2013_2014', 1.0),
}
UA = {'User-Agent': 'circuit-survey/1.0'}


def _read(url, data=None, timeout=300):
    """Body of url (POST when data is given): through the network gate (netgate.py, in process) when SURVEY_NETGATE is
    set, else urllib. A gate refusal exits (SystemExit): stop, do not retry."""
    gate = os.environ.get('SURVEY_NETGATE')
    if not gate:
        return urllib.request.urlopen(urllib.request.Request(url, data, UA), timeout=timeout).read()
    import importlib.util
    spec = importlib.util.spec_from_file_location('netgate', gate)
    ng = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ng)
    return ng.fetch(url, headers=UA, data=data, timeout=timeout)


def identify(service, pts, retries=5):
    """Raster values at points (EPSG:3812). Returns float32 array (NaN where no data)."""
    url = f'{REST}/{service}/MapServer/identify'
    x0, y0 = pts.min(0) - 10
    x1, y1 = pts.max(0) + 10
    data = urllib.parse.urlencode(dict(
        geometry=json.dumps({'points': pts.round(3).tolist(), 'spatialReference': {'wkid': 3812}}),
        geometryType='esriGeometryMultipoint', sr=3812, layers='all', tolerance=0,
        mapExtent=f'{x0},{y0},{x1},{y1}', imageDisplay='1000,1000,96', returnGeometry='true', f='json')).encode()
    for attempt in range(retries):
        try:
            r = json.loads(_read(url, data, timeout=180))
            out = np.full(len(pts), np.nan, np.float32)
            res = r['results']
            # Results come back in request order, one per point; check positions to be sure.
            if len(res) != len(pts):
                raise RuntimeError(f'{len(res)} results for {len(pts)} points')
            # Some services (MNT 2013-14, stored in Lambert 72) echo the points shifted by their datum round trip
            # (~110 m, constant); the values are still for the requested points. Accept a constant shift only.
            ret = np.array([[e['geometry']['x'], e['geometry']['y']] for e in res])
            dlt = ret - pts
            if np.ptp(dlt, axis=0).max() > 0.02:
                raise RuntimeError('result order differs from request order')
            for k, e in enumerate(res):
                v = e['attributes'].get('Stretch.Pixel Value', e['attributes'].get('Pixel Value'))
                try:
                    out[k] = float(str(v).replace(',', '.'))      # 2013-14 answers with a decimal comma
                except (TypeError, ValueError):
                    pass
            return out
        except Exception as ex:          # network hiccups: back off and retry
            if attempt == retries - 1:
                raise
            time.sleep(2 + 4 * attempt)
            print('retry', service, ex, file=sys.stderr)


def fetch_block(name, bx, by, size, cache):
    """One square block (lower-left bx, by in EPSG:3812, size metres) at the raster's native cell centres."""
    service, cell = SERVICES[name]
    path = cache / f'{name}_{bx}_{by}.npy'
    if path.exists():
        return path
    m = int(round(size / cell))
    xs = bx + (np.arange(m) + 0.5) * cell
    ys = by + (np.arange(m) + 0.5) * cell
    X, Y = np.meshgrid(xs, ys)                 # row = y ascending
    pts = np.column_stack([X.ravel(), Y.ravel()])
    vals = np.concatenate([identify(service, pts[k:k + 2000]) for k in range(0, len(pts), 2000)])
    np.save(path, vals.reshape(m, m))
    return path


def fetch_blocks(name, blocks, size, cache, workers=6):
    cache.mkdir(parents=True, exist_ok=True)
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for _ in ex.map(lambda b: fetch_block(name, b[0], b[1], size, cache), blocks):
            done += 1
            if done % 25 == 0:
                print(name, done, '/', len(blocks), flush=True)


class BlockGrid:
    """Bilinear sampling of a set of cached square blocks (native cell centres) in EPSG:3812."""

    def __init__(self, name, cache, size):
        self.name, self.cell = name, SERVICES[name][1]
        self.size, self.m = size, int(round(size / self.cell))
        self.blocks = {}
        for p in Path(cache).glob(f'{name}_*.npy'):
            bx, by = map(int, p.stem.rsplit('_', 2)[1:])
            self.blocks[(bx, by)] = np.load(p)

    def sample(self, x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        out = np.full(x.shape, np.nan)
        gx = (x / self.cell) - 0.5
        gy = (y / self.cell) - 0.5
        i0 = np.floor(gx).astype(np.int64); j0 = np.floor(gy).astype(np.int64)
        u = gx - i0; v = gy - j0
        acc = np.zeros(x.shape); wsum = np.zeros(x.shape)
        for di, dj, w in ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)):
            ci, cj = i0 + di, j0 + dj
            cxm, cym = ci * self.cell, cj * self.cell          # cell lower-left corner in metres
            bx = (np.floor(cxm / self.size) * self.size).astype(np.int64)
            by = (np.floor(cym / self.size) * self.size).astype(np.int64)
            val = np.full(x.shape, np.nan)
            for key in set(zip(bx.ravel().tolist(), by.ravel().tolist())):
                blk = self.blocks.get(key)
                if blk is None:
                    continue
                sel = (bx == key[0]) & (by == key[1])
                li = ci[sel] - int(round(key[0] / self.cell)); lj = cj[sel] - int(round(key[1] / self.cell))
                val[sel] = blk[lj, li]
            ok = ~np.isnan(val)
            acc[ok] += (w * val)[ok]; wsum[ok] += w[ok]
        good = wsum > 0.999
        out[good] = acc[good] / wsum[good]
        return out


def wms_tile(layer, bbox, px, path):
    """Orthophoto tile (EPSG:31370 bbox) as PNG."""
    if Path(path).exists():
        return path
    q = urllib.parse.urlencode(dict(SERVICE='WMS', VERSION='1.3.0', REQUEST='GetMap', LAYERS='0', STYLES='',
                                    CRS='EPSG:31370', BBOX=','.join(map(str, bbox)), WIDTH=px, HEIGHT=px,
                                    FORMAT='image/png'))
    for attempt in range(5):
        try:
            data = _read(WMS.format(layer=layer) + '?' + q, timeout=300)
            if not data.startswith(b'\x89PNG'):
                raise RuntimeError(data[:200])
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(data)
            return path
        except Exception as ex:
            if attempt == 4:
                raise
            print('retry', layer, bbox, ex, file=sys.stderr)
            time.sleep(3 + 5 * attempt)


if __name__ == '__main__':
    cmd, name, blocks_file = sys.argv[1:4]
    spec = json.load(open(blocks_file))
    fetch_blocks(name, [tuple(b) for b in spec['blocks']], spec['size'], DATA / 'spa' / 'grid')
