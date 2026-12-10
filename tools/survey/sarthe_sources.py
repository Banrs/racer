"""Circuit de la Sarthe (24 Hours layout, 13.626 km): source loaders shared by the Sarthe survey scripts.

Frame origin: the control (finish) line on the pit straight, by race control at the south end of the pits (the
traditional finish line; the 2018 start line lies 145 m further on). Read off the 2025 orthophoto, see ORIGIN.

Sources (all Lambert-93, EPSG:2154, RGF93 = ETRS89-compatible; every transform goes through common.Frame):
  ortho2025  BD ORTHO 20 cm D072 2025 (flown 2025-07-09), 500 m PNG tiles, research_data/sarthe/ortho (archive cache)
  ortho2022  BD ORTHO D072 2022 (flown Jul-Aug 2022), WMS-R ORTHOIMAGERY.ORTHOPHOTOS2022, fetched by fetch_ortho()
  ortho2019  BD ORTHO D072 2019 (flown Jul-Aug 2019), WMS-R ORTHOIMAGERY.ORTHOPHOTOS2019, fetched by fetch_ortho()
  lidar      IGN LiDAR HD COPC tiles (Jan 2024), research_data/sarthe/lidar
  OSM        research_data/osm/sarthe.json, relation 2126739 (the 24h lap): a search guide only.

The archive root (raw downloads, research_data/ inside it) is the SURVEY_ARCHIVE environment variable, default
D:/Coding/ClaudeCode/game2-archive-survey-2026. If SURVEY_NETGATE names a network-gate script (netgate.py: one request
per host at a time, minimum gaps, rate-limit breaker), every download goes through it (`get`); otherwise urllib.
"""
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from common import DATA, Frame, osm_elements, osm_way_xy, resample_closed
from raster import TileMosaic

ARCHIVE = Path(os.environ.get('SURVEY_ARCHIVE', 'D:/Coding/ClaudeCode/game2-archive-survey-2026')) / 'research_data'
NETGATE = os.environ.get('SURVEY_NETGATE')
SDATA = DATA / 'sarthe'
EPSG = 2154

# Control (finish) line centre (lat0, lon0), ETRS89 (EPSG:4258): the chequered finish line beside race control, measured
# on the 2025 orthophoto: half-maximum mid-line of the ~1 m painted band, at the middle of the track between the two
# white edge lines (E 491578.4 / 491593.1). Lambert-93 491585.75, 6764739.33. (OSM start-finish node 3599294865 is
# 0.3 m from it; the 2018 start line is the plain white line 143 m further north.)
ORIGIN = (47.94987446, 0.20753731)

OSM_REL = 2126739


def frame():
    return Frame(*ORIGIN)


def osm_lap_ids():
    """Way ids of the 24h lap in travel order (clockwise). The relation lists them in reverse."""
    _, ways = osm_elements(ARCHIVE / 'osm' / 'sarthe.json')
    d = json.load(open(ARCHIVE / 'osm' / 'sarthe.json', encoding='utf-8'))
    rel = [e for e in d['elements'] if e['type'] == 'relation' and e['id'] == OSM_REL][0]
    return [m['ref'] for m in rel['members'] if m['type'] == 'way' and m['role'] == ''][::-1]


def osm_lap_raw(fr):
    """The lap polyline from the relation's ways, each oriented to join its predecessor (closed, travel order)."""
    nodes, ways = osm_elements(ARCHIVE / 'osm' / 'sarthe.json')
    ids = osm_lap_ids()
    seq = []
    for k, i in enumerate(ids):
        nd = list(ways[i]['nodes'])
        if not seq:
            nxt = ways[ids[1]]['nodes']
            if nd[0] in (nxt[0], nxt[-1]):
                nd = nd[::-1]
            seq = nd
            continue
        if nd[0] == seq[-1]:
            seq += nd[1:]
        elif nd[-1] == seq[-1]:
            seq += nd[::-1][1:]
        else:
            raise RuntimeError(f'way {i} does not join the lap at node {seq[-1]}')
    if seq[0] != seq[-1]:
        raise RuntimeError('lap not closed')
    lat = np.array([nodes[n][0] for n in seq[:-1]]); lon = np.array([nodes[n][1] for n in seq[:-1]])
    x, y = fr.ll(lon, lat)
    return np.column_stack([x, y])


def osm_lap(fr, step=1.0):
    """Closed OSM lap resampled at `step`, rolled to start at the station nearest the frame origin."""
    p, L = resample_closed(osm_lap_raw(fr), step)
    k = int(np.argmin(np.hypot(p[:, 0], p[:, 1])))
    return np.roll(p, -k, axis=0), L


def osm_ways(fr, pred):
    """Polylines (local frame) of OSM ways whose tags satisfy pred(tags)."""
    nodes, ways = osm_elements(ARCHIVE / 'osm' / 'sarthe.json')
    return [(osm_way_xy(fr, nodes, w), w.get('tags', {}), w['id']) for w in ways.values()
            if pred(w.get('tags', {})) and all(n in nodes for n in w['nodes'])]


FLIGHT_DIRS = {'2025': ARCHIVE / 'sarthe' / 'ortho', '2022': SDATA / 'ortho2022', '2019': SDATA / 'ortho2019',
               '2025ir': ARCHIVE / 'sarthe' / 'ortho_irc'}
# 2025ir: BD ORTHO IRC 20 cm (false colour: R = near infrared, G = red, B = green; NDVI = (R - G) / (R + G)), the
# same 9 Jul 2025 flight as the RGB 2025 tiles (phase 2: run-off classes)
WMS_LAYERS = {'2025': 'HR.ORTHOIMAGERY.ORTHOPHOTOS', '2022': 'ORTHOIMAGERY.ORTHOPHOTOS2022',
              '2019': 'ORTHOIMAGERY.ORTHOPHOTOS2019', '2025ir': 'ORTHOIMAGERY.ORTHOPHOTOS.IRC'}


TILE_CACHE = int(os.environ.get('SARTHE_TILE_CACHE', '10'))


class LRUTileMosaic(TileMosaic):
    """raster.TileMosaic with a bounded tile cache: the shared class keeps every decoded tile (75 MB each as float32
    for a 2500 px RGB tile, ~11 GB for three flights of the lap). Samples are identical; the lap is walked in order,
    so few tiles are re-read. SARTHE_TILE_CACHE = tiles kept per mosaic (default 10; 0 = unbounded)."""

    def __init__(self, *a, max_tiles=TILE_CACHE, **k):
        super().__init__(*a, **k)
        self.max_tiles = max_tiles

    def _tile(self, bx, by):
        key = (bx, by)
        if key in self.cache:
            im = self.cache.pop(key)
            self.cache[key] = im                    # most recently used last
            return im
        im = super()._tile(bx, by)
        while self.max_tiles and len(self.cache) > self.max_tiles:
            self.cache.pop(next(iter(self.cache)))
        return im


def ortho(fr, flight='2025'):
    return LRUTileMosaic(FLIGHT_DIRS[flight], EPSG, 500, 2500, fr, 3)


def tile_keys(flight='2025'):
    return sorted(tuple(map(int, p.stem.split('_'))) for p in FLIGHT_DIRS[flight].glob('*.png'))


UA = {'User-Agent': 'circuit-survey/1.0'}
GATE_STOP = ('RATE LIMITED', 'HOST BLOCKED', 'REFUSED')


class GateStop(RuntimeError):
    """The network gate refused a host (rate limited, breaker tripped or refused host): stop, do not retry."""


def download(url, timeout=300):
    """Bytes of url: through the network gate if SURVEY_NETGATE is set (a gate refusal raises GateStop), else urllib."""
    if not NETGATE:
        return urllib.request.urlopen(urllib.request.Request(url, None, UA), timeout=timeout).read()
    import tempfile
    fd, tmp = tempfile.mkstemp(suffix='.part', dir=str(SDATA) if SDATA.exists() else None)
    os.close(fd)
    try:
        p = subprocess.run([sys.executable, NETGATE, 'get', url, tmp], capture_output=True, text=True)
        msg = (p.stdout + p.stderr).strip()
        if any(k in msg for k in GATE_STOP):
            raise GateStop(msg[-500:])
        if p.returncode != 0:
            raise RuntimeError(f'gate exit {p.returncode}: {msg[-500:]}')
        return Path(tmp).read_bytes()
    finally:
        Path(tmp).unlink(missing_ok=True)


def wms_url(flight, x0, y0):
    q = urllib.parse.urlencode(dict(SERVICE='WMS', VERSION='1.3.0', REQUEST='GetMap', LAYERS=WMS_LAYERS[flight],
                                    STYLES='', CRS='EPSG:2154', BBOX=f'{x0},{y0},{x0 + 500},{y0 + 500}',
                                    WIDTH=2500, HEIGHT=2500, FORMAT='image/png'))
    return 'https://data.geopf.fr/wms-r/wms?' + q


def fetch_tile(flight, x0, y0, retries=5):
    """One 500 m tile at 0.2 m (2500 px) from IGN WMS-R, cached. Polite: the caller throttles to ~1 request/s (the
    gate, when used, enforces its own per-host gap)."""
    out = FLIGHT_DIRS[flight] / f'{x0}_{y0}.png'
    if out.exists():
        return out, False
    url = wms_url(flight, x0, y0)
    for attempt in range(retries):
        try:
            data = download(url)
            if not data.startswith(b'\x89PNG'):
                raise RuntimeError(data[:300])
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix('.png.part')
            tmp.write_bytes(data)
            tmp.replace(out)
            with open(out.with_suffix('.png.json'), 'w', encoding='utf-8', newline='') as f:
                json.dump(dict(crs='EPSG:2154', bbox=[x0, y0, x0 + 500, y0 + 500], px=2500, mpp=0.2,
                               layer=WMS_LAYERS[flight], url=url,
                               fetched=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())), f)
            return out, True
        except GateStop:
            raise
        except Exception as ex:
            if attempt == retries - 1:
                raise
            print('retry', flight, x0, y0, ex, file=sys.stderr, flush=True)
            time.sleep(5 + 10 * attempt)


def lap_tile_keys(buffer=150.0, size=500):
    """Lower-left corners (L93) of the `size` m tiles that meet the `buffer` m corridor around the OSM lap."""
    fr = frame()
    p, _ = osm_lap(fr, 2.0)
    X, Y = fr.native(EPSG, p[:, 0], p[:, 1])
    keys = set()
    for x, y in zip(X, Y):
        for bx in range(int((x - buffer) // size), int((x + buffer) // size) + 1):
            for by in range(int((y - buffer) // size), int((y + buffer) // size) + 1):
                # the tile [bx, bx+1) x [by, by+1) (in tile units) meets the disc of radius buffer around (x, y)
                cx = min(max(x, bx * size), (bx + 1) * size); cy = min(max(y, by * size), (by + 1) * size)
                if (cx - x) ** 2 + (cy - y) ** 2 <= buffer ** 2:
                    keys.add((bx * size, by * size))
    return sorted(keys)


def fetch_ortho(flight, keys=None):
    """Fetch the tiles of `keys` (default: every tile the 2025 cache has; for 2025 itself, the tiles of the 150 m
    corridor around the OSM lap) for a flight (same 500 m grid), at about 1 request/s."""
    if keys is None:
        keys = lap_tile_keys() if flight == '2025' else tile_keys('2025')
    for k, (x0, y0) in enumerate(keys):
        t = time.time()
        p, fetched = fetch_tile(flight, x0, y0)
        if fetched:
            print(flight, k + 1, '/', len(keys), p.name, p.stat().st_size, flush=True)
            time.sleep(max(0.0, 1.2 - (time.time() - t)))


def lidar_files():
    return sorted((ARCHIVE / 'sarthe' / 'lidar').glob('*.copc.laz'))


if __name__ == '__main__':
    # fetch <2025|2022|2019|2025ir>
    if sys.argv[1] == 'fetch':
        fetch_ortho(sys.argv[2])
