"""Shared helpers for the circuit survey pipeline (tools/survey/).

Frames
  Every circuit is measured in its own local transverse Mercator frame: origin at the control line, x east, y north,
  scale 1 on the GRS80 ellipsoid. Over a ±10 km circuit that keeps plan distances within 2 ppm of ground distances,
  so lap lengths come out as surveyed (a national grid such as Lambert-93 would stretch them by up to 0.05 %).
  The game's world frame is x = east, z = -north (src/world/track/track.js).

Data
  Downloads and intermediate products live outside the repository, in SURVEY_DATA (default
  D:/Coding/ClaudeCode/game2-survey-v3, or the SURVEY_DATA environment variable). Only scripts and the distilled
  game assets are committed.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import pyproj
from pyproj import CRS, Transformer
from pyproj.crs import ProjectedCRS
from pyproj.crs.coordinate_operation import TransverseMercatorConversion

DATA = Path(os.environ.get('SURVEY_DATA', 'D:/Coding/ClaudeCode/game2-survey-v3'))
# Datum shift grids from the PROJ CDN (e.g. Belgium's BD72 -> ETRS89 grid, 1 cm, where the Helmert fallback is ~1 m).
pyproj.network.set_network_enabled(True)

# Strip flights (strips_lap.npz keys <flight><side>), sharpest first, the independent check second. A circuit's
# strips_lap.npz may name its own in a `flights` array; Spa's predate that.
SPA_FLIGHTS = ('2024', '2025p', '2026')


def strip_flights(X):
    """The flights of a loaded strips_lap.npz, sharpest first."""
    if 'flights' in getattr(X, 'files', X):
        return tuple(str(f) for f in X['flights'])
    return SPA_FLIGHTS


def local_crs(lat0, lon0):
    # On the ETRS89 datum: a frame without a datum makes PROJ skip datum shifts (BD72 is ~100 m off without one).
    conv = TransverseMercatorConversion(latitude_natural_origin=lat0, longitude_natural_origin=lon0,
                                        false_easting=0, false_northing=0, scale_factor_natural_origin=1)
    return ProjectedCRS(conversion=conv, geodetic_crs=CRS.from_epsg(4258), name='circuit local TM')


class Frame:
    """A circuit's local frame and transforms to and from other CRSs (EPSG codes)."""

    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = lat0, lon0
        self.crs = local_crs(lat0, lon0)
        self._to, self._from = {}, {}

    def to_local(self, epsg):
        if epsg not in self._to:
            self._to[epsg] = self._best(CRS.from_epsg(epsg), self.crs)
        return self._to[epsg]

    def from_local(self, epsg):
        if epsg not in self._from:
            self._from[epsg] = self._best(self.crs, CRS.from_epsg(epsg))
        return self._from[epsg]

    @staticmethod
    def _best(a, b):
        """The most accurate available operation; refuses ballpark (datum-less) ones unless both share a datum."""
        from pyproj.transformer import TransformerGroup
        tg = TransformerGroup(a, b, always_xy=True)
        ops = [t for t in tg.transformers if 'ballpark' not in t.description.lower()]
        if not ops:
            ops = tg.transformers
        ops.sort(key=lambda t: t.accuracy if t.accuracy and t.accuracy > 0 else 99)
        return ops[0]

    def ll(self, lon, lat):
        """lon/lat (WGS84) -> local x, y."""
        return self.to_local(4326).transform(lon, lat)

    def local(self, epsg, x, y):
        return self.to_local(epsg).transform(x, y)

    def native(self, epsg, x, y):
        return self.from_local(epsg).transform(x, y)


# ---------------------------------------------------------------------------------------------------------------- OSM
def osm_elements(path):
    d = json.load(open(path, encoding='utf-8'))
    nodes = {e['id']: (e['lat'], e['lon']) for e in d['elements'] if e['type'] == 'node'}
    ways = {e['id']: e for e in d['elements'] if e['type'] == 'way'}
    return nodes, ways


def osm_way_xy(frame, nodes, way):
    lat = np.array([nodes[n][0] for n in way['nodes']])
    lon = np.array([nodes[n][1] for n in way['nodes']])
    x, y = frame.ll(lon, lat)
    return np.column_stack([x, y])


def chain_ways(frame, nodes, ways, ids):
    """Concatenate ways (in travel order) into one closed polyline, dropping repeated joint nodes."""
    pts = []
    for i in ids:
        xy = osm_way_xy(frame, nodes, ways[i])
        pts.append(xy if not pts else xy[1:])
    p = np.vstack(pts)
    if np.hypot(*(p[-1] - p[0])) < 1e-6:
        p = p[:-1]
    return p


# ----------------------------------------------------------------------------------------------------------- polylines
def resample_closed(p, step=1.0):
    """Uniform arc-length resampling of a closed polyline (n x 2). Returns (points, length)."""
    q = np.vstack([p, p[:1]])
    seg = np.hypot(*np.diff(q, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    n = int(round(L / step))
    t = np.arange(n) * (L / n)
    return np.column_stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])]), L


def closed_length(p):
    return float(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T).sum())


def tangents_closed(p):
    """Unit tangents and left normals by central difference on a uniformly sampled closed polyline."""
    d = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    t = d / np.hypot(d[:, 0], d[:, 1])[:, None]
    nrm = np.column_stack([-t[:, 1], t[:, 0]])          # left of travel in the map frame (x east, y north)
    return t, nrm


def curvature_closed(p):
    """Signed curvature (+ = left) of a uniformly sampled closed polyline."""
    d1 = (np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)) / 2
    d2 = np.roll(p, -1, axis=0) - 2 * p + np.roll(p, 1, axis=0)
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(d1[:, 0], d1[:, 1]) ** 3


def circular_smooth(a, sigma):
    """Gaussian smoothing (sigma in samples) of a periodic signal, via FFT."""
    a = np.asarray(a, dtype=float)
    n = a.shape[0]
    f = np.fft.rfftfreq(n)
    g = np.exp(-2 * (math.pi * f * sigma) ** 2)
    if a.ndim == 1:
        return np.fft.irfft(np.fft.rfft(a) * g, n)
    return np.fft.irfft(np.fft.rfft(a, axis=0) * g[:, None], n, axis=0)


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, separators=(',', ':'))


def dumps_compact(obj, width=118, _ind=0):
    """JSON text for the anchors files: anything whose one-line form fits in `width` on one line; else objects one key
    per line (indent 1), a list of numbers/strings on one line, and a list of such lists (point lists) packed several
    to a line. Loads back to exactly the same data."""
    def scalar(v):
        return not isinstance(v, (dict, list))

    def flat(v):
        return isinstance(v, list) and all(scalar(x) for x in v)
    pad = ' ' * (_ind + 1)
    if scalar(obj):
        return json.dumps(obj, ensure_ascii=False)
    if flat(obj):
        return '[' + ', '.join(json.dumps(x, ensure_ascii=False) for x in obj) + ']'
    one = json.dumps(obj, ensure_ascii=False, separators=(', ', ': '))
    if len(one) + len(pad) + 4 <= width:          # short objects and lists on one line
        return one
    if isinstance(obj, list):
        if obj and all(flat(x) for x in obj):
            items, lines, cur = [dumps_compact(x) for x in obj], [], ''
            for it in items:
                if cur and len(pad) + len(cur) + 2 + len(it) > width:
                    lines.append(cur + ',')
                    cur = it
                else:
                    cur = cur + ', ' + it if cur else it
            lines.append(cur)
            return '[\n' + '\n'.join(pad + ln for ln in lines) + '\n' + ' ' * _ind + ']'
        return '[\n' + ',\n'.join(pad + dumps_compact(x, width, _ind + 1) for x in obj) + '\n' + ' ' * _ind + ']'
    if not obj:
        return '{}'
    return '{\n' + ',\n'.join(pad + json.dumps(k, ensure_ascii=False) + ': ' + dumps_compact(v, width, _ind + 1)
                              for k, v in obj.items()) + '\n' + ' ' * _ind + '}'


def write_anchor(path, obj):
    """Write an anchors JSON file in the compact layout (dumps_compact), UTF-8, LF, trailing newline."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes((dumps_compact(obj) + '\n').encode('utf-8'))
