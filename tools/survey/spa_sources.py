"""Spa-Francorchamps: source loaders shared by the Spa survey scripts.

Frame origin: the control line (finish line) on the pit straight, as painted in the 7 April 2026 orthophoto.
"""
import json

import numpy as np

from common import DATA, Frame, osm_elements, chain_ways, resample_closed
from raster import TileMosaic

# Control line (lat, lon): set by spa_survey.py from the orthophoto; this provisional value is the OSM lap point
# nearest the line, refined below.
ORIGIN = (50.4437, 5.9667)
OSM_LAP = [175178443, 175178448, 126807110, 126835639, 126835637, 126835638, 1430527230, 24449918, 126807113,
           175195997, 126807111, 126807112, 1359025268, 126807106, 1359025267, 126807103, 126807101, 126807109,
           126807116, 175371353, 175371365, 126807100, 176133746, 126807114, 176133745, 178964809, 126807105,
           637268672, 613486590, 126807099]


def frame():
    return Frame(*ORIGIN)


def osm_lap(fr, step=1.0):
    nodes, ways = osm_elements(DATA / 'osm' / 'spa.json')
    return resample_closed(chain_ways(fr, nodes, ways, OSM_LAP), step)


def ortho(fr, which='ortho2026'):
    bands = 3
    return TileMosaic(DATA / 'spa' / which, 31370, 500, 2000, fr, bands)


def picc_lines(fr, layer='picc_20_Voirie___Ligne.geojson', filt=None):
    """PICC polylines (EPSG:31370, with Z) as a list of (n x 3) arrays in the local frame, with their attributes."""
    path = 'D:/Coding/ClaudeCode/game2-archive-survey-2026/research_data/spa/picc/' + layer
    d = json.load(open(path, encoding='utf-8'))
    out = []
    for f in d['features']:
        if filt and not filt(f['properties']):
            continue
        g = f['geometry']
        parts = g['coordinates'] if g['type'] == 'MultiLineString' else [g['coordinates']] if g['type'] == 'LineString' else []
        for c in parts:
            c = np.asarray(c, float)
            x, y = fr.local(31370, c[:, 0], c[:, 1])
            z = c[:, 2] if c.shape[1] > 2 else np.full(len(c), np.nan)
            out.append((np.column_stack([x, y, z]), f['properties']))
    return out
