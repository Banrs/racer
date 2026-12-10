"""Nürburgring (Nordschleife 20.832 km, 24h layout 25.378 km): source loaders shared by the nurburgring_* scripts.

Frame origin (local transverse Mercator on ETRS89, common.Frame): the GP start/finish line on the pit straight, where
its centre crosses the track midline (ORIGIN below, read on the DOP20 2023 and the 2025 LiDAR reflectance raster;
OSM node 3099078401 "Nürburgring Start-Finish" lies 1-2 m from it).

Sources (all EPSG:25832 = ETRS89 / UTM 32N, converted through Frame):
  dop     LVermGeoRP DOP20 RGB 2023 (0.20 m, leaf-on), read in 250 m windows straight from the 2x2 km JP2 tiles by
          nurburgring_raster.DopMosaic (RAW/dop20/dop20rgb_32_<E>_<N>_2_rp_2023.jp2; no cut copy).
  lidar   LVermGeoRP Laserpunkte 2025 (flown 20-21 Mar 2025, leaf-off), ground class 2 points within the corridor,
          cut by nurburgring_lidar.py into 250 m tiles (SURVEY_DATA/nurburgring/lidar/<E>_<N>.npz) and rasterised on the
          fly (reflectance, 0.1 m cells, Gaussian-weighted) by nurburgring_raster.LidarMosaic.
  osm     research_data/osm/nurburgring.json (highway=raceway ways): a search guide only.
Downloads: GeoBasis-RLP open data (https://geobasis-rlp.de/data/: dop20rgb/current/jp2/, las/current/las/
lpolpg_32_<E>_<N>_1_rp.laz, dgm1/current/tif/) under SURVEY_ARCHIVE/research_data (env override; default the original
archive on the D: drive).

Layouts (src/world/circuits/nurburgring_layout.js, confirmed against OSM):
  nordschleife  T13 -> Sabine-Schmitz-Kurve -> ... -> Hohenrain -> T13 (the closed Nordschleife loop, no GP).
  24h           GP start/finish -> T1 -> Variante 24h-Rennen (bypassing the Mercedes-Arena) -> Ford-Kurve ->
                Müllenbachschleife / Goodyear-Kehre -> Michael-Schumacher-S -> ... -> NGK-Schikane -> Anbindung zur
                Nordschleife -> T13 junction -> the Nordschleife to Hohenrain -> Anbindung zum GP Kurs -> S/F.
"""
import json
import os
from pathlib import Path

import numpy as np

from common import DATA, Frame, resample_closed

ND = DATA / 'nurburgring'
# raw downloads: SURVEY_ARCHIVE/research_data/{nurburgring/{dop20,lidar,dgm1},osm/nurburgring.json}
ARCHIVE = Path(os.environ.get('SURVEY_ARCHIVE', 'D:/Coding/ClaudeCode/game2-archive-survey-2026'))
RAW = ARCHIVE / 'research_data' / 'nurburgring'
OSM = ARCHIVE / 'research_data' / 'osm' / 'nurburgring.json'
EPSG = 25832

# GP start/finish line x track midline (lat, lon, ETRS89 = EPSG:4258; the frame's origin, local (0, 0)).
# Read 2026-12-09 on the 2025 LiDAR reflectance (nurburgring_trace.py): the painted transverse line at the grid's front
# (OSM node 3099078401 raceway=start-finish lies 0.7 m from it) meets the pit-wall-side edge line at E 353768.238
# N 5577792.750 and the grandstand-side edge line at E 353779.088 N 5577781.412 (EPSG:25832; 15.69 m apart, square to
# them within 0.2 deg); ORIGIN = their midpoint E 353773.663 N 5577787.081. The DOP 2023 (unregistered) puts the
# midpoint 0.16 m away (its misregistration; nurburgring_register.py). Before 2026-12-09 ORIGIN was the OSM node
# (50.3339987, 6.9452952), 1.10 m from here. A second painted transverse line with grid boxes crosses the straight
# ~244 m earlier, at OSM node 370477491 "Start-Ziel" (about E 353945 N 5577952): not the origin.
ORIGIN = (50.33400854, 6.94529323)
ORIGIN_NOTE = 'painted GP start line x track midline (2025 LiDAR), 1.10 m from OSM node 3099078401'

# OSM ways in driving order: (way, from_node, to_node) slices (None = the way's own end). Every consecutive pair is
# checked to share its junction node.
_NS_CORE = [41395673, 1009142894, 1009142895, 799394496, 799394497, 41395681, 41395684, 799394498, 799394499,
            799394500, 799394501, 799394502, 799394503, 799394504, 799394505, 799394506, 799394507, 683061813, 683061814,
            41395647, 683006908, 245166664, 799394508, 799394509, 683061804, 799394510, 799394511, 799394512, 799394513,
            414785755, 414785756, 799394515, 799394514, 799394516, 799394517, 799394518, 799394519, 799394520, 799394521,
            799394522, 799394523, 799394524, 41395652, 683303211, 683303210, 683303209, 683303208, 41792406, 1571450724,
            799394494, 799394495, 41395668]           # Sabine-Schmitz-Kurve ... Hohenrain -> T13 straight
NS_ROUTE = [(41395670, None, None)] + [(w, None, None) for w in _NS_CORE]
# 24h: S/F straight (Sprintstrecke 1149161210 from the GP-link junction 290934250) -> T1 -> Variante 24h-Rennen
# (31010602, leaving 1149161208 at node 290934238 and rejoining at 368405665, past the Mercedes-Arena) -> Ford-Kurve ->
# Muellenbachschleife / Goodyear-Kehre -> Schumacher-S -> ... -> NGK-Schikane (820679450, not the bypass 1149161211)
# -> Sprintstrecke to node 290934599 -> Anbindung zur Nordschleife (26543901) -> T13 way from node 65385942 ->
# Nordschleife ... Hohenrain -> 41395668 -> T13 way to node 65385912 -> Anbindung zum GP Kurs (27852583) -> S/F.
N24_ROUTE = ([(1149161210, 290934250, None), (1149161208, None, 290934238), (31010602, None, None),
              (1149161208, 368405665, None)]
             + [(w, None, None) for w in (1443047846, 1443047847, 1079809244, 820679447, 820679448, 820679446, 1113009623,
                                          820679445, 820330155, 820330154, 1113009624, 820330153, 820330152, 1079809245,
                                          1443047845, 1443047844, 27852990, 820679450)]
             + [(1149161210, None, 290934599), (26543901, None, None), (41395670, 65385942, None)]
             + [(w, None, None) for w in _NS_CORE]
             + [(41395670, None, 65385912), (27852583, None, None)])
# The two layouts share the Nordschleife from node 65385942 (T13 way, where the GP link joins) round to node 65385912
# (T13 way, where the link back to the GP leaves).
SHARED_FROM, SHARED_TO = 65385942, 65385912


def frame():
    return Frame(*ORIGIN)


def _osm():
    d = json.load(open(OSM, encoding='utf-8'))
    nodes = {e['id']: (e['lat'], e['lon']) for e in d['elements'] if e['type'] == 'node'}
    ways = {}
    for e in d['elements']:                    # the file repeats some ways without tags (recursion output): keep tags
        if e['type'] == 'way' and (e['id'] not in ways or e.get('tags')):
            ways[e['id']] = e
    return nodes, ways


def osm_route(route, nodes=None, ways=None):
    """Closed node path of a route of (way, from_node, to_node) slices. Returns the list of node ids."""
    if nodes is None:
        nodes, ways = _osm()
    out = []
    for w, a, b in route:
        nd = ways[w]['nodes']
        i = 0 if a is None else nd.index(a)
        j = len(nd) - 1 if b is None else nd.index(b)
        assert j > i, (w, a, b)
        sl = nd[i:j + 1]
        if out:
            assert out[-1] == sl[0], f'route break before way {w}: {out[-1]} != {sl[0]}'
            sl = sl[1:]
        out.extend(sl)
    assert out[-1] == out[0], 'route does not close'
    return out[:-1]


def osm_lap(fr, layout, step=1.0):
    """The OSM lap of a layout ('nordschleife' or '24h') in the local frame, resampled at `step` m, starting at the
    point nearest the layout's start (GP S/F line for the 24h; the Nordschleife start at T13 for the Nordschleife)."""
    nodes, ways = _osm()
    ids = osm_route(NS_ROUTE if layout == 'nordschleife' else N24_ROUTE, nodes, ways)
    lat = np.array([nodes[i][0] for i in ids]); lon = np.array([nodes[i][1] for i in ids])
    x, y = fr.ll(lon, lat)
    p = np.column_stack([x, y])
    keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]
    p = p[keep]
    st = start_point(fr, layout)
    R, L = resample_closed(p, step)
    k = int(np.argmin(np.hypot(*(R - st).T)))
    return np.roll(R, -k, axis=0), L


# Lap start points (lat, lon). 24h: the GP start/finish line (= ORIGIN). Nordschleife: T13, where the game's
# Nordschleife layout starts (notes: "tourist/industry laps run T13 -> T13"); refined on the imagery later.
NS_START = (50.3380036, 6.9500023)


def start_point(fr, layout):
    lat, lon = ORIGIN if layout == '24h' else NS_START
    return np.array(fr.ll(lon, lat))


def sections(fr, layout, line):
    """Named OSM sections along a closed 1 m polyline `line` of the layout: list of (name, way, s0, s1) in lap
    stations (each way's first and last node projected on the line)."""
    from scipy.spatial import cKDTree
    nodes, ways = _osm()
    tree = cKDTree(line)
    out = []
    for w, a, b in (NS_ROUTE if layout == 'nordschleife' else N24_ROUTE):
        nd = ways[w]['nodes']
        i = 0 if a is None else nd.index(a); j = len(nd) - 1 if b is None else nd.index(b)
        lat = np.array([nodes[nd[i]][0], nodes[nd[j]][0]]); lon = np.array([nodes[nd[i]][1], nodes[nd[j]][1]])
        x, y = fr.ll(lon, lat)
        k = tree.query(np.column_stack([x, y]))[1]
        out.append((ways[w].get('tags', {}).get('name', ''), w, int(k[0]), int(k[1])))
    return out
