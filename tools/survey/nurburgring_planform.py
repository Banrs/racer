"""Nürburgring planform (Nordschleife and 24h layouts): both track edges to sub-pixel accuracy, then the centreline as
their midline with per-side widths.

Stages
  1. Coarse edges (+-1 m, nurburgring_coarse.py): LiDAR reflectance / pulse-width classes across a reference line,
     Viterbi per side, robust spline; the reference is re-centred but stays within 4 m of the OSM lap.
  2-4 are planform.finish() (shared, generic), with the Nürburgring measurements installed (nurburgring_fine.py):
  2. Guides (anchors/nurburgring_guides.json, filtered per layout by their 'layouts' key) replace the coarse edge where it
     cannot see the edge (junctions); zones in the same file set special measurement modes per station range
     (nurburgring_fine: 'hold' = no measurement, 'line' = white-line centres only). The 24h layout takes its edges on the
     part shared with the Nordschleife from the Nordschleife run of the same mode (held guides + a 'hold' zone), so the
     shared part is measured once.
  3. Fine edges: LiDAR 2025 (paint ridge / line between reflectance and pulse-width rises / asphalt step) and the
     DOP20 2023 (white-line centres; steps only where the LiDAR is blind), the DOP registered to the LiDAR
     (nurburgring_register.py) and masked under canopy and in the sections resurfaced after 2023.
  4. Centreline: medial line of the fine edges (planform.centre_from_edges), widths along its normals.

    python nurburgring_planform.py <nordschleife|24h> coarse      -> SURVEY_DATA/nurburgring/planform_coarse_<layout>.npz
    python nurburgring_planform.py <nordschleife|24h> [finish]    -> SURVEY_DATA/nurburgring/planform_<layout>.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common import circular_smooth, resample_closed
from nurburgring_sources import ND, frame, osm_lap, EPSG, SHARED_FROM, SHARED_TO, _osm
from nurburgring_raster import LidarMosaic, DopMosaic
import nurburgring_fine as nfine
import nurburgring_coarse as ncoarse

HERE = Path(__file__).parent
GUIDES = HERE / 'anchors' / 'nurburgring_guides.json'
LAYOUTS = ('nordschleife', '24h')
ZONE_TOL = 25.0          # m: a zone end must lie this close to the edge it marks
SHARED_MARGIN = 40.0     # m: the 24h takes the Nordschleife edges from this far past the junction node where the GP link
                         # joins (node SHARED_FROM) to this far before the node where the link back leaves (SHARED_TO)


def lidar_source(fr, select=None, along=nfine.ALONG_SIGMA, attr='reflin'):
    return nfine.LidarProfiles(LidarMosaic(fr, attr=attr, sigma=0.1, minw=0.02, select=select),
                               LidarMosaic(fr, attr='pw', sigma=0.1, minw=0.02, select=select), along=along)


def osm_ref(fr, layout):
    lap, _ = osm_lap(fr, layout)
    return lap, resample_closed(circular_smooth(lap, 4), 1.0)[0]


def run_coarse(layout):
    fr = frame()
    lap, osm = osm_ref(fr, layout)
    lp = lidar_source(fr, along=ncoarse.ALONG, attr='refl')
    ref, EL, ER, diag = ncoarse.coarse(lp, osm)
    p = ND / f'planform_coarse_{layout}.npz'
    np.savez(p, ref=ref, EL=EL, ER=ER, osm=osm, **diag)
    print(p)


def _load(layout):
    """Guides and zones of the layout (anchors/nurburgring_guides.json, 'layouts' key; default: both layouts)."""
    if not GUIDES.exists():
        return {'crs': f'EPSG:{EPSG}', 'guides': []}, []
    G = json.load(open(GUIDES, encoding='utf-8'))
    gs = [g for g in G.get('guides', []) if layout in g.get('layouts', LAYOUTS)]
    zs = [z for z in G.get('zones', []) if layout in z.get('layouts', LAYOUTS)]
    return {'crs': G.get('crs', f'EPSG:{EPSG}'), 'guides': gs}, zs


def zone_function(fr, zones, extra=()):
    """(E, side) -> per-station mode. zones: dicts with side ('L', 'R' or 'LR'), mode, from/to (native E, N; travel
    order). extra: (side, mode, P_from_local, P_to_local) tuples."""
    items = []
    for z in zones:
        a = np.array(fr.local(EPSG, *z['from'])); b = np.array(fr.local(EPSG, *z['to']))
        items.append((z['side'], z['mode'], a, b, z.get('name', '')))
    for side, mode, a, b in extra:
        items.append((side, mode, np.asarray(a), np.asarray(b), 'shared'))

    def f(E, side):
        n = len(E)
        out = np.full(n, '', dtype='<U8')
        tree = cKDTree(E)
        for sd, mode, a, b, name in items:
            if 'LR'[side] not in sd:
                continue
            (da, ia), (db, ib) = tree.query(a), tree.query(b)
            if max(da, db) > ZONE_TOL:
                print(f'  zone "{name}" ({sd} {mode}) ends {da:.1f} / {db:.1f} m off the edge: skipped')
                continue
            out[(np.arange((ib - ia) % n + 1) + ia) % n] = mode
        return out
    return f


def node_xy(fr, node):
    nodes, _ = _osm()
    lat, lon = nodes[node]
    return np.array(fr.ll(lon, lat))


def shared_guides(fr, mode):
    """Held guides (planform.load_guides dicts) = the Nordschleife run's edges on the part shared with the 24h layout,
    and the matching hold zones."""
    ns = ND / (f'planform_{mode}_nordschleife.npz' if mode != 'final' else 'planform_nordschleife.npz')
    f = np.load(ns)
    out, zones = [], []
    for side, key in ((0, 'EL'), (1, 'ER')):
        E = f[key]; n = len(E)
        ia = int(cKDTree(E).query(node_xy(fr, SHARED_FROM))[1]); ib = int(cKDTree(E).query(node_xy(fr, SHARED_TO))[1])
        ia = (ia + int(SHARED_MARGIN)) % n; ib = (ib - int(SHARED_MARGIN)) % n
        P = E[(np.arange((ib - ia) % n + 1) + ia) % n]
        out.append(dict(side=side, name=f'shared with the Nordschleife ({ns.name} {key} {ia}..{ib})', P=P,
                        F=np.ones(len(P), bool)))
        zones.append(('LR'[side], 'hold', P[0], P[-1]))
    print(f'  shared part from {ns.name}: {len(out[0]["P"])} m (L), {len(out[1]["P"])} m (R)')
    return out, zones


def run_finish(layout, mode='final', coarse_name=None, out_name=None, guides=True):
    """mode 'lidaronly': LiDAR fit, DOP measured but not used (registration pass); 'final': LiDAR + registered DOP."""
    import planform
    fr = frame()
    G, zones = _load(layout) if guides else ({'crs': f'EPSG:{EPSG}', 'guides': []}, [])
    extra_zones, extra_guides = [], []
    if layout == '24h' and guides:
        extra_guides, extra_zones = shared_guides(fr, mode)
    nfine.install(zones=zone_function(fr, zones, extra_zones) if (zones or extra_zones) else None)
    gp = ND / f'guides_{layout}.json'               # the layout's guides (planform.load_guides reads a file)
    with open(gp, 'w', encoding='utf-8', newline='') as fh:
        json.dump(G, fh, indent=1)
    orig = planform.load_guides
    planform.load_guides = lambda fr_, path: orig(fr_, path) + extra_guides
    print(f'{layout} {mode}: {len(G["guides"])} guides, {len(zones)} zones'
          + (f', + {len(extra_guides)} shared held guides' if extra_guides else ''), flush=True)
    c0 = np.load(ND / (coarse_name or f'planform_coarse_{layout}.npz'))
    ref, EL, ER = c0['ref'], c0['EL'], c0['ER']
    if mode == 'lidaronly':
        dop = DopMosaic(fr)
        layers = nfine.LIDAR_ONLY
    else:
        from nurburgring_register import dop_shift, stale_mask
        dop = DopMosaic(fr, shift=dop_shift())
        dop.stale = stale_mask(fr)
        layers = nfine.LAYERS
    samplers = {'lidar': lidar_source(fr), 'dop': dop}
    out = ND / (out_name or (f'planform_{layout}.npz' if mode == 'final' else f'planform_{mode}_{layout}.npz'))
    try:
        return planform.finish(fr, ref, EL, ER, samplers, out, guides_path=gp if guides else None, layers=layers,
                               extra=dict(osm=c0['osm'], mode=mode, layout=layout))
    finally:
        planform.load_guides = orig


if __name__ == '__main__':
    layout = sys.argv[1]
    stage = sys.argv[2] if len(sys.argv) > 2 else 'finish'
    if stage == 'coarse':
        run_coarse(layout)
    else:
        run_finish(layout, stage)
