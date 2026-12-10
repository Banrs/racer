"""Build anchors/nurburgring_guides.json: guides (snap polylines on the painted line / kerb that is the race edge, for
planform.splice) and zones (measurement modes per station range, nurburgring_fine), both filtered per layout by
nurburgring_planform.py ('layouts' key).

Every guide is TRACED, not drawn: its rough line (a piece of the smoothed OSM lap of a layout, offset sideways, or a
few native points read off a zone view) is refined onto the feature separately in the 2025 LiDAR and the 2023 DOP
(nurburgring_trace.trace); the guide is their robust mean, and the LiDAR-DOP agreement is stored with it ('check').
WHICH feature is the edge comes from the street-level / race-day evidence (anchors/nurburgring_raceday.json,
HANDOFF_nurburgring.md); WHERE it is comes only from the DOP and the LiDAR.

    python nurburgring_guides_build.py            -> anchors/nurburgring_guides.json (+ printed checks)
    python nurburgring_guides_build.py --merge-only   (re-merge anchors/nurburgring_smooth.json into the existing file)
The smooth guides and hold zones of the edge smoothness pass (anchors/nurburgring_smooth.json, written by
nurburgring_smooth_build.py) are appended after the traced guides and zones: in planform.finish they splice after them
and their hold zones override the modes set before.
Rough-line stations are those of the smoothed OSM laps (nurburgring_planform.osm_ref), which depend only on OSM.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from common import tangents_closed
from nurburgring_sources import frame, EPSG
from nurburgring_planform import osm_ref
from nurburgring_trace import trace, densify

HERE = Path(__file__).parent
OUT = HERE / 'anchors' / 'nurburgring_guides.json'
SMOOTH = HERE / 'anchors' / 'nurburgring_smooth.json'
BOTH = ('nordschleife', '24h')
NS = ('nordschleife',)

# Guides: side, name, layouts, rough line (layout, s0, s1, off = offset along the OSM lap's left normal, m), trace
# options, evidence. In travel order, starting and ending on good edge ~10-15 m either side of the problem.
GUIDES = [
    dict(side='L', name='Karussell: the continuous white edge line; over the concrete bowl (square ends ~OSM 11950 and '
                        '12100) it lies beyond the bowl and a dark asphalt strip',
         layouts=BOTH, rough=dict(layout='nordschleife', s0=11925, s1=12135, off=4.6), tol=0.8, step=1.0,
         evidence='raceday Q1 (Karussell); profiles 2026-12-09: asphalt | concrete bowl 2.8 m (-5 dB) | dark strip '
                  '0.8-0.9 m (-9.8 dB) | white line (LiDAR ridge -2..-3 dB, pw 5.7 ns) | gutter | grass'),
    dict(side='R', name='Wehrseifen: the white edge line bulges out ~1.5 m round the parapet of the forestry-track '
                        'underpass (paved widening behind it is not track)',
         layouts=BOTH, trace=False,
         rough=dict(layout='nordschleife', s0=7350, s1=7470,
                    off=[[7350, -5.0], [7380, -5.0], [7395, -6.3], [7425, -6.4], [7442, -4.7], [7470, -4.6]]),
         evidence='raceday Q1 (Wehrseifen); strip_wehr.png: line at -5.0 -> -6.4 -> -4.6 m from OSM in both sources'),
    dict(side='R', name='Breidscheid: the white edge line (the kerb lies outside it from ~7918; lighter asphalt '
                        'gradient inside it pulled the old fit ~1.5 m in)',
         layouts=BOTH, trace=False, rough=dict(layout='nordschleife', s0=7845, s1=7942, off=-5.4),
         evidence='raceday Q1 (Breidscheid); strip_breid.png: line at -5.4 m from OSM, lighter LiDAR asphalt from -3.5'),
    dict(side='L', name='Hohenrain: the white edge line past the paved service area (its mouth ~OSM 20420-20480)',
         layouts=BOTH, trace=False,
         rough=dict(layout='nordschleife', s0=20400, s1=20540, off=[[20400, 5.0], [20465, 5.0], [20490, 4.2],
                                                                   [20540, 4.0]]),
         evidence='raceday Q1 (Hohenrain); strip_hohen.png: a line at +4.8..+5.2 m from OSM along the service area in '
                  'both sources, +4.0..+4.2 m after it'),
    dict(side='L', name='Mini-Karussell: the white edge line against the red/white kerb; over the concrete banking '
                        '(slabs ~OSM 16911-16975) it lies beyond the slabs and a dark asphalt strip',
         layouts=BOTH, trace=False,
         rough=dict(layout='nordschleife', s0=16890, s1=17030,
                    off=[[16890, 4.3], [16930, 4.2], [16965, 4.2], [16990, 4.35], [17030, 4.35]]),
         evidence='raceday Q1 (Mini-Karussell); profiles 2026-12-09 (OSM 16930-16960): concrete to +3.1 m (x2.0-2.4), '
                  'dark strip +3.3..+4.1 (-10 dB), line + kerb from +4.15 (half-max), grass x5 from +5.1; after the '
                  'slabs (16985-17010): asphalt to +4.1, line + kerb from +4.35, grass from +5.1'),
    dict(side='R', name='Doettinger Hoehe: the edge line runs straight on across the access-road mouth (~OSM 19095-19122)',
         layouts=BOTH, rough=dict(layout='nordschleife', s0=19062, s1=19140, off=-5.3), tol=0.8, step=1.0,
         evidence='strip_doett1o.png: solid line at -5.3 m from OSM before, across and after the mouth in both sources; '
                  'the coarse edge sagged to -7.8 m into the mouth'),
    dict(side='R', name='Doettinger Hoehe lay-by: the edge line goes on (dashed ~OSM 19387-19440) past the lay-by',
         layouts=BOTH, rough=dict(layout='nordschleife', s0=19350, s1=19455, off=-5.25), tol=0.8, step=1.0,
         evidence='strip_doett2o.png: line at -5.2..-5.3 m from OSM, solid, dashed along the lay-by, solid again; the '
                  'coarse edge followed the lay-by\'s outer rim (-8.25 m)'),
    dict(side='L', name='Lighter strip ~OSM 13530-13600: the white edge line beyond a ~1.3 m lighter (older) asphalt '
                        'band that the generic fix takes as a step',
         layouts=BOTH, rough=dict(layout='nordschleife', s0=13522, s1=13608, off=[[13522, 3.85], [13570, 3.65],
                                                                                 [13608, 3.85]]), tol=0.8, step=1.0,
         evidence='strip_l135.png (lidaronly NS): line at +3.7..+3.9 m from OSM in both sources; fit sagged to +2.5'),
    dict(side='L', name='Lighter strip ~OSM 14390-14446 (before Pflanzgarten): the white edge line beyond a lighter band '
                        'up to 2.5 m wide',
         layouts=BOTH, rough=dict(layout='nordschleife', s0=14378, s1=14456,
                                  off=[[14378, 4.0], [14390, 4.05], [14410, 4.4], [14430, 4.7], [14446, 5.0],
                                       [14456, 5.0]]), tol=0.8, step=1.0,
         evidence='strip_pfl.png (lidaronly NS): line +4.0 -> +5.0 m from OSM (DOP; LiDAR verge from +4.9); fit sagged '
                  'to +2.4'),
    # --- GP part of the 24h layout (stations of the 24h OSM lap) ---
    dict(side='R', name='GP T1 approach: the solid pit-exit blend line (the pit-exit lane lies right of it); where it '
                        'ends (~24h 309, transverse line) the edge tapers out to the edge line (held, see zones)',
         layouts=('24h',), trace=False,
         rough=dict(layout='24h', s0=160, s1=340,
                    off=[[160, -8.6], [166, -8.5], [190, -6.5], [210, -4.5], [218, -3.8], [230, -2.0], [242, -0.2],
                         [260, -0.3], [280, -0.8], [300, -1.2], [309, -1.4], [318, -4.0], [326, -7.0], [335, -8.2],
                         [340, -8.3]]),
         evidence='strip_gpA.png: blend line from the edge at ~166 to -0.2..-1.4 m (242-309) in both sources (LiDAR: no '
                  'ground 216-252, bridge); a dashed line goes on at ~-8.5 and the pit-exit lane lies between. Precedent: '
                  'Spa La Source pit-exit separator, Le Mans pit exit (the edge moves where the separation line ends)'),
    dict(side='R', name='GP Mullenbach: the white edge line (a dark paved shoulder lies beyond it, then a side-road '
                        'mouth ~24h 1265-1300)',
         layouts=('24h',), rough=dict(layout='24h', s0=1150, s1=1305,
                                     off=[[1150, -5.2], [1180, -5.6], [1220, -5.9], [1260, -6.1], [1294, -6.4],
                                          [1305, -6.5]]), tol=0.8, step=1.0,
         evidence='strip_gpC.png: line from the end of the kerb (~1150) at -5.2..-6.4 m in both sources; the coarse edge '
                  'followed the shoulder\'s outer rim (-8.5 m)'),
    dict(side='L', name='GP Mullenbach ~24h 1140-1215: the kerb\'s inner edge (asphalt edge); the green-painted run-off '
                        'lies beyond the kerb',
         layouts=('24h',), kind='rise',
         rough=dict(layout='24h', s0=1132, s1=1218, off=[[1132, 6.0], [1150, 6.0], [1180, 5.9], [1205, 5.6],
                                                         [1218, 5.4]]), tol=0.8, step=1.0,
         evidence='strip_gpL1150.png (24h final v1): asphalt to ~+4.9 m from the centre, red/white kerb +4.9..+6, green '
                  'paint beyond; the fit had stayed on the paint boundary (+6.7..+7.0, ~2 m out of the window)'),
    dict(side='R', name='GP-NS link: across the mouth where the GP turns away right (~24h 4018-4040) and a small mouth '
                        '(~4094-4102); measured elsewhere',
         layouts=('24h',), trace=False,
         rough=dict(layout='24h', s0=3995, s1=4125,
                    off=[[3995, -4.9], [4015, -5.0], [4045, -5.5], [4070, -4.8], [4090, -5.2], [4106, -4.7],
                         [4125, -3.7]]),
         evidence='strip_gpF.png: line to ~4018 at -5.0, concrete boundary from ~4040 at -5.5; the coarse edge sagged '
                  'to -6.8 m between'),
]
# Zones: side, mode, name, layouts, from / to (layout, s, off) on the rough line of the same OSM lap.
ZONES = [
    dict(side='L', mode='kline', name='Karussell bowl: the line beyond the concrete and the dark strip', layouts=BOTH,
         at=dict(layout='nordschleife', s0=11940, s1=12110, off=4.6)),
    dict(side='L', mode='kline', name='Mini-Karussell banking: the line at the kerb beyond the slabs and the dark strip',
         layouts=BOTH, at=dict(layout='nordschleife', s0=16905, s1=16982, off=4.2)),
    # 'climb': the LiDAR may climb a lighter-asphalt gradient to faded paint (only here; review 2026-12-09/10,
    # review/spots_lighter.png: these spots sit on the line with it)
    dict(side='R', mode='climb', name='Kallenhard exit: gradient to faded paint', layouts=BOTH,
         at=dict(layout='nordschleife', s0=6155, s1=6215, off=-3.55)),
    dict(side='L', mode='climb', name='Lighter strip ~13290-13340', layouts=BOTH,
         at=dict(layout='nordschleife', s0=13280, s1=13350, off=4.0)),
    dict(side='L', mode='climb', name='Lighter strip ~13720-13810', layouts=BOTH,
         at=dict(layout='nordschleife', s0=13710, s1=13820, off=4.0)),
    dict(side='L', mode='climb', name='Lighter strip ~15180-15225', layouts=BOTH,
         at=dict(layout='nordschleife', s0=15170, s1=15235, off=4.0)),
    dict(side='L', mode='climb', name='Lighter strip ~17440-17560', layouts=BOTH,
         at=dict(layout='nordschleife', s0=17430, s1=17570, off=4.0)),
    dict(side='R', mode='line', name='Doettinger Hoehe access-road mouth: lines only', layouts=BOTH,
         at=dict(layout='nordschleife', s0=19075, s1=19130, off=-5.3)),
    dict(side='R', mode='line', name='Doettinger Hoehe lay-by: lines only (no step at the lay-by rim)', layouts=BOTH,
         at=dict(layout='nordschleife', s0=19355, s1=19452, off=-5.25)),
    dict(side='R', mode='hold', name='GP T1 approach: taper where the pit-exit blend line ends', layouts=('24h',),
         at=dict(layout='24h', s0=309, s1=335, off=-4.0)),
    dict(side='R', mode='hold', name='Variante 24h: mouth where the GP from the Arena joins (bridged)', layouts=('24h',),
         at=dict(layout='24h', s0=478, s1=540, off=-8.0)),
    dict(side='R', mode='hold', name='GP-NS link: mouth where the GP turns away', layouts=('24h',),
         at=dict(layout='24h', s0=4016, s1=4044, off=-5.3)),
    dict(side='R', mode='hold', name='GP-NS link: small mouth', layouts=('24h',),
         at=dict(layout='24h', s0=4092, s1=4104, off=-5.0)),
]


_REF = {}


def ref_of(fr, layout):
    if layout not in _REF:
        _REF[layout] = osm_ref(fr, layout)[1]
    return _REF[layout]


def rough(fr, r, step):
    """off: a number, or [[s, off], ...] knots (linear in s between them)."""
    C = ref_of(fr, r['layout']); n = len(C)
    s = np.arange(int(r['s0']), int(r['s1']) + 1)
    idx = s % n
    t, nl = tangents_closed(C)
    off = r.get('off', 0)
    off = np.interp(s, *np.array(off, float).T) if isinstance(off, (list, tuple)) else np.full(len(s), float(off))
    return densify(C[idx] + nl[idx] * off[:, None], step)


def point(fr, layout, s, off):
    C = ref_of(fr, layout); t, nl = tangents_closed(C)
    p = C[int(s) % len(C)] + nl[int(s) % len(C)] * off
    E, N = fr.native(EPSG, p[0], p[1])
    return [round(float(E), 2), round(float(N), 2)]


def merge_smooth(guides, zones):
    """Drop earlier smooth entries, append those of anchors/nurburgring_smooth.json (if present)."""
    guides = [g for g in guides if not g['name'].startswith('Smooth ')]
    zones = [z for z in zones if not z['name'].startswith('Smooth ')]
    if SMOOTH.exists():
        S = json.load(open(SMOOTH, encoding='utf-8'))
        guides += S['guides']; zones += S['zones']
    return guides, zones


def write(doc):
    txt = re.sub(r'\[\s+(-?[\d.]+),\s+(-?[\d.]+)\s+\]', r'[\1, \2]', json.dumps(doc, ensure_ascii=False, indent=1))
    with open(OUT, 'w', encoding='utf-8', newline='') as f:
        f.write(txt + '\n')
    print(f'{len(doc["guides"])} guides, {len(doc["zones"])} zones -> {OUT}')


def main():
    if '--merge-only' in sys.argv:
        doc = json.load(open(OUT, encoding='utf-8'))
        doc['guides'], doc['zones'] = merge_smooth(doc['guides'], doc['zones'])
        return write(doc)
    fr = frame()
    guides, zones = [], []
    for g in GUIDES:
        print(f'{g["side"]} {g["name"][:90]}')
        step = g.get('step', 1.0)
        P = rough(fr, g['rough'], step) if 'rough' in g else densify(np.column_stack(
            fr.local(EPSG, *np.asarray(g['pts'], float).T)), step)
        if g.get('trace', True):
            Q, res, m, st = trace(fr, P, g['side'], g.get('kind', 'ridge'), g.get('tol', 0.8),
                                  g.get('src', ('lidar', 'dop')))
            long_gaps = [(a * step, b * step) for a, b in st['gaps'] if (b - a) * step > 6]
            if long_gaps:
                print(f'  gaps > 6 m (m along the guide, interpolated): {long_gaps}')
            check = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items() if k != 'gaps'}
            check['gaps_m'] = long_gaps
        else:                     # offsets read off the strip views; the fine stage measures the edge from here
            Q = np.column_stack(fr.native(EPSG, P[:, 0], P[:, 1]))
            check = 'not traced: offsets read off LiDAR/DOP strip views; the fine stage measures the edge'
        guides.append(dict(side=g['side'], name=g['name'], layouts=list(g['layouts']), evidence=g.get('evidence', ''),
                           check=check, runs=[dict(mode='snap', pts=[[round(float(e), 2), round(float(n), 2)]
                                                                      for e, n in Q])]))
    for z in ZONES:
        a = z['at']
        zones.append(dict(side=z['side'], mode=z['mode'], name=z['name'], layouts=list(z['layouts']),
                          **{'from': point(fr, a['layout'], a['s0'], a.get('off', 0)),
                             'to': point(fr, a['layout'], a['s1'], a.get('off', 0))}))
    guides, zones = merge_smooth(guides, zones)
    doc = {'crs': f'EPSG:{EPSG}',
           'note': 'Built by tools/survey/nurburgring_guides_build.py (traced on the 2025 LiDAR and the 2023 DOP; see '
                   'its docstring). guides: planform.load_guides format + layouts / evidence / check (LiDAR - DOP '
                   'offsets of the traced feature, m). zones: nurburgring_fine modes per station range (from / to = '
                   'native points on the edge, travel order).',
           'guides': guides, 'zones': zones}
    write(doc)


if __name__ == '__main__':
    main()
