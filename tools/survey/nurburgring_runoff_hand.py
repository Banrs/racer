"""Hand table for anchors/nordschleife_runoff_inventory.json and anchors/nurburgring24h_runoff_inventory.json
(built by `python nurburgring_runoff_seed.py build <layout>`; format in runoff_inventory.py).

How the zones were made (one pass, 2026-12-10):
  1. Draft (nurburgring_runoff_seed.py draft): per 0.5 m strip row, the paved extent beyond the white line (LiDAR 2025
     reflectance grey < 178 = asphalt/concrete, ~85-130 on the track, 150-180 on old pale aprons; grass and gravel read
     195-220; lit grey DOP 2023 with LiDAR < 190 also paved), then DOP-beige or pale-stone gravel, then grass; DOM1 2025
     object height > 0.3 m = the barrier the last band runs to. Categories smoothed over 30 m, zones >= 25 m, a paved
     strip counts from 1.3 m beyond the line-centre (narrower ones are the line itself and edge crumbs).
  2. Every metre of both sides read by eye on 1 km review sheets (SURVEY_DATA/<layout>/review/runoff/rv_*.png:
     DOP 2023 | LiDAR reflectance | DOM1 object height | bands), numbers checked with per-row character dumps where
     the sheet was unclear. Corrections below (OVR) replace the draft over their range; race-day evidence
     (anchors/nurburgring_raceday.json, Q1) where it describes the cross-section. Raceday stations are OSM stations:
     NS lap = OSM + ~48 m (bridge decks: K 73 101-135 -> 160-191, Breidscheid 7957-7974 -> 8003-8034, L 93 20669 -> 20716).
  3. In the resurfaced zones (nurburgring_register.STALE) the LiDAR flight decides (DOP 2023 is out of date).

Band spec in OVR: 'wall' | x (fixed m) | {'pav': (lo, hi)} (the draft's paved extent there, smoothed, clipped) |
{'fix': [[s, e], ...]}.
"""
import json

import numpy as np

from common import DATA

CK = 'eye: DOP 2023 RGB + LiDAR 2025 reflectance (1 km review sheet {sheet}); DOM1 2025 object height (barrier)'
CK_ST = ' ; resurfaced zone: LiDAR reflectance decides (DOP 2023 out of date)'
CK_RD = ' ; raceday Q1 ({rd})'

ABOUT = {
    'nordschleife': 'Nordschleife run-off beside the track as zones of bands (runoff_inventory.py format). Built by '
                    'nurburgring_runoff_seed.py build nordschleife from nurburgring_runoff_hand.py: classifier draft '
                    '(LiDAR 2025 reflectance + DOP 2023 colour + DOM1 object height), every zone read by eye.',
    'nurburgring24h': '24h (Nordschleife + GP) run-off beside the track as zones of bands (runoff_inventory.py format). '
                      'The shared part is the Nordschleife inventory mapped onto 24h stations by nearest point; the GP '
                      'part read on the 24h strips. Built by nurburgring_runoff_seed.py build nurburgring24h.',
}

STALE = {'nordschleife': [(4044, 5016), (5049, 5236), (11181, 11437), (14521, 15687)]}

G = [('grass', 'wall')]
P = [('paved', 'wall')]

# (side, s0, s1, bands, raceday or None, note)
OVR = {'nordschleife': [
    ('L', 0, 53, G, None, 'T13 straight: grass verge (the barrier stands well out).'),
    ('L', 53, 92, P, None, 'Junction mouth: the link road from the GP circuit (24h route) joins here; asphalt '
                           'across to the barrier line.'),
    ('L', 92, 140, [('paved', {'pav': (1.5, 6.0)}), ('grass', 'wall')], None,
     'Kerbs and asphalt apron where the link merges (LiDAR asphalt 2-4 m), then grass to the armco.'),
    ('R', 6200, 6300, G, 'Kallenhard exit R: white line, grass verge 3-4 m, red/white concrete wall',
     'Kallenhard exit: grass verge to the red/white wall; the pale DOP patch is dry verge, not gravel '
     '(LiDAR reflectance grass-bright, raceday: no paved area).'),
    ('R', 7460, 7530, G, 'Wehrseifen R: white line, grass verge, red/white parapet of the underpass',
     'Wehrseifen: grass verge to the underpass parapet.'),
    ('R', 7975, 8003, P, 'Breidscheid R from ~7925 OSM: kerb, light-grey paved apron, barrier',
     'Breidscheid, before the bridge: paved apron to the barrier (LiDAR asphalt 7984-8000; the pale part reads '
     'bright, kept paved from the street-level evidence).'),
    ('L', 11960, 12190, [('paved', 0.45), ('grass', 'wall')],
     'Karussell inside L: white line, narrow concrete gutter ~0.3 m, edging stone, grass',
     'Karussell, inside: the concrete gutter beyond the line, then grass (no barrier near).'),
    ('L', 16960, 17050, G, 'Mini-Karussell inside L: kerb, then grass',
     'Mini-Karussell, inside: the red/white kerb (kerb inventory) then grass.'),
    ('R', 17905, 17961, G, None, 'After the L 9 bridge: grass verge (the draft took the parapet end for paving).'),
    ('R', 19355, 19500, [('paved', {'pav': (2.5, 6.0)}), ('grass', 'wall')],
     'Antoniusbuche lay-by R: dashed line, lay-by lane outside it',
     'Lay-by at Antoniusbuche: the paved lane outside the dashed line (LiDAR asphalt ~3.5-4 m), then grass to '
     'the barrier.'),
]}


def _note(bands):
    s = [b['surface'] for b in bands]
    if s == ['grass']:
        return 'Grass verge to the barrier.'
    if s == ['paved']:
        return 'Paved to the barrier (junction mouth, apron or lay-by; LiDAR asphalt / DOP grey).'
    if s == ['paved', 'grass']:
        return 'Paved strip or apron beyond the line (LiDAR asphalt, DOP grey), then grass to the barrier.'
    if s == ['gravel', 'grass'] or s == ['paved', 'gravel', 'grass']:
        return 'Gravel (DOP beige/pale stone, LiDAR bright, flat), then grass to the barrier.'
    return 'Bands: ' + ', '.join(s) + '.'


def _sheet(s):
    a = int(s // 1000) * 1000
    return f'rv_{a}_{a + 1000}.png'


def _spec_out(spec, side, s0, s1, rows):
    import nurburgring_runoff_seed as N
    if spec == 'wall':
        return 'wall'
    if isinstance(spec, dict) and 'fix' in spec:
        return [[float(a), float(b)] for a, b in spec['fix']]
    if isinstance(spec, dict) and 'pav' in spec:
        lo, hi = spec['pav']
        r = np.arange(int(s0 * 2), int(s1 * 2)) % len(rows[side]['pav'])
        x = np.clip(N.smooth_line(None, rows[side]['pav'][r], 21, 6), lo, hi)
        return N.thin(np.arange(int(s0 * 2), int(s1 * 2)) * 0.5, x, 0.08)
    return [[float(s0), float(spec)], [float(s1) - 0.5, float(spec)]]


def _cut(zone, a, b):
    """The part of an inventory zone within [a, b) (polylines clipped by interpolation)."""
    z = json.loads(json.dumps(zone))
    z['s0'], z['s1'] = float(max(a, zone['s0'])), float(min(b, zone['s1']))
    for bd in z['bands']:
        if bd['out'] != 'wall':
            s = [p[0] for p in bd['out']]; e = [p[1] for p in bd['out']]
            keep = [[x, y] for x, y in bd['out'] if z['s0'] < x < z['s1'] - 0.5]
            bd['out'] = ([[z['s0'], round(float(np.interp(z['s0'], s, e)), 2)]] + keep +
                         [[z['s1'] - 0.5, round(float(np.interp(z['s1'] - 0.5, s, e)), 2)]])
    z['id'] = f"{z['side']}{int(z['s0'])}"
    return z


def ns_zones(S):
    import nurburgring_runoff_seed as N
    layout = 'nordschleife'
    draft = json.load(open(DATA / layout / 'runoff_seed.json', encoding='utf-8'))['zones']
    rows = {sd: N.per_row(S, sd) for sd in 'LR'}
    stale = STALE[layout]
    out = []
    for side in 'LR':
        ov = sorted([o for o in OVR[layout] if o[0] == side], key=lambda o: o[1])
        Z = sorted([z for z in draft if z['side'] == side], key=lambda z: z['s0'])
        pieces = []
        # draft pieces outside the overrides
        for z in Z:
            segs = [(z['s0'], z['s1'])]
            for o in ov:
                nxt = []
                for a, b in segs:
                    if o[2] <= a or o[1] >= b:
                        nxt.append((a, b)); continue
                    if a < o[1]:
                        nxt.append((a, o[1]))
                    if o[2] < b:
                        nxt.append((o[2], b))
                segs = nxt
            for a, b in segs:
                if b > a:
                    p = _cut(z, a, b); p['_src'] = 'draft'; pieces.append(p)
        for o in ov:
            side_, s0, s1, bands, rd, note = o
            bd = []
            for cls, spec in bands:
                surf, paint = (cls, None) if cls in ('paved', 'gravel', 'grass') else ('paved', cls)
                bd.append({'surface': surf, 'paint': paint, 'out': _spec_out(spec, side, s0, s1, rows)})
            pieces.append({'id': f'{side}{s0}', 'side': side, 's0': float(s0), 's1': float(s1), 'bands': bd,
                           '_src': 'ovr', '_rd': rd, 'notes': note})
        pieces.sort(key=lambda z: z['s0'])
        # crumbs (< 5 m) of the draft between overrides go to the zone before (or after, at the start)
        keep = []
        for p in pieces:
            if p['_src'] == 'draft' and p['s1'] - p['s0'] < 5 and keep:
                keep[-1]['s1'] = p['s1']
            else:
                keep.append(p)
        pieces = keep
        # short draft crumbs (< 10 m) left between overrides join their neighbour's sequence as grass
        merged = []
        for p in pieces:
            single = [b['surface'] for b in p['bands']]
            if (merged and p['_src'] == 'draft' and merged[-1]['_src'] == 'draft' and len(single) == 1 and
                    [b['surface'] for b in merged[-1]['bands']] == single):
                merged[-1]['s1'] = p['s1']
                continue
            merged.append(p)
        for p in merged:
            st = any(a < p['s1'] and p['s0'] < b for a, b in stale)
            ck = CK.format(sheet=_sheet(p['s0']) + ('' if _sheet(p['s0']) == _sheet(p['s1'] - 1) else
                                                     ' + ' + _sheet(p['s1'] - 1)))
            if st:
                ck += CK_ST
            if p.get('_rd'):
                ck += CK_RD.format(rd=p['_rd'])
            if p['_src'] == 'draft':
                ck += ' ; band widths: classifier draft, smoothed'
                p['notes'] = _note(p['bands'])
            p['checked'] = ck
            p['bands'][-1]['out'] = 'wall'
            p['id'] = f"{side}{int(p['s0'])}"
            for k in ('_src', '_rd'):
                p.pop(k, None)
            out.append(p)
    return out


def zones(layout, S):
    if layout == 'nordschleife':
        return ns_zones(S)
    import nurburgring_runoff_24h as T
    return T.zones(S)
