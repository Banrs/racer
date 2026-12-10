"""Nürburgring: move the previous game module's hand-placed positions onto the surveyed laps, for the surveyed module
(tools/survey/pending/nurburgring.js → src/world/circuits/nurburgring.js). Re-run whenever a lap.npz changes:

    python nurburgring_module_remap.py [out.js]     (default tools/survey/pending/nurburgring_remap.js;
                                                     at integration: src/world/circuits/nurburgring_remap.js)

Writes NORDSCHLEIFE_REMAP and N24_REMAP (plain numbers; the module reads every lap position from here, none by hand).
Inputs: SURVEY_DATA/<layout>/lap.npz and SURVEY_DATA/oldlayouts/<layout>.json (the previous game layouts; the
old values below are copied from the previous src/world/circuits/nurburgring.js, git 2871747). The remap is
remap_circuit.py's (`stations` / `xy`: rigid fit of the old layout onto the lap); equivalent commands are printed.

- offset: the lap's C0 (station 0 in the local frame of nurburgring_sources.frame()): NURBURGRING_HEIGHTS.offset.
- startLine: Nordschleife: the old grid start, remapped (no painted grid line of its own there). 24h: the thin
  line at the front of the GP grid, which is the frame origin (nurburgring_lap.py CONTROL): its station on the lap
  (≈ +238.2 once station 0 is the chequered band, ≈ 0 on a thin-line lap). poleBar keeps the old offset behind it.
- Stations near the line are kept signed (−L/2 … L/2); lap ranges stay in [0, L).
"""
import json
import sys
from pathlib import Path

import numpy as np

import remap_circuit as RC

HERE = Path(__file__).parent

# the previous module's values (old game stations; xy in old world [x, z south])
OLD = {
    'nordschleife': dict(
        sectors=[6800, 14000], straight=[[17950, 19615]],
        grid=dict(start=152.3, poleBar=142, gantry=156),
        forest=[[250, 20520, .8, 450]], stands=[[0, 0, 4, 55, 7]],
        marshal=220, masts=[0, 0], centre=[850, -2370], pits=None, paddock=None),
    'nurburgring24h': dict(
        sectors=[8150, 16700], straight=[[21965, 23630], [25005, 140]],
        grid=dict(start=0, poleBar=-10.3, gantry=3),
        forest=[[4180, 24940, .8, 450], [25100, 3750, -.8, 300]], stands=[[30, 0, 6, 215, 14]],
        marshal=220, masts=[0, 200], centre=[1240, -2050],
        pits=dict(a0=-150, a1=180, lane=[-190, 225]), paddock=[-190, 225]),
}
CONST = {'nordschleife': 'NORDSCHLEIFE_REMAP', 'nurburgring24h': 'N24_REMAP'}


def thin_line_station(lapd):
    """Station of the frame origin (the 24h thin grid line) on the lap: nearest point + projection on its tangent."""
    c = lapd['centre']; n = len(c); ds = float(lapd['ds'])
    i = int(np.argmin(np.hypot(c[:, 0], c[:, 1])))
    t = c[(i + 1) % n] - c[(i - 1) % n]; t /= np.hypot(*t)
    return (i * ds - float(np.dot(c[i], t)))


def layout(name):
    O = OLD[name]
    F, lapd = RC.fit(name, name)
    L = float(lapd['ds']) * len(lapd['centre'])
    cmds = []

    def st(vals, signed=False):
        v = np.asarray(vals, float)
        cmds.append('python remap_circuit.py stations %s %s %s' % (name, name, ' '.join('%g' % x for x in v.ravel())))
        out = RC.stations(F, lapd, v.ravel()).reshape(v.shape) % L
        if signed:
            out = np.where(out > L / 2, out - L, out)
        return np.round(out, 1).tolist()

    r = {}
    r['offset'] = [round(float(x), 3) for x in lapd['C0']]
    r['length'] = round(L, 1)
    r['sectors'] = st(O['sectors'])
    r['straightModeZones'] = [dict(start=a, end=b) for a, b in st(O['straight'])]
    g = O['grid']
    g0, gp, gg = st([g['start'], g['poleBar'], g['gantry']], signed=True)
    if name == 'nurburgring24h':
        line = round(thin_line_station(lapd), 1)
        line = line - L if line > L / 2 else line
        r['startGrid'] = dict(start=line, poleBar=round(line + gp - g0, 1), gantry=round(line + gg - g0, 1))
    else:
        r['startGrid'] = dict(start=g0, poleBar=gp, gantry=gg)
    r['forest'] = [ab + f[2:] for ab, f in zip(st([f[:2] for f in O['forest']]), O['forest'])]
    r['stands'] = [[s] + k[1:] for s, k in zip(st([k[0] for k in O['stands']], signed=True), O['stands'])]
    r['marshal'] = st([O['marshal']], signed=True)[0]
    r['masts'] = st(O['masts'], signed=True)
    if O['pits']:
        p = O['pits']
        a0, a1, l0, l1 = st([p['a0'], p['a1']] + p['lane'], signed=True)
        r['pits'] = dict(a0=a0, a1=a1, lane=[l0, l1])
        r['paddock'] = st(O['paddock'], signed=True)
        if name == 'nurburgring24h':
            # surveyed GP pit lane (anchors/nurburgring24h_pitlane.json, HANDOFF_nurburgring.md "Pit lane"): garage line
            # from lap -13 to 295 (LiDAR roof edge), lane from the pit-entry split (-126) to the exit opening (341); the
            # old game's pits sat ~100-175 m further on. The paddock and its masts follow the garages.
            r['pits'] = dict(a0=-13.0, a1=295.0, lane=[-126.0, 341.0])
            r['paddock'] = [-126.0, 341.0]
            r['masts'] = [-13.0, 295.0]
    else:
        r['pits'] = None; r['paddock'] = None
    q = RC.world_xy(F, [O['centre']])[0]
    cmds.append('python remap_circuit.py xy %s %s %g %g' % (name, name, *O['centre']))
    r['terrainCenter'] = [round(float(q[0])), round(float(q[1]))]
    return r, cmds


def main(out):
    lines = ['// Nürburgring: lap positions of the previous game module moved onto the surveyed laps. GENERATED by',
             '// tools/survey/nurburgring_module_remap.py (re-run it when a lap changes; do not edit by hand).']
    for name in OLD:
        r, cmds = layout(name)
        print(name, json.dumps(r))
        print('\n'.join('  ' + c for c in cmds))
        lines.append('const %s = %s;' % (CONST[name], json.dumps(r, ensure_ascii=False)))
    lines.append('\nexport { %s };\n' % ', '.join(CONST.values()))
    Path(out).write_bytes('\n'.join(lines).encode('utf-8'))
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / 'pending' / 'nurburgring_remap.js')
