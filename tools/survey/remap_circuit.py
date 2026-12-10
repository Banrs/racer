"""Move a circuit definition's hand-placed positions from its previous (segment) layout onto the surveyed lap.

The surveyed lap has its own map frame (origin on the control line, x east, y north) and its own stations; the old
layout's frame and stations differ by a rigid motion and a few metres of length. circuit_export.old_fit gives the
motion (R, T) and a station map; this applies them:

    python remap_circuit.py stations <name> <game id> <s> [<s> ...]
        old lap stations -> new lap stations (e.g. straightModeZones, startGrid, marshal posts, numeric zones)
    python remap_circuit.py xy <name> <game id> <x> <z> [<x> <z> ...]
        old world points [x east, z south] -> new world points (terrain centre, sites)
    python remap_circuit.py structures <name> <game id> <src/world/circuits/X_structures.js> <CONST> [out.js]
        rewrites a structures module: every `pts` [[x, z], ...], `centre` [x, z] and point `at` [x, z] moves with
        the fit; `at` {s, d} and a bridge's `s` take the new stations (out defaults to overwriting the module)

Inputs: SURVEY_DATA/<name>/lap.npz and SURVEY_DATA/oldlayouts/<game id>.json (old_layout.mjs).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import circuit_export as CE
from common import DATA

REPO = Path(__file__).resolve().parents[2]


def fit(name, game_id, report=True):
    lapd = dict(np.load(DATA / name / 'lap.npz'))
    return CE.old_fit(lapd, DATA / 'oldlayouts' / f'{game_id}.json', report), lapd


def world_xy(F, pts):
    """Old world [x, z] (z south) -> new world [x, z]."""
    p = np.asarray(pts, float).reshape(-1, 2)
    q = F['xy'](np.c_[p[:, 0], -p[:, 1]])
    return np.c_[q[:, 0], -q[:, 1]]


def stations(F, lapd, s):
    L = float(lapd['ds']) * len(lapd['centre'])
    out = np.asarray(F['station'](np.asarray(s, float) % F['O']['length']), float)
    # keep a station's sign convention: negative old stations (before the line) stay negative
    s = np.asarray(s, float)
    return np.where((s < 0) & (out > L / 2), out - L, out)


def remap_structures(F, lapd, obj):
    def pt(p):
        return [round(float(v), 1) for v in world_xy(F, [p])[0]]

    def walk(o, key=None):
        if isinstance(o, dict):
            r = {}
            for k, v in o.items():
                if k == 'pts':
                    r[k] = [pt(p) for p in v]
                elif k == 'centre':
                    r[k] = pt(v)
                elif k == 'at' and isinstance(v, list):
                    r[k] = pt(v)
                elif k == 'at' and isinstance(v, dict) and 's' in v:
                    r[k] = {**v, 's': int(round(float(stations(F, lapd, [v['s']])[0])))}
                elif k == 's' and isinstance(v, (int, float)):
                    r[k] = int(round(float(stations(F, lapd, [v])[0])))
                else:
                    r[k] = walk(v, k)
            return r
        if isinstance(o, list):
            return [walk(v, key) for v in o]
        return o
    return walk(obj)


def load_module(path, const):
    js = ("import('" + Path(path).resolve().as_uri() + "').then(m => process.stdout.write(JSON.stringify(m." + const + ")))")
    return json.loads(subprocess.run(['node', '-e', js], check=True, capture_output=True, text=True).stdout)


def write_module(path, const, obj, src_path, note):
    head = [l for l in Path(src_path).read_text(encoding='utf-8').split('\n') if l.startswith('//')]
    head = [l for l in head if 'remap_circuit.py' not in l] + ['// ' + note]
    body = ['const %s = {' % const]
    for k, v in obj.items():
        if isinstance(v, list):
            body.append('  %s: [' % k)
            body += ['    %s,' % json.dumps(e, ensure_ascii=False, separators=(', ', ': ')) for e in v]
            body.append('  ],')
        else:
            body.append('  %s: %s,' % (k, json.dumps(v, ensure_ascii=False)))
    body.append('};')
    text = '\n'.join(head + body) + '\n\nexport { %s };\n' % const
    Path(path).write_bytes(text.encode('utf-8'))


if __name__ == '__main__':
    cmd, name, gid = sys.argv[1:4]
    F, lapd = fit(name, gid)
    a = sys.argv[4:]
    if cmd == 'stations':
        for s, t in zip(a, stations(F, lapd, [float(x) for x in a])):
            print('%10s -> %9.1f' % (s, t))
    elif cmd == 'xy':
        v = [float(x) for x in a]
        for p, q in zip(np.reshape(v, (-1, 2)), world_xy(F, np.reshape(v, (-1, 2)))):
            print('[%g, %g] -> [%.1f, %.1f]' % (p[0], p[1], q[0], q[1]))
    elif cmd == 'structures':
        src, const = a[0], a[1]
        out = a[2] if len(a) > 2 else src
        obj = remap_structures(F, lapd, load_module(src, const))
        R = F['R']
        write_module(out, const, obj, src, 'Moved onto the surveyed lap by tools/survey/remap_circuit.py (rigid fit: rotation %.3f deg, '
                     'shift %.1f, %.1f m).' % (np.degrees(np.arctan2(R[1, 0], R[0, 0])), F['T'][0], F['T'][1]))
        print('wrote', out)
    else:
        raise SystemExit(__doc__)
