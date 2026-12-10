"""Rewrite ONLY the barrier zones line (const <C>_ZONES = [...];) of the surveyed layout files from the barrier anchors,
with circuit_export's logic ('none' runs, steps between runs, the anchors' gaps; zone ends midway between stations),
without a full export (no SURVEY_DATA needed): the lap's station count and spacing come from the shipped centreline
(src/assets/<layout>_centerline.bin, as the game reads it), s0_index from shipped_lap.py (S0_EXPORT). Every other
byte of the file is kept. Checks first that the anchors give the shipped run widths (profile.bin), i.e. that they are
the ones the assets were exported from. After a barrier anchor edit, run runoff_patch.py instead: it regenerates the run
widths, run-off bands and this line together.

    python zones_patch.py [layout ...]      layouts: spa sarthe nordschleife nurburgring24h (default: all)
    python zones_patch.py --check           only report; write nothing
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import circuit_export as CE
import shipped_lap as SL

FILES = {'spa': ('spa_layout.js', 'SPA'), 'sarthe': ('sarthe_survey.js', 'SARTHE_SURVEY'),
         'nordschleife': ('nordschleife_survey.js', 'NORDSCHLEIFE'), 'nurburgring24h': ('nurburgring24h_survey.js', 'N24')}


def zones_line(layout, verify=True):
    """(new zones line, summary) for one layout. verify: first check that the anchors give the shipped run widths
    (runoff_patch.py skips it when it reports run widths it has not yet written)."""
    const = FILES[layout][1]
    c, p = SL.load(layout)
    n = len(c)
    ds = np.linalg.norm(np.diff(np.r_[c, c[:1]], axis=0), axis=1).mean()
    lapd = dict(s0_index=SL.S0_EXPORT[layout])
    B = json.load(open(CE.ANCHORS / f'{layout}_barriers.json', encoding='utf-8'))
    run, types, rid = CE.barrier_runs(B, lapd, n)
    # the shipped run widths: profile columns 4 / 26 (wall) less 1 / 23 (white line), per side
    for k, (cw, cl) in enumerate(((4, 1), (26, 23)) if verify else ()):
        shipped = np.abs(p[:, cw]) - np.abs(p[:, cl])
        ok = ~np.isnan(run[:, k])
        err = np.abs(run[ok, k] - shipped[ok]).max()
        if err > 0.01:
            raise SystemExit(f'{layout}: anchors give run widths {err:.3f} m off the shipped profile ({"LR"[k]}): '
                             'not the exported anchors (runoff_patch.py regenerates the run widths)')
    zones = CE.barrier_zones(types, ds, B, rid, lapd['s0_index'])
    summary = []
    for side in 'LR':
        z = [q for q in zones if q[0] == side]
        none = [q for q in z if q[3] == 'none']
        summary.append(f'{side}: zones {len(z)}, none {len(none)} ({sum(q[2] - q[1] for q in none):.0f} m), '
                       f'steps {sum(len(q) > 4 for q in z)}, gaps {len(B.get("gaps", {}).get(side, []))}')
    return f'const {const}_ZONES = {json.dumps(zones)};', '; '.join(summary)


def apply(layout, check=False, verify=True):
    """Replace the zones line of one layout's file (unless check). Returns (changed, summary, path)."""
    path = CE.CIRCUITS / FILES[layout][0]
    lines = path.read_bytes().decode('utf-8').split('\n')
    at = [i for i, l in enumerate(lines) if l.startswith(f'const {FILES[layout][1]}_ZONES = ')]
    if len(at) != 1:
        raise SystemExit(f'{path.name}: expected one zones line, found {len(at)}')
    line, summary = zones_line(layout, verify)
    changed = line != lines[at[0]]
    if changed and not check:
        lines[at[0]] = line
        path.write_bytes('\n'.join(lines).encode('utf-8'))
    return changed, summary, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('layouts', nargs='*', help=' | '.join(FILES))
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if set(a.layouts) - set(FILES):
        ap.error(f'unknown layout {sorted(set(a.layouts) - set(FILES))}')
    for layout in a.layouts or FILES:
        changed, summary, path = apply(layout, a.check)
        print(f'{layout}: {summary}' + ('' if changed else ' (unchanged)'))
        if changed and not a.check:
            print(f'  wrote {path.relative_to(CE.REPO)}')


if __name__ == '__main__':
    main()
