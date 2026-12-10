"""Rebuild SURVEY_DATA/<layout>/lap.npz from the SHIPPED game geometry (src/assets/<layout>_{centerline,profile}.bin),
so the validation tools (edge_check.py, strip and review scripts, anchors-based checks) read exactly what the game
runs, on a machine without the original survey folder.

    python shipped_lap.py <layout> [--out path]      layout: sarthe | nordschleife | nurburgring24h | spa

lap.npz keys: centre (local survey frame = game frame + C0), wl, wr (white-line offsets, profile cols 1 / 23),
wall_l, wall_r (barrier offsets, cols 4 / 26), kerb_l, kerb_r ((start, width), cols 2,3 / 24,25), C0, s0_index, L, ds.
C0 = the station-0 point in the local frame (the game frame is the local frame minus C0). Le Mans and the Nürburgring
values are their exports' (HANDOFF_ORCHESTRATOR.md); Spa's C0 is not stored: run `spa_restore.py register` first
(it writes SURVEY_DATA/spa/restore_C0.json), else (0, 0) with a warning.
s0_index = the planform station of station 0 (anchors such as <layout>_barriers.json are in planform stations).

Float32 storage: offsets agree with the export's to ~1 mm; edge_check numbers match SIGNOFF.md within one count.
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

import export_survey as X
from common import DATA

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / 'src' / 'assets'
C0 = {'sarthe': (0.023, -0.001), 'nordschleife': (385.257, 423.795), 'nurburgring24h': (166.885, 169.948)}
S0_INDEX = {'spa': 6625.80, 'sarthe': 13623.9026, 'nordschleife': 20734.0554, 'nurburgring24h': 25119.4663}
# The exports' s0_index to the precision the shipped run widths pin it (the values above are rounded to 0.1 mm, which
# moves a barrier line by up to 0.1 mm and flips the 1 mm rounding of a few sections.bin run widths): with these every
# shipped run width is reproduced from the anchors (runoff_patch.py); each lies inside the window of values that does
# that (0.7-3 um wide). Spa's anchors put some run widths exactly on a half-millimetre tie, rounded either way in the
# shipped asset (exported by the older spa_export.py), so no single value reproduces all of Spa's.
S0_EXPORT = {'spa': 6625.80, 'sarthe': 13623.9026356, 'nordschleife': 20734.0554288, 'nurburgring24h': 25119.4663176}


def load(layout):
    c = X.unpack_rows((ASSETS / f'{layout}_centerline.bin').read_bytes(), 2).astype(float)
    raw = zlib.decompress((ASSETS / f'{layout}_profile.bin').read_bytes(), -15)
    cols = len(raw) // 4 // len(c)
    p = X.unpack_rows((ASSETS / f'{layout}_profile.bin').read_bytes(), cols).astype(float)
    return c, p


def c0_of(layout):
    if layout in C0:
        return np.array(C0[layout])
    f = DATA / 'spa' / 'restore_C0.json'
    if f.exists():
        return np.array(json.load(open(f))['C0'])
    print('warning: no spa restore_C0.json (run spa_restore.py register); using C0 = (0, 0)', file=sys.stderr)
    return np.zeros(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('layout', choices=sorted(S0_INDEX))
    ap.add_argument('--out')
    a = ap.parse_args()
    c, p = load(a.layout)
    c0 = c0_of(a.layout)
    d = np.linalg.norm(np.diff(np.r_[c, c[:1]], axis=0), axis=1)
    out = Path(a.out) if a.out else DATA / a.layout / 'lap.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, centre=c + c0, wl=np.abs(p[:, 1]), wr=np.abs(p[:, 23]), wall_l=np.abs(p[:, 4]), wall_r=np.abs(p[:, 26]),
             kerb_l=p[:, 2:4], kerb_r=p[:, 24:26], C0=c0, s0_index=S0_INDEX[a.layout], L=d.sum(), ds=d.mean())
    print(f'{a.layout}: {len(c)} stations, L {d.sum():.2f} m, ds {d.mean():.4f}, C0 {c0.round(3).tolist()} -> {out}')


if __name__ == '__main__':
    main()
