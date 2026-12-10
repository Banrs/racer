"""Spa-Francorchamps: write the game assets from the survey (circuit_export.py does the work; formats in
export_survey.py).

Inputs (SURVEY_DATA/spa): lap.npz (game lap), surface.npz (road surface on the lap), strips_lap.npz (colour and
terrain strips on the lap), old_centreline.json (the previous game layout, only for corner names), and
tools/survey/anchors/spa_barriers.json (barrier lines, in planform stations; optional: without it the previous
game's walls are reused as a provisional barrier line).

Then finish_survey.finish (kerb cross-sections, smoothing, run-off clean-up).
Outputs: src/assets/spa_centerline.bin, spa_profile.bin, spa_sections.bin; src/world/circuits/spa_layout.js.
Run: python spa_export.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import circuit_export as CE
import export_survey as X
from common import DATA, curvature_closed, circular_smooth

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / 'src' / 'assets'
CIRCUITS = REPO / 'src' / 'world' / 'circuits'
DATUM = 350.0
BAND_STEP = 0.25


def corners_from_layout():
    """The corners of the committed spa_layout.js (for a SURVEY_DATA without old_centreline.json; the lap and its
    stations are unchanged, so they still apply)."""
    js = (CIRCUITS / 'spa_layout.js').read_text(encoding='utf-8')
    return json.loads(js.split('const SPA_GEOMETRY = ')[1].split(';\n')[0])['corners']


def committed_runs(n):
    """Run widths (white line to barrier face) per lap station and side, from the committed spa_profile.bin."""
    import zlib
    b = (ASSETS / 'spa_profile.bin').read_bytes()
    cols = len(zlib.decompress(b, -15)) // 4 // n
    P = X.unpack_rows(b, cols)
    side = (cols - 1) // 2
    return np.stack([P[:, 1 + side * k + 3] - P[:, 1 + side * k] for k in (0, 1)], 1).astype(float)


def corners_from_old(lapd):
    """The previous layout's named corners, moved onto the lap by a rigid fit of the old centreline."""
    if not (DATA / 'spa' / 'old_centreline.json').exists():
        return corners_from_layout()
    O = json.load(open(DATA / 'spa' / 'old_centreline.json', encoding='utf-8'))
    old = np.array(O['pts']); c = lapd['centre'] - lapd['C0']
    tree = cKDTree(c)
    R = np.eye(2); T = np.zeros(2)
    for _ in range(30):
        q = old @ R.T + T; d, j = tree.query(q)
        w = d < np.percentile(d, 90); a, b = old[w], c[j[w]]
        ma, mb = a.mean(0), b.mean(0)
        U, S, Vt = np.linalg.svd((a - ma).T @ (b - mb)); R = Vt.T @ U.T; T = mb - ma @ R.T
    n = len(c); ds = lapd['ds']
    kap = circular_smooth(curvature_closed(c), 3)
    out = []
    for k, (cid, name, s0, s1, apex, dirn, r) in enumerate(O['corners']):
        idx = []
        for s in (s0, s1):
            i = int(round(s / (O['length'] / O['n']))) % O['n']
            idx.append(int(tree.query(old[i] @ R.T + T)[1]))
        i0, i1 = idx
        span = np.arange(i0, i1 + (n if i1 < i0 else 0) + 1) % n
        turn = np.degrees(np.sum(kap[span]) * ds)
        out.append(dict(id=f'T{k + 1}', name=name, s0=round(i0 * ds, 2), s1=round((i0 + len(span) - 1) * ds, 2),
                        a=round(float(turn), 2), r=round(float(1 / max(np.abs(kap[span]).max(), 1e-6)), 2)))
    return out


def provisional_barriers(lapd, Xs):
    """Without anchors/spa_barriers.json: the previous game's run widths and barrier zones (old station 0 is also the
    control line), or the committed assets' walls."""
    n = len(lapd['centre'])
    import zlib
    if not (DATA / 'spa' / 'old_spa_sections.bin').exists():
        print('barriers: PROVISIONAL (the committed assets\' walls)')
        return committed_runs(n), np.full((n, 2), 'armco', dtype=object)
    rows = json.loads(zlib.decompress(open(DATA / 'spa' / 'old_spa_sections.bin', 'rb').read(), -15))
    old = np.array([[r[0], r[1]] for r in rows])
    m = len(old)
    run = np.stack([np.interp(np.arange(n) * m / n, np.arange(m + 1), np.r_[old[:, k], old[:1, k]]) for k in (0, 1)], 1)
    types = np.full((n, 2), 'armco', dtype=object)
    print('barriers: PROVISIONAL (previous game walls)')
    return run, types


SPA = dict(name='spa', const='SPA', layout_js='spa_layout.js', datum=DATUM, band_step=BAND_STEP, surface_key='F21',
           terrain_key='t21', classifier=True, corners=corners_from_old, barriers=provisional_barriers,
           header=['Surveyed Spa-Francorchamps (tools/survey/spa_export.py). Centreline: SPW orthophotos 2024-26, edges to 1 px;',
                   'station 0 is the control line. Cross-sections and surface: assets, see tools/survey/export_survey.py.'])


def main():
    CE.export(SPA)


if __name__ == '__main__':
    main()
