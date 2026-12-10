"""Object-height strips for the barrier/structure reading: ND/objects/*.npz (cut_objects.py) sampled on the lap strip
grid of strips_lap.npz (same rows/columns as nurburgring_strips.run) -> SURVEY_DATA/<layout>/top_lap.npz:
    sL, sR  float32 top surface = tL/tR + object height (max non-ground return 0.1-3.5 m above the DGM1 in the 0.25 m
            cell containing the strip point; no return -> the ground itself), so strip_grid.py's s - t is the object
            height (0 .. 3.5 m).
    python nurburgring_barriers_work/sample_top.py <nordschleife|nurburgring24h>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nurburgring_ground as NG
from nurburgring_sources import ND, frame, EPSG
from nurburgring_strips import row_frames, points, E

CELL = 0.25


def load_cells():
    K, Z = [], []
    for f in sorted((ND / 'objects').glob('*.npz')):
        a = np.load(f)
        if not len(a['ix']):
            continue
        K.append(a['ix'].astype(np.int64) * 10_000_000 + a['iy']); Z.append(a['zmax'] - 0.0)
    K = np.concatenate(K); Z = np.concatenate(Z)
    o = np.argsort(K)
    return K[o], Z[o]


def run(name):
    fr = frame()
    D = NG.out_dir(name)
    P = np.load(D / 'lap.npz')
    X = np.load(D / 'strips_lap.npz')
    s, cc, nn, wl, wr = row_frames(P['centre'], P['wl'], P['wr'])
    assert len(s) == len(X['s']) and np.allclose(s, X['s'])
    K, Z = load_cells()
    out = {}
    for side, w, sg in (('L', wl, +1), ('R', wr, -1)):
        Q = points(cc, nn, w, sg)
        T = X['t' + side]
        top = np.array(T, np.float32)
        for r0 in range(0, len(Q), 2000):
            q = Q[r0:r0 + 2000]
            Ee, Nn = fr.native(EPSG, q[..., 0].ravel(), q[..., 1].ravel())
            k = np.floor(np.asarray(Ee) / CELL).astype(np.int64) * 10_000_000 + np.floor(np.asarray(Nn) / CELL).astype(np.int64)
            j = np.clip(np.searchsorted(K, k), 0, len(K) - 1)
            hit = K[j] == k
            z = np.where(hit, Z[j], np.nan).reshape(q.shape[:2])
            t = T[r0:r0 + 2000]
            top[r0:r0 + 2000] = np.where(np.isfinite(z) & (z > t), z, t)
        out['s' + side] = top
        h = top - T
        print(name, side, 'object cells over 0.4 m: %.2f %%' % (100 * np.mean(h > 0.4)), flush=True)
    np.savez_compressed(D / 'top_lap.npz', s=X['s'], e=X['e'], **out)
    print('written', D / 'top_lap.npz')


if __name__ == '__main__':
    run(NG.layout_name(sys.argv[1]))
