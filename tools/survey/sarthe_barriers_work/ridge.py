"""First LiDAR object beyond each edge, per 0.5 m row of the Sarthe lap strips (a drafting aid for the hand reading;
never used without looking at the view).

For each row and side: the first e >= E_MIN where the object height (top - ground, max over 3 rows) reaches H_ON,
with at least 0.5 m of the next metre above H_ON/2 (a ridge, not a single return); the face is where the height
crosses H_ON/2 going outward. Also the ridge's peak height within 1.5 m beyond the face.
    python sarthe_barriers_work/ridge.py   -> SURVEY_DATA/sarthe/review/bar/ridge.npz (eL, hL, eR, hR per row)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA  # noqa: E402

E_MIN, H_ON = 0.3, 0.4


def first_ridge(H, e):
    n, m = H.shape
    eo = np.full(n, np.nan); hp = np.full(n, np.nan)
    on = H >= H_ON
    half = H >= H_ON / 2
    de = e[1] - e[0]
    k1 = int(round(1.0 / de))
    j0 = int(np.searchsorted(e, E_MIN))
    for i in range(n):
        cand = np.flatnonzero(on[i, j0:]) + j0
        for j in cand:
            if half[i, j:j + k1].sum() >= k1 // 2:
                a = j
                while a > j0 and H[i, a - 1] >= H_ON / 2:
                    a -= 1
                y0 = H[i, a - 1] if a > 0 else 0.0
                y1 = H[i, a]
                eo[i] = e[a - 1] + (H_ON / 2 - y0) / max(y1 - y0, 1e-6) * de if a > 0 else e[a]
                hp[i] = H[i, a:a + int(1.5 / de)].max()
                break
    return eo, hp


if __name__ == '__main__':
    D = DATA / 'sarthe'
    X = np.load(D / 'strips_lap.npz')
    out = {}
    for side in 'LR':
        H = np.nan_to_num(X['s' + side] - X['t' + side]).astype(np.float32)
        H = maximum_filter1d(H, 3, axis=0, mode='wrap')
        eo, hp = first_ridge(H, X['e'])
        out['e' + side] = eo; out['h' + side] = hp
        print(side, 'rows with a ridge within 70 m: %.1f %%' % (100 * np.isfinite(eo).mean()))
    (D / 'review' / 'bar').mkdir(parents=True, exist_ok=True)
    np.savez(D / 'review' / 'bar' / 'ridge.npz', s=X['s'], **out)
