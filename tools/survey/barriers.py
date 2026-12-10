"""Barrier lines beyond a road edge from object heights (MNS - MNT) on a straightened strip grid.

A barrier (armco, wall, tyre wall, fence footing) is a narrow ridge of object height that runs along the track.
Ridge score: top-hat of the object height across the strip (height above its own opening over OPEN m), so wide
objects (trees, buildings, stands) score only at their edges, averaged along the track to favour continuous lines.
The innermost continuous ridge is tracked by dynamic programming (Viterbi) along the track.
"""
import numpy as np
from scipy.ndimage import grey_opening, uniform_filter1d, maximum_filter1d

OPEN = 3.0          # m: wider objects are not barriers
MIN_E = 0.6         # m beyond the white-line centre: nothing closer is a barrier


def ridge_score(H, de, ds, along=6.0, open_m=OPEN):
    """Top-hat of H (rows along track, cols across) across the strip, smoothed along the track."""
    H = np.nan_to_num(H, nan=0.0)
    k = max(3, int(round(open_m / de)) | 1)
    th = H - grey_opening(H, size=(1, k))
    th = np.clip(th, 0, 1.5)
    return uniform_filter1d(th, max(1, int(round(along / ds))), axis=0, mode='wrap')


def track(score, e, thresh=0.2, slope=0.08, jump=2.5, inner=0.6, none_cost=0.35):
    """Viterbi along rows. States: one per column with e >= MIN_E, plus 'none' (no barrier visible).
    Unary: -(score - thresh) (good where the ridge stands out), plus inner * e / e.max() to prefer the innermost.
    Moving the line costs slope per column; any jump (or entering/leaving 'none') costs `jump`.
    Returns the column index per row (-1 = none)."""
    cols = np.flatnonzero(e >= MIN_E)
    U = -(score[:, cols] - thresh) + inner * e[cols][None] / e.max()
    n, m = U.shape
    back = np.zeros((n, m + 1), np.int32)
    cost = np.r_[U[0], none_cost]
    for r in range(1, n):
        prev, pn = cost[:m], cost[m]
        stay, sarg = l1_transform(prev, slope)
        pa = int(prev.argmin())
        anyc, anyarg = (prev[pa], pa) if prev[pa] <= pn else (pn, m)
        take = stay <= anyc + jump
        back[r, :m] = np.where(take, sarg, anyarg)
        back[r, m] = m if pn <= prev[pa] + jump else pa
        cost = np.r_[np.where(take, stay, anyc + jump) + U[r], min(pn, prev[pa] + jump) + none_cost]
    path = np.zeros(n, np.int32)
    j = int(cost.argmin())
    for r in range(n - 1, -1, -1):
        path[r] = j
        j = back[r, j]
    return np.where(path < m, cols[np.minimum(path, m - 1)], -1)


def l1_transform(c, k):
    """(min_j c[j] + k|i-j|, argmin j) for every i."""
    m = len(c); idx = np.arange(m)
    a = c - k * idx; b = (c + k * idx)[::-1]
    va = np.minimum.accumulate(a) + k * idx
    vb = (np.minimum.accumulate(b))[::-1] - k * idx
    ia = _accumulate_arg(a)
    ib = (m - 1 - _accumulate_arg(b))[::-1]
    return np.minimum(va, vb), np.where(va <= vb, ia, ib)


def _accumulate_arg(a):
    """Index of the running minimum of a (latest index attaining it)."""
    run = np.minimum.accumulate(a)
    idx = np.where(a == run, np.arange(len(a)), 0)
    return np.maximum.accumulate(idx)
