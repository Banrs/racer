"""First LiDAR object ridge per 0.5 m row and side (object height >= H held over half the next 1 m, inside e
-1..E1), summarised as continuous stretches: s0-s1, e range (median), peak h (median), detection share.
    python nurburgring_barriers_work/ridges.py <layout> <L|R> [s0 s1] [--h 0.4] [--e1 70] [--jump 0.8]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nurburgring_ground as NG


def first_ridge(Hrow, E, hth, lo=-1.0, hi=70.0):
    c = np.flatnonzero((E >= lo) & (E <= hi))
    h = np.nan_to_num(Hrow[:, c])
    h = np.maximum(h, np.maximum(np.roll(h, 1, 0), np.roll(h, -1, 0)))   # rows +-0.5 m: the returns are sparse
    ok = h >= hth                                     # one 0.25 m cell is enough: an armco rail is one cell wide
    k = np.argmax(ok, 1); f = ok[np.arange(len(k)), k]
    e = np.where(f, E[c][k], np.nan)
    pk = np.array([h[i, kk:kk + 6].max() if ff else np.nan for i, (kk, ff) in enumerate(zip(k, f))])
    # depth of the object (cells >= 0.3 m from the face on, gaps of one cell bridged) and the tallest return
    # within 2 m behind the face (a catch fence reads 2-3.5 m)
    wd = np.full(len(k), np.nan); tall = np.full(len(k), np.nan)
    for i, (kk, ff) in enumerate(zip(k, f)):
        if not ff:
            continue
        q = h[i, kk:kk + 12] >= 0.3
        j = 0
        while j < len(q) and (q[j] or (j + 1 < len(q) and q[j + 1])):
            j += 1
        wd[i] = j * 0.25; tall[i] = h[i, kk:kk + 9].max()
    return e, pk, wd, tall


def main(name, side, s0=None, s1=None, hth=0.4, e1=70.0, jump=0.8):
    D = NG.out_dir(name)
    X = np.load(D / 'strips_lap.npz'); T = np.load(D / 'top_lap.npz')
    S, E = X['s'], X['e']
    r = np.arange(len(S)) if s0 is None else np.flatnonzero((S >= s0) & (S <= s1))
    H = T['s' + side][r] - X['t' + side][r]
    e, pk, wd, tall = first_ridge(H, E, hth, hi=e1)
    s = S[r]
    # stretches: consecutive detections (gaps <= 3 m) whose e changes by < jump between neighbours
    out = []; cur = None
    for i in range(len(s)):
        if np.isnan(e[i]):
            continue
        if cur and s[i] - s[cur[-1]] <= 3.0 and abs(e[i] - e[cur[-1]]) < jump:
            cur.append(i)
        else:
            if cur: out.append(cur)
            cur = [i]
    if cur: out.append(cur)
    for g in out:
        g = np.array(g)
        span = s[g[-1]] - s[g[0]]
        if span < 4:
            continue
        rate = len(g) / (span / 0.5 + 1)
        print(f'{side} {s[g[0]]:7.1f}-{s[g[-1]]:7.1f} e {e[g[0]]:5.2f}->{e[g[-1]]:5.2f} (med {np.median(e[g]):5.2f}, '
              f'min {e[g].min():5.2f} max {e[g].max():5.2f}) h {np.median(pk[g]):.2f} depth {np.median(wd[g]):.2f} '
              f'fence {np.mean(tall[g] > 1.8):.0%} det {rate:.0%}')


if __name__ == '__main__':
    a = sys.argv[1:]
    opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
    pos = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or not a[i - 1].startswith('--'))]
    main(NG.layout_name(pos[0]), pos[1], *(float(x) for x in pos[2:4]), hth=opt('--h', 0.4), e1=opt('--e1', 70.0),
         jump=opt('--jump', 0.8))
