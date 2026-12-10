"""Narrow dark lines (armco rail + shadow) per 10 m block in both photo flights: a map for setting armco windows.

    python sarthe_barriers_work/linescan.py <L|R> s0 s1 [--e0 0.5] [--e1 20] [--block 10]

Per block: the mean luminance across e (rows of the block), minus its 2 m running median, gives narrow dark
features; the strongest within [e0, e1] per flight. Blocks where 2025 and 2022 agree within 0.5 m are joined into
stretches and printed (s range, e median at start/middle/end, spread |2025-2022|, contrast), with the LiDAR peak height
near the line (armco 0.6-0.8 m when seen at all, walls 1-1.3 m).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from draft import arr, S, E  # noqa: E402


def scan(side, s0, s1, e0=0.5, e1=20.0, block=10.0):
    c = np.flatnonzero((E >= e0 - 2) & (E <= e1 + 2))
    inner = (E[c] >= e0) & (E[c] <= e1)
    H = arr('h' + side)
    out = []
    for b0 in np.arange(s0, s1, block):
        r = np.flatnonzero((S >= b0) & (S < b0 + block))
        if not len(r):
            continue
        res = {}
        for f in ('2025', '2022'):
            lum = arr(f + side)[r][:, c].mean(0)
            d = median_filter(lum, size=9, mode='nearest') - lum       # dark = positive
            d[~inner] = -1
            k = int(np.argmax(d))
            res[f] = (E[c[k]], d[k])
        h = np.nanmax(H[r][:, c], 0)
        k = int(np.argmin(np.abs(E[c] - res['2025'][0])))
        hp = float(np.nanmax(h[max(0, k - 4):k + 5]))
        out.append((b0, res['2025'][0], res['2025'][1], res['2022'][0], res['2022'][1], hp))
    return out


def stretches(out, block, single=False):
    cur = []
    allst = []
    for row in out:
        b0, ea, ca, eb, cb, hp = row
        ok = (ca > 20) if single else (abs(ea - eb) < 0.5 and ca > 6 and cb > 6)
        m = ea if single else (ea + eb) / 2
        if ok and cur and abs(m - cur[-1][6]) < 0.6 and b0 - cur[-1][0] <= block + 1e-6:
            cur.append(row + (m,))
        else:
            if len(cur) >= 2:
                allst.append(cur)
            cur = [row + (m,)] if ok else []
    if len(cur) >= 2:
        allst.append(cur)
    for st in allst:
        a = np.array([x[:7] for x in st])
        m = a[:, 6]
        print(f'  {a[0, 0]:7.0f}-{a[-1, 0] + block:7.0f}  e {m[0]:5.2f} / {m[len(m) // 2]:5.2f} / {m[-1]:5.2f}  '
              f'|25-22| {np.median(np.abs(a[:, 1] - a[:, 3])):.2f}  contrast {np.median(a[:, 2]):4.0f}/{np.median(a[:, 4]):4.0f}  '
              f'lidar h {np.median(a[:, 5]):.2f}')


if __name__ == '__main__':
    a = sys.argv[1:]
    opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
    blk = opt('--block', 10.0)
    o = scan(a[0], float(a[1]), float(a[2]), opt('--e0', 0.5), opt('--e1', 20.0), blk)
    stretches(o, blk, '--single' in a)
