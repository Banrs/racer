"""Text summary of ridge.npz for one side: stretches where the first LiDAR ridge is continuous (|de| < JUMP between
0.5 m rows, short dropouts bridged), with the e at the start/middle/end and the median peak height.
    python sarthe_barriers_work/ridges_txt.py <L|R> [s0 s1] [--min 10] [--jump 0.6]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA  # noqa: E402

a = sys.argv[1:]
opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
pos = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or not a[i - 1].startswith('--'))]
side = pos[0]
R = np.load(DATA / 'sarthe' / 'review' / 'bar' / 'ridge.npz')
s, e, h = R['s'], R['e' + side], R['h' + side]
s0, s1 = (float(pos[1]), float(pos[2])) if len(pos) > 2 else (0, s[-1] + 1)
MIN, JUMP = opt('--min', 10.0), opt('--jump', 0.6)
idx = np.flatnonzero((s >= s0) & (s < s1))
runs, cur, last = [], [], None
for i in idx:
    if not np.isfinite(e[i]):
        continue
    if cur and (abs(e[i] - e[last]) > JUMP * max(1, (i - last)) or i - last > 8):
        runs.append(cur); cur = []
    cur.append(i); last = i
if cur:
    runs.append(cur)
for r in runs:
    r = np.array(r)
    if s[r[-1]] - s[r[0]] < MIN:
        continue
    m = r[len(r) // 2]
    print(f'{s[r[0]]:7.1f}-{s[r[-1]]:7.1f} ({s[r[-1]] - s[r[0]]:5.1f} m)  e {e[r[0]]:5.2f} / {e[m]:5.2f} / {e[r[-1]]:5.2f}'
          f'  e range {np.nanmin(e[r]):5.2f}..{np.nanmax(e[r]):5.2f}  h med {np.nanmedian(h[r]):4.2f}')
