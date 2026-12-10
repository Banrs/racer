"""Seed for a spec file: the first LiDAR ridge per 0.5 m row (ridges.first_ridge), grouped into continuous stretches,
printed as draft.py segments with a guide window +-0.75 m about the stretch's 10 m-median trace. The output is a
STARTING POINT: every segment limit, merge, type and gap is then checked on the sheets (sheet.py) and edited by hand.
    python nurburgring_barriers_work/seed.py <layout> <L|R> s0 s1 [--emin 0] [--merge 20]
Printed per segment: '# h <median peak> d <depth> f <fence share>' so the type can be decided on the sheet.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nurburgring_ground as NG
from ridges import first_ridge

a = sys.argv[1:]
opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
pos = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or not a[i - 1].startswith('--'))]
name, side, s0, s1 = NG.layout_name(pos[0]), pos[1], float(pos[2]), float(pos[3])
emin, merge = opt('--emin', 0.0), opt('--merge', 20.0)
D = NG.out_dir(name)
X = np.load(D / 'strips_lap.npz'); T = np.load(D / 'top_lap.npz')
S, E = X['s'], X['e']
r = np.flatnonzero((S >= s0) & (S <= s1))
H = T['s' + side][r] - X['t' + side][r]
e, pk, wd, tall = first_ridge(H, E, 0.4, lo=emin)
s = S[r]
groups = []; cur = None
for i in range(len(s)):
    if np.isnan(e[i]):
        continue
    if cur and s[i] - s[cur[-1]] <= 3.0 and abs(e[i] - e[cur[-1]]) < 0.8:
        cur.append(i)
    else:
        if cur: groups.append(cur)
        cur = [i]
if cur: groups.append(cur)
groups = [np.array(g) for g in groups if s[g[-1]] - s[g[0]] >= 6]
# merge stretches of the same line across detection holes (gap <= merge m, e step < 1.5 m), keep the nearer of overlaps
out = []
for g in groups:
    if out:
        p = out[-1]
        if s[g[0]] - s[p[-1]] <= merge and abs(e[g[0]] - e[p[-1]]) < 1.5:
            out[-1] = np.r_[p, g]; continue
        if s[g[0]] <= s[p[-1]]:                # overlap: keep the part of the later one beyond the earlier's end
            g = g[s[g] > s[p[-1]]]
            if len(g) < 8:
                continue
    out.append(g)
# fence: rows with a return over 1.8 m within 2 m behind the face, >= 80 % over >= 30 m (checked on the sheets)
tl = np.where(np.isfinite(tall), tall > 1.8, False).astype(float)
from scipy.ndimage import uniform_filter1d
fz = uniform_filter1d(tl, 61, mode='nearest') >= 0.8
fences = []
if fz.any():
    idx = np.flatnonzero(fz)
    for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        if s[g[-1]] - s[g[0]] >= 30:
            fences.append((round(float(s[g[0]]), 1), round(float(s[g[-1]]), 1)))
lines = []; gaps = []
prev = None
for g in out:
    ss, ee = s[g], e[g]
    knots = np.arange(ss[0], ss[-1] + 1e-9, 10.0)
    if knots[-1] < ss[-1]:
        knots = np.r_[knots, ss[-1]]
    tr = [float(np.median(ee[(ss >= k - 5) & (ss <= k + 5)])) if np.any((ss >= k - 5) & (ss <= k + 5)) else np.nan for k in knots]
    tr = np.interp(knots, knots[np.isfinite(tr)], np.array(tr)[np.isfinite(tr)])
    if prev is not None and ss[0] - prev[0] > 1.0:
        lines.append(f"    ({prev[0]:.1f}, {ss[0]:.1f}, 'armco', 'pts', [({prev[0]:.1f}, {prev[1]:.2f}), ({ss[0]:.1f}, {tr[0]:.2f})]),  # GAP {ss[0] - prev[0]:.0f} m: no ridge")
        if ss[0] - prev[0] > 3:
            gaps.append((round(prev[0], 1), round(float(ss[0]), 1)))
    prev = (float(ss[-1]), float(tr[-1]))
    win = ', '.join(f'({k:.1f}, {max(t - 0.75, -1):.2f}, {t + 0.75:.2f})' for k, t in zip(knots, tr))
    lines.append(f"    ({ss[0]:.1f}, {ss[-1]:.1f}, 'armco', 'ridge', [{win}]),  # h {np.median(pk[g]):.2f} d {np.median(wd[g]):.2f} "
                 f"f {np.mean(tall[g] > 1.8):.0%} e {ee.min():.1f}..{ee.max():.1f}")
print('SEG = [')
print('\n'.join(lines))
print(']')
print('GAPS_SEEN = ' + repr(gaps))
print('FENCE = ' + repr(fences))
