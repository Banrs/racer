"""bankfit.py: reads the two steep banks out of the present skin (prior.json exported WITHOUT banks subtracted).
Each bank is a ramp between a foot line and a knee line in plan, rounded at both; at every station the present
section across it is fitted as rise * ramp + a cubic (the fair skin underneath). Prints the rise along each bank."""
import json, sys, numpy as np
from scipy.interpolate import CubicSpline
P = json.load(open('tools/rb17/skin/prior.json')); g = P['grid']; ns, nw, d, s0 = g['ns'], g['nw'], g['d'], g['s0']
h = np.asarray(g['h'], float).reshape(ns, nw) * g['unit']; m = np.asarray(g['mask']).reshape(ns, nw)
hh = np.where(m > 0, h, np.nan); w = d * np.arange(nw)
def ease(u): return np.where(u <= 0, 0, np.where(u >= 1, u - .5, u ** 4 * (u * u - 3 * u + 2.5)))
def ramp(t, a, b): return 2 * a * ease((t + a) / (2 * a)) - 2 * b * ease((t - 1 + b) / (2 * b))
toe = CubicSpline([-2.42,-2.09,-1.93,-1.77,-1.60,-1.44,-1.28,-1.11,-.90], [.550,.550,.554,.567,.580,.600,.636,.648,.646])
HS = np.array([[.50,.571,.575,.622,.577,.578],[.76,.568,.578,.617,.585,.600],[.98,.578,.558,.609,.598,.651],[1.18,.598,.572,.619,.636,.727],
  [1.35,.610,.607,.623,.657,.774],[1.46,.614,.615,.624,.660,.793],[1.58,.616,.630,.630,.678,.799],[1.72,.622,.637,.646,.679,.792],
  [1.85,.632,.639,.664,.663,.769],[2.01,.648,.637,.685,.651,.705],[2.16,.661,.628,.710,.634,.643]])
htoe = CubicSpline(HS[:, 0], HS[:, 1]); hlip = CubicSpline(HS[:, 0], HS[:, 3])
BANKS = {
  'front': dict(foot=lambda s: toe(s) - .030, knee=lambda s: toe(s) + .062, stations=np.arange(-2.20, -0.94, .05), inner=.09, outer=.14),
  'rear':  dict(foot=lambda s: htoe(s), knee=lambda s: hlip(s) + .023, stations=np.arange(.60, 2.17, .05), inner=.08, outer=.14),
}
which = sys.argv[1]; B = BANKS[which]
from scipy.ndimage import gaussian_filter1d
def fit(s, wf, wk, a, b):
    i = int(round((s - s0) / d)); ok = ~np.isnan(hh[i])
    cs = CubicSpline(w[ok], hh[i][ok])
    x = np.arange(max(w[ok][0], wf - B['inner']), min(w[ok][-1], wf + .09 + B['outer']), .0025); y = cs(x)
    t = (x - wf) / (wk - wf); u = (x - wf) / .1
    A = np.column_stack([ramp(t, a, b), np.ones_like(x), u, u * u, u ** 3])
    sol, *_ = np.linalg.lstsq(A, y, rcond=None); res = y - A @ sol
    return sol[0], np.sqrt((res ** 2).mean()) * 1000
best = None
spans = np.arange(.020, .141, .004)
for a in (.12, .2, .3):
    for b in (.2, .3, .4):
        rows = []; tot = 0
        for s in B['stations']:
            wf = B['foot'](s)
            cands = [(fit(s, wf, wf + sp, a, b), sp) for sp in spans]
            (R, e), sp = min(cands, key=lambda c: c[0][1])
            rows.append((s, wf, sp, R, e)); tot += e * e
        if best is None or tot < best[0]: best = (tot, a, b, rows)
tot, a, b, rows = best
print(f'{which}: fillets a = {a}, b = {b}')
print('    s      foot    span    rise   slope  misfit mm')
for s, wf, sp, R, e in rows: print(f'{s:7.2f}  {wf:.3f}   {sp:.3f}  {R:7.4f}  {R / sp:5.2f}  {e:5.2f}')
