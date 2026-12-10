"""Edge smoothness check: candidate wobbles, steps and bulges in a surveyed lap's track edges.

    python edge_check.py <layout> [--thr 0.15] [--top 40] [--json out.json]

<layout> is a folder under SURVEY_DATA with a lap.npz (spa, sarthe, nordschleife, nurburgring24h), or a path to any
npz with centre, wl, wr (a planform works: stations are then planform stations).

Two measures, both station-based (1 m):
- width bulge: road width wl + wr against its 81 m running median. Catches an edge that bows out or in over 5-60 m,
  e.g. under a bridge or trees where the measurement fell back to a weaker source. With a midline centre a one-sided
  bulge shows at full size here (and at half size in each of wl, wr).
- edge residual: each edge polyline's lateral distance from a cubic fitted over +-12 m of that edge (curvature-safe).
  Catches short kinks and steps (< 10 m), including a shift of both edges together that the width does not see.

A candidate is NOT a defect by itself: real corner widenings, junctions, lay-bys and pit exits show up too. Each one
must be judged on a close-up (photo + LiDAR); the owner's rule is edges within 0.25 m and visibly smooth.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter

H = 12


def edges(c, wl, wr):
    t = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nl = np.c_[-t[:, 1], t[:, 0]]
    return c + nl * wl[:, None], c - nl * wr[:, None]


def edge_residual(E):
    n = len(E)
    idx = (np.arange(-H, H + 1)[None, :] + np.arange(n)[:, None]) % n
    P = E[idx] - E[:, None, :]
    t = E[(np.arange(n) + 2) % n] - E[(np.arange(n) - 2) % n]
    t /= np.linalg.norm(t, axis=1)[:, None]
    x = (P * t[:, None, :]).sum(2)
    y = P[..., 0] * -t[:, None, 1] + P[..., 1] * t[:, None, 0]
    X = np.stack([np.ones_like(x), x, x ** 2, x ** 3], 2)
    out = np.empty(n)
    for k in range(n):
        cf, *_ = np.linalg.lstsq(X[k], y[k], rcond=None)
        out[k] = y[k, H] - cf[0]
    return out


def runs(mask, gap=8, minlen=1):
    R = []
    for i in np.flatnonzero(mask):
        if R and i - R[-1][1] <= gap:
            R[-1][1] = int(i)
        else:
            R.append([int(i), int(i)])
    return [q for q in R if q[1] - q[0] + 1 >= minlen]


def check(path, thr=0.15, rthr=0.08):
    d = np.load(path)
    c, wl, wr = d['centre'], d['wl'], d['wr']
    s0 = float(d['s0_index']) if 's0_index' in d else 0.0
    n = len(c)
    w = wl + wr
    dev = w - median_filter(w, 81, mode='wrap')
    out = []
    for q in runs(np.abs(dev) > thr, minlen=3):
        k = q[0] + int(np.argmax(np.abs(dev[q[0]:q[1] + 1])))
        out.append(dict(kind='width', s0=q[0], s1=q[1], peak=round(float(dev[k]), 3), at=k))
    EL, ER = edges(c, wl, wr)
    for side, E in (('L', EL), ('R', ER)):
        r = edge_residual(E)
        for q in runs(np.abs(r) > rthr, gap=4):
            k = q[0] + int(np.argmax(np.abs(r[q[0]:q[1] + 1])))
            out.append(dict(kind='kink' + side, s0=q[0], s1=q[1], peak=round(float(r[k]), 3), at=k))
    for o in out:
        o['planform'] = [round((o['s0'] + s0) % n), round((o['s1'] + s0) % n)]
    stats = dict(n=n, width_dev_p95=float(np.percentile(np.abs(dev), 95)), width_dev_max=float(np.abs(dev).max()))
    return sorted(out, key=lambda o: -abs(o['peak'])), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('layout')
    ap.add_argument('--thr', type=float, default=0.15)
    ap.add_argument('--rthr', type=float, default=0.08)
    ap.add_argument('--top', type=int, default=40)
    ap.add_argument('--json')
    a = ap.parse_args()
    p = Path(a.layout)
    if not p.suffix:
        p = Path(os.environ.get('SURVEY_DATA', '/home/user/survey-data')) / a.layout / 'lap.npz'
    cands, st = check(p, a.thr, a.rthr)
    print(f'{p}: n {st["n"]}, width deviation p95 {st["width_dev_p95"]:.2f} m, max {st["width_dev_max"]:.2f} m; '
          f'{sum(o["kind"] == "width" for o in cands)} width bulges > {a.thr} m, '
          f'{sum(o["kind"] != "width" for o in cands)} kinks > {a.rthr} m')
    for o in cands[:a.top]:
        print(f'  {o["kind"]:6s} lap {o["s0"]}-{o["s1"]} (planform {o["planform"][0]}-{o["planform"][1]}) peak {o["peak"]:+.2f} m at {o["at"]}')
    if a.json:
        Path(a.json).write_text(json.dumps(dict(stats=st, candidates=cands), indent=1) + '\n', newline='\n')


if __name__ == '__main__':
    sys.exit(main())
