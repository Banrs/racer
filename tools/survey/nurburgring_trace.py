"""Trace a painted line (or a step) for a guide: refine a rough polyline drawn by eye on a zone view onto the feature,
separately in the 2025 LiDAR (linear reflectance) and the 2023 DOP (luminance, registered if register_*.npz exist),
and report how the two agree. The guide points written to anchors/nurburgring_guides.json come from this output
(the mean of the sources where both see the feature), never from the rough polyline.

    python nurburgring_trace.py <E0,N0> <E1,N1> [...] [--tol=0.8] [--step=0.5] [--kind=ridge|rise|fall] [--side=L|R]
        [--src=lidar,dop]
    python nurburgring_trace.py --npz=osm_nordschleife.npz --key=osm --s0=11930 --s1=12130 --off=4.6 [...]
  points: rough polyline (native EPSG:25832), in travel order; or a piece of a closed polyline from an npz in
  SURVEY_DATA/nurburgring offset by --off m along its left normal (+ = left). --side tells which way is outward (away
  from the track) for 'rise' (first rise outward of the track surface) and 'fall' (first darkening).
Prints per-source coverage, the LiDAR-DOP offset statistics and the refined polyline (JSON list, every --step m; to
--out=<file> if given): per source, samples > 0.2 m off the source's own running median are dropped, the sources are
averaged, gaps interpolated (gaps > 6 m are reported) and the result lightly smoothed.
"""
import json
import sys

import numpy as np
from scipy.ndimage import median_filter

from nurburgring_sources import frame, EPSG
from nurburgring_raster import DopMosaic, LidarMosaic

DD = 0.02


def densify(P, step):
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    t = np.arange(0, s[-1] + 1e-9, step)
    return np.column_stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])])


def normals(P):
    d = np.gradient(P, axis=0)
    d /= np.hypot(d[:, 0], d[:, 1])[:, None]
    return np.column_stack([-d[:, 1], d[:, 0]])          # left of travel


def feature(V, u, kind, tol):
    """Per profile: offset of the feature nearest u = 0 within +-tol (NaN if none)."""
    n = V.shape[0]
    out = np.full(n, np.nan)
    j0, j1 = np.searchsorted(u, -tol), np.searchsorted(u, tol)
    k = int(round(0.3 / DD))
    for i in range(n):
        v = V[i]
        if not np.isfinite(v[j0:j1]).all():
            continue
        if kind == 'ridge':
            base = np.minimum(np.minimum.accumulate(v[j0:j1]), np.minimum.accumulate(v[j0:j1][::-1])[::-1])
            ex = v[j0:j1] - base                          # height above the lower of the two sides
            cand = [j for j in range(1, len(ex) - 1) if ex[j] >= ex[j - 1] and ex[j] > ex[j + 1]
                    and ex[j] > 0.35 * np.nanmax(ex) and ex[j] > 0.02]
            if not cand:
                continue
            j = min(cand, key=lambda j: abs(u[j0 + j]))
            jj = j0 + j
            a, b, c = v[jj - 1], v[jj], v[jj + 1]
            den = a - 2 * b + c
            out[i] = u[jj] + (0.5 * (a - c) / den * DD if den < 0 else 0)
        else:
            w = v[j0:j1] if kind == 'rise' else -v[j0:j1]
            lo, hi = np.percentile(w[:k], 50), np.percentile(w[-k:], 50)
            if hi - lo < 0.03:
                continue
            half = (lo + hi) / 2
            cross = np.nonzero((w[:-1] < half) & (w[1:] >= half))[0]
            if not len(cross):
                continue
            c = min(cross, key=lambda j: abs(u[j0 + j]))
            f = (half - w[c]) / max(w[c + 1] - w[c], 1e-9)
            out[i] = u[j0 + c] + f * DD
    return out


def rough_line(fr, spec, step):
    """Local polyline from a spec: {'pts': [[E, N], ...]} (native) or {'npz', 'key', 's0', 's1', 'off'} (a piece of a
    closed polyline in SURVEY_DATA/nurburgring, offset along its left normal)."""
    if 'npz' in spec:
        from common import tangents_closed
        from nurburgring_sources import ND
        C = np.load(ND / spec['npz'])[spec.get('key', 'centre')]
        n = len(C); idx = np.arange(int(spec['s0']), int(spec['s1']) + 1) % n
        t, nlc = tangents_closed(C)
        return densify(C[idx] + nlc[idx] * float(spec.get('off', 0)), step)
    Pn = np.asarray(spec['pts'], float)
    return densify(np.column_stack(fr.local(EPSG, Pn[:, 0], Pn[:, 1])), step)


_SRC = {}


def trace(fr, P, side='L', kind='ridge', tol=0.8, srcs=('lidar', 'dop'), log=print):
    """Refine local polyline P onto the feature. Returns (native points (n, 2), per-source offsets dict, combined
    offsets, stats dict)."""
    from scipy.ndimage import gaussian_filter1d
    nl = normals(P)
    o = nl if side == 'L' else -nl                         # outward = away from the track
    u = np.arange(-tol - 0.4, tol + 0.4 + DD / 2, DD)
    X = P[:, None, 0] + o[:, None, 0] * u[None]; Y = P[:, None, 1] + o[:, None, 1] * u[None]
    res, st = {}, {}
    for s in srcs:
        if s not in _SRC:
            if s == 'lidar':
                _SRC[s] = LidarMosaic(fr, attr='reflin', sigma=0.1, minw=0.02).value
            else:
                shift = None
                try:
                    from nurburgring_register import dop_shift
                    shift = dop_shift()
                except Exception:
                    pass
                D = DopMosaic(fr, shift=shift)
                _SRC[s] = lambda X, Y, D=D: np.nanmean(D.sample(X, Y), axis=-1)
        V = median_filter(_SRC[s](X, Y), size=(3, 1))      # 3 neighbours along the line (NaN spreads: no support)
        res[s] = feature(V, u, kind, tol)
        st[f'{s}_cover'] = float(np.isfinite(res[s]).mean())
        log(f'  {s}: feature at {st[f"{s}_cover"]:.2f} of {len(P)} points; offset median '
            f'{np.nanmedian(res[s]) if np.isfinite(res[s]).any() else np.nan:+.3f} m')
    if len(res) == 2:
        d = res['lidar'] - res['dop']
        ok = np.isfinite(d)
        if ok.any():
            st.update(n=int(ok.sum()), med=float(np.median(d[ok])), p50=float(np.median(np.abs(d[ok]))),
                      p95=float(np.percentile(np.abs(d[ok]), 95)), w25=float(np.mean(np.abs(d[ok]) <= 0.25)))
            log(f'  LiDAR - DOP: n {st["n"]} median {st["med"]:+.3f} |d| p50 {st["p50"]:.3f} p95 {st["p95"]:.3f}; '
                f'within 0.25 m {st["w25"]:.3f}')
    # combine: per source, drop samples > 0.2 m off its own running median (a jump to a neighbouring ridge), mean of
    # the sources, gaps interpolated, light Gaussian smoothing (sigma 1.5 samples)
    A = np.array([res[s] for s in srcs])
    for k in range(len(A)):
        a = A[k]; ok = np.isfinite(a)
        if ok.sum() < 3:
            continue
        med = median_filter(np.interp(np.arange(len(a)), np.nonzero(ok)[0], a[ok]), 9, mode='nearest')
        A[k][np.abs(a - med) > 0.2] = np.nan
    with np.errstate(all='ignore'):
        m = np.nanmean(A, axis=0)
    ok = np.isfinite(m)
    if not ok.any():
        raise ValueError('no feature found')
    gaps, i = [], 0
    while i < len(ok):
        if not ok[i]:
            j = i
            while j < len(ok) and not ok[j]:
                j += 1
            gaps.append((i, j))
            i = j
        else:
            i += 1
    st['gaps'] = gaps
    m = gaussian_filter1d(np.interp(np.arange(len(m)), np.nonzero(ok)[0], m[ok]), 1.5, mode='nearest')
    for k, s in enumerate(srcs):
        r = A[k] - m
        r = r[np.isfinite(r)]
        if len(r):
            log(f'  {s} about the combined line: kept {len(r)} of {len(m)}, |r| p50 {np.median(np.abs(r)):.3f} '
                f'p95 {np.percentile(np.abs(r), 95):.3f}')
    Q = P + o * m[:, None]
    E, N = fr.native(EPSG, Q[:, 0], Q[:, 1])
    return np.column_stack([E, N]), res, m, st


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    opt = dict(a[2:].split('=', 1) for a in sys.argv[1:] if a.startswith('--'))
    tol = float(opt.get('tol', 0.8)); step = float(opt.get('step', 0.5)); kind = opt.get('kind', 'ridge')
    side = opt.get('side', 'L'); srcs = opt.get('src', 'lidar,dop').split(',')
    fr = frame()
    spec = opt if 'npz' in opt else {'pts': [[float(v) for v in a.split(',')] for a in args]}
    P = rough_line(fr, spec, step)
    Q, res, m, st = trace(fr, P, side, kind, tol, srcs)
    print('gaps (samples):', [(a, b) for a, b in st['gaps'] if (b - a) * step > 6])
    pts = [[round(float(e), 2), round(float(n), 2)] for e, n in Q]
    if 'out' in opt:
        json.dump(pts, open(opt['out'], 'w'))
        print(f'{len(pts)} points -> {opt["out"]}')
    else:
        print(json.dumps(pts))


if __name__ == '__main__':
    main()
