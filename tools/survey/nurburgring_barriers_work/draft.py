"""Nürburgring barrier vertices from hand-set segments (the Le Mans method, sarthe_barriers_work/draft.py):
spec_<layout>_<side>.py -> runs/<layout>_<side>1.py (then build.py -> the JSON).

    python nurburgring_barriers_work/draft.py <nordschleife|nurburgring24h> <L|R> [s0 s1]
Differences to Le Mans: photo flights '2023' (DOP20, leaf-on) with the 2025 LiDAR reflectance ('2025lidar') as
the check; object height from top_lap.npz (0.25 m cell max of the raw 2025 returns, nearest-cell sampled, so the
0.2 m crossing needs no 0.4 m bias: RIDGE_BIAS 0.10, half a column).

spec_<side>.py (LAP stations, set BY HAND: run limits, type, source, search window) defines
    SEG = [(s0, s1, type, src, window[, opts]), ...]
      src 'ridge': the LiDAR object face (first column where the height s - t reaches 0.4 m, held for >= half the next
                   1 m, face = its 0.2 m crossing) inside the window;  walls, tyre walls, Tecpro, fences
      src 'photo': the darkest line inside the window in 2025 and in 2022 (rail + shadow), fitted through both;  armco
      src 'pts'  : window is the vertex list [(s, e), ...] itself (hand points: closures, short pieces)
      src 'none' : e = 70 (no barrier within the strip)
      window: (lo, hi) for the whole segment, or [(s, lo, hi), ...] interpolated along s
      opts: dict(wave=m (smoothing wavelength, default 25 ridge / 40 photo), mode='dark'|'bright', h=0.4 (ridge threshold))
    FENCE = [(s0, s1), ...]   GAPS = [(s0, s1), ...]   (lap stations; build.py converts to planform)
The fit is a robust Whittaker smoother of the per-row detections (0.5 m rows); vertices by Douglas-Peucker at 0.06 m
with at most 20 m between vertices. Per segment it prints the detection rate, the share of detections within 0.25 m of
the fit, and for photo segments the median |2025 - 2022|; for ridge segments the 2025 photo edge offset (cross-check).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from common import DATA  # noqa: E402
from fitspline import lam_for_wavelength  # noqa: E402

LAYOUT = sys.argv[1] if len(sys.argv) > 1 else 'nordschleife'
_Z = np.load(DATA / LAYOUT / 'strips_lap.npz')
_T = np.load(DATA / LAYOUT / 'top_lap.npz')
S, E = _Z['s'], _Z['e']


def whittaker_robust(st, v, w, wave, scale=0.12, iters=6):
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    n = len(v)
    D = sp.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
    lam = lam_for_wavelength(np.full(n - 2, wave / (st[1] - st[0])))
    P = D.T @ sp.diags(lam) @ D
    W0 = w.copy(); W = w.copy()
    vv = np.nan_to_num(v)
    for _ in range(iters):
        z = spsolve((sp.diags(W) + P).tocsc(), W * vv)
        u = (vv - z) / (4.685 * scale)
        W = W0 * np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0)
    return z, W
DE = float(E[1] - E[0])
# The object height is a 0.5 m cell-max grid sampled bilinearly: its 0.2 m crossing falls on average 0.36-0.42 m short
# of the true face (the high cell's centre lies 0-0.5 m behind the face, minus the interpolation ramp). Calibrated on
# the raw COPC points (2nd percentile of e of the points 0.4-3 m high, per 1 m, 9 m around): L 100 +0.36, L 950 +0.34,
# L 1700 +0.48, R 200 +0.59 (pit wall + fence), R 600 +0.40 m; the 2025 photo edge also sits +0.40..+0.55 m beyond the
# raw crossing on L 0-1800. So ridge faces are moved out by RIDGE_BIAS. The printed 'photo edge - face' (strongest 2025
# luminance step within +-1 m) is only a rough check: on thick walls it often takes the far edge or the shadow.
RIDGE_BIAS = 0.10
_C = {}


def arr(k):
    if k not in _C:
        if k in ('hL', 'hR'):
            _C[k] = (_T['s' + k[1]] - _Z['t' + k[1]]).astype(np.float32)
        else:
            _C[k] = _Z[k].astype(np.float32).mean(-1)
    return _C[k]


def window_at(win, st):
    if isinstance(win, tuple) and len(win) == 2 and not isinstance(win[0], (tuple, list)):
        return np.full(len(st), float(win[0])), np.full(len(st), float(win[1]))
    w = np.asarray(win, float)
    return np.interp(st, w[:, 0], w[:, 1]), np.interp(st, w[:, 0], w[:, 2])


def ridge_rows(side, st, lo, hi, hth=0.4):
    H = arr('h' + side)
    out = np.full(len(st), np.nan); pk = np.full(len(st), np.nan)
    for j, x in enumerate(st):
        i = int(np.argmin(np.abs(S - x)))
        c = np.flatnonzero((E >= lo[j] - 1e-6) & (E <= hi[j] + 1e-6))
        h = np.nan_to_num(H[[i - 1, i, (i + 1) % len(S)]][:, c], nan=0.0).max(0)   # rows +-0.5 m (sparse returns)
        for k in np.flatnonzero(h >= hth):
            if True:                                  # one 0.25 m cell suffices: an armco rail is one cell wide
                if k == 0:
                    out[j] = E[c[0]]
                else:
                    a, b = h[k - 1], h[k]
                    out[j] = E[c[k - 1]] + DE * np.clip((hth / 2 - a) / max(b - a, 1e-6), 0, 1) if a < hth / 2 else E[c[k]] - DE / 2
                pk[j] = h[k:k + 6].max()
                break
    return out, pk


def photo_rows(side, st, lo, hi, mode='dark', avg=5, flights=('2023',)):
    res = {}
    for f in flights:
        L = arr(f + side)
        o = np.full(len(st), np.nan)
        for j, x in enumerate(st):
            i = int(np.argmin(np.abs(S - x)))
            rows = np.arange(i - avg // 2, i + avg // 2 + 1) % len(S)
            cw = np.flatnonzero((E >= lo[j] - 2.5) & (E <= hi[j] + 2.5))
            if len(cw) < 12:
                continue
            lum = L[rows][:, cw].mean(0)
            y = median_filter(lum, size=9, mode='nearest') - lum     # narrow (< ~1 m) dark features; a wide dark
            y = y if mode == 'dark' else -y                           # shoulder or shadow does not respond
            inside = (E[cw] >= lo[j] - 1e-6) & (E[cw] <= hi[j] + 1e-6)
            y[~inside] = -99
            c = cw
            k = int(np.argmax(y))
            if 0 < k < len(y) - 1 and y[k] > 8:
                a, b, cc = y[k - 1], y[k], y[k + 1]
                den = a - 2 * b + cc
                o[j] = E[c[0]] + (k + (np.clip(0.5 * (a - cc) / den, -1, 1) if den else 0)) * DE
        res[f] = o
    return res


def photo_edge_offset(side, st, e, half=1.0):
    """Cross-check for ridge segments: the strongest 2025 luminance step within +-half of the LiDAR face."""
    L = arr('2023' + side); d = []
    for x, ee in zip(st[::4], e[::4]):
        i = int(np.argmin(np.abs(S - x)))
        c = np.flatnonzero((E >= ee - half) & (E <= ee + half))
        if len(c) < 5:
            continue
        g = np.abs(np.diff(L[i - 1:i + 2][:, c].mean(0)))
        k = int(np.argmax(g))
        if g[k] > 12:
            d.append(E[c[k]] + DE / 2 - ee)
    return np.array(d)


def dp(s, e, tol=0.06, maxgap=20.0):
    keep = {0, len(s) - 1}
    stack = [(0, len(s) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        t = (s[a + 1:b] - s[a]) / (s[b] - s[a])
        dev = np.abs(e[a + 1:b] - (e[a] + t * (e[b] - e[a])))
        k = int(np.argmax(dev)) + a + 1
        if dev.max() > tol or s[b] - s[a] > maxgap:
            keep.add(k); stack += [(a, k), (k, b)]
    return sorted(keep)


def densify(pts, maxgap=20.0):
    out = [pts[0]]
    for (a, ea), (b, eb) in zip(pts, pts[1:]):
        k = int(np.ceil((b - a) / maxgap - 1e-9))
        for j in range(1, k):
            out.append((round(a + (b - a) * j / k, 1), round(ea + (eb - ea) * j / k, 2)))
        out.append((b, eb))
    return out


def segment(side, seg, verbose=True):
    typ, pts, msg = _segment(side, seg)
    return typ, densify(pts), msg


def _segment(side, seg, verbose=True):
    s0, s1, typ, src, win = seg[:5]
    opts = seg[5] if len(seg) > 5 else {}
    if src == 'none':
        return typ, [(s0, 70.0), (s1, 70.0)], f'{side} {s0:7.1f}-{s1:7.1f} {typ:7s} none'
    if src == 'pts':
        return typ, [(float(a), float(b)) for a, b in win], f'{side} {s0:7.1f}-{s1:7.1f} {typ:7s} hand points ({len(win)})'
    st = np.arange(s0, s1 + 1e-9, 0.5)
    if st[-1] < s1:
        st = np.r_[st, s1]
    lo, hi = window_at(win, st)
    if src == 'ridge':
        v, pk = ridge_rows(side, st, lo, hi, opts.get('h', 0.4))
        v = v + opts.get('bias', RIDGE_BIAS)
        w = np.isfinite(v).astype(float)
        wave = opts.get('wave', 25.0)
        z, W = whittaker_robust(st, v, w, wave, scale=0.15)
        r = v - z
        off = photo_edge_offset(side, st, z)
        msg = (f'{side} {s0:7.1f}-{s1:7.1f} {typ:7s} ridge: found {np.mean(np.isfinite(v)):.0%}, within 0.25 of fit '
               f'{np.mean(np.abs(r[np.isfinite(r)]) < 0.25):.0%}, peak h {np.nanmedian(pk):.2f}; '
               f'photo edge - face {np.median(off) if len(off) else np.nan:+.2f} (n {len(off)}, IQR '
               f'{(np.subtract(*np.percentile(off, [75, 25])) if len(off) > 3 else np.nan):.2f})')
    else:
        d = photo_rows(side, st, lo, hi, opts.get('mode', 'dark'))
        a = d['2023']
        v = a                                   # the fit follows 2025 (sharpest, short shadows: it sits on the LiDAR
        wave = opts.get('wave', 80.0)           # rail returns); 2022 / 2019 and the LiDAR are the cross-checks
        z, W = whittaker_robust(st, v, np.isfinite(a).astype(float), wave, scale=0.12)
        ra = a - z
        chk = []
        for f in ('2025lidar',):
            o = photo_rows(side, st, z - 1.0, z + 1.0, opts.get('mode', 'dark'), flights=(f,))[f] - z
            chk.append(f'{f} {np.nanmedian(o):+.2f} (n {np.isfinite(o).sum()})' if np.isfinite(o).sum() > 5 else f'{f} -')
        H = arr('h' + side); lo_ = []
        for x, zz in zip(st, z):
            i = int(np.argmin(np.abs(S - x)))
            c = np.flatnonzero((E >= zz - 0.75) & (E <= zz + 0.75))
            hh = H[i, c]
            m = (hh > 0.45) & (hh < 1.1)
            if m.any():
                lo_.append(float(np.mean(E[c][m])) - zz)
        lo_ = np.array(lo_)
        chk.append(f'lidar rail {np.median(lo_):+.2f} (n {len(lo_)})' if len(lo_) > 5 else 'lidar rail -')
        msg = (f'{side} {s0:7.1f}-{s1:7.1f} {typ:7s} photo: 2023 found {np.mean(np.isfinite(a)):.0%}, within 0.25 of fit '
               f'{np.mean(np.abs(ra[np.isfinite(ra)]) < 0.25):.0%}; checks vs fit: ' + ', '.join(chk))
    # rows with no detection within 10 m: report
    sup = np.isfinite(v)
    from scipy.ndimage import uniform_filter1d
    lack = uniform_filter1d(sup.astype(float), 21, mode='nearest') == 0
    if lack.any():
        idx = np.flatnonzero(lack)
        msg += ' | NO DATA ' + ' '.join(f'{st[r[0]]:.0f}-{st[r[-1]]:.0f}' for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1))
    z = np.clip(z, -1, 70)
    keep = dp(st, z)
    return typ, [(round(float(st[k]), 1), round(float(z[k]), 2)) for k in keep], msg + f' | e {z.min():.2f}..{z.max():.2f}, {len(keep)} vertices'


def main(side, r0=None, r1=None):
    ns = {}
    exec(open(HERE / f'spec_{LAYOUT}_{side}.py').read(), ns)
    done = []
    for seg in ns['SEG']:
        if r0 is not None and (seg[1] < r0 or seg[0] > r1):
            continue
        typ, pts, msg = segment(side, seg)
        print(msg)
        done.append([seg[3] if not (len(seg) > 5 and seg[5].get('step')) else 'none', typ, pts, ns.get('NOTES', {}).get(seg[0])])
    # joins: the segments are fitted independently, so where one barrier line continues into the next (neither side
    # 'none') a step at the boundary is replaced by a straight ramp over 1.5 x the step (5-25 m) on the traced side
    # (never on hand points); 'none' ends and segments with opts {'step': True} keep their step (separate barriers)
    for k in range(1, len(done)):
        (sa, ta, pa, _), (sb, tb, pb, _) = done[k - 1], done[k]
        if 'none' in (sa, sb) or (sa == 'pts' and sb == 'pts'):
            continue
        d = pb[0][1] - pa[-1][1]
        if abs(d) <= 0.3:
            continue
        L = min(25.0, max(5.0, 1.5 * abs(d)))
        if sb != 'pts':
            s0 = pb[0][0]; L = min(L, (pb[-1][0] - s0) / 2)
            s_, e_ = np.array(pb).T
            ee = float(np.interp(s0 + L, s_, e_))
            done[k][2] = densify([(s0, pa[-1][1]), (round(s0 + L, 1), round(ee, 2))] + [q for q in pb if q[0] > s0 + L + 0.2])
        else:
            s1 = pa[-1][0]; L = min(L, (s1 - pa[0][0]) / 2)
            s_, e_ = np.array(pa).T
            ee = float(np.interp(s1 - L, s_, e_))
            done[k - 1][2] = densify([q for q in pa if q[0] < s1 - L - 0.2] + [(round(s1 - L, 1), round(ee, 2)), (s1, pb[0][1])])
        print(f'   join at {pb[0][0]:.0f}: step {d:+.2f} m ramped over {L:.0f} m')
    runs = []
    for src, typ, pts, note in done:      # NOTES (spec): what each segment's type was checked against
        tag = f'{pts[0][0]:g}-{pts[-1][0]:g}: {note}' if note else None
        if runs and runs[-1][0] == typ and abs(runs[-1][1][-1][0] - pts[0][0]) < 0.01:
            runs[-1][1].extend(pts[1:] if abs(runs[-1][1][-1][1] - pts[0][1]) < 0.3 else pts)
            if tag:
                runs[-1][2].append(tag)
        else:
            runs.append((typ, list(pts), [tag] if tag else []))
    if r0 is not None:
        return
    (HERE / 'runs').mkdir(exist_ok=True)
    out = HERE / 'runs' / f'{LAYOUT}_{side}1.py'
    lines = [f'# {side} side, LAP stations, GENERATED by draft.py from spec_{LAYOUT}_{side}.py (edit the spec, not this file)', 'RUNS = [']
    for typ, pts, notes in runs:
        lines.append(f" ('{typ}', [" + ', '.join(f'({a:g}, {b:g})' for a, b in pts) + ']' + (f', {" | ".join(notes)!r}' if notes else '') + '),')
    lines.append(']')
    lines.append('GAPS = ' + repr([tuple(g) for g in ns.get('GAPS', [])]))
    lines.append('FENCE = ' + repr([tuple(g) for g in ns.get('FENCE', [])]))
    open(out, 'w', newline='').write('\n'.join(lines) + '\n')
    print('wrote', out, len(runs), 'runs')


if __name__ == '__main__':
    a = sys.argv[2:]
    main(a[0], *(float(x) for x in a[1:3]))
