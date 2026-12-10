"""Sub-pixel track edges from orthophotos.

A coarse edge (closed polyline, ~1 m spacing, good to about +-1 m) is measured along its own outward normals. In each
profile the first feature outward of the track asphalt defines the edge:
  - a thin white line (luminance ridge that falls away again on its far side): the line's centre. Blur and exposure
    do not move a ridge's centre, so this is the preferred measurement;
  - anything else (kerb, grass, gravel, wide paint): the half-maximum point of the rise in departure from the asphalt
    (brightening or change of colour; darkening such as rubber or shadow is ignored). A step's half-maximum point is
    blur-independent too, unless the surface beyond is clipped (saturated): then the rise is skewed inward and the
    measurement is rejected.
Flights are ranked by sharpness; each station takes the best flight with a valid measurement, the others verify.
The fit is a robust smoothing spline whose wavelength starts long (paint lines are smooth over tens of metres) and is
shortened only where the residuals show a real bend that the long fit would cut.

u is the offset along the edge's outward normal (positive = away from the track).
"""
import numpy as np
from scipy.ndimage import uniform_filter1d, median_filter

from common import tangents_closed, circular_smooth
from fitspline import robust_whittaker_multi, lam_for_wavelength

DD = 0.02            # profile sample step (m)
U0, U1 = -2.6, 1.6   # profile extent (inboard part is the asphalt reference)
WIN = 1.2            # search window around the coarse edge
CLIP = 0.93          # luminance treated as saturated


def outward_normals(E, side, sigma=2.0):
    t, nl = tangents_closed(circular_smooth(E, sigma))
    return nl if side == 0 else -nl


def profiles(sampler, E, o, u):
    P = E[:, None, :] + o[:, None, :] * u[None, :, None]
    out = []
    for a in range(0, len(E), 500):
        b = min(len(E), a + 500)
        out.append(sampler(P[a:b, :, 0], P[a:b, :, 1]))
    return np.concatenate(out, 0)


def _box(a, half):
    k = max(1, int(round(2 * half / DD)) | 1)
    return uniform_filter1d(a, k, axis=1, mode='nearest')


def _parabola(y, j):
    j = int(np.clip(j, 1, len(y) - 2))
    a, b, c = y[j - 1], y[j], y[j + 1]
    den = a - 2 * b + c
    return float(j) if den >= 0 else j + float(np.clip(0.5 * (a - c) / den, -1.0, 1.0))


def measure(rgb, u, win=WIN):
    """First feature outward of the asphalt, per station. Returns dict of arrays (NaN where none)."""
    n = rgb.shape[0]
    bad = ~np.isfinite(rgb).all(-1)
    rgb = np.nan_to_num(rgb[..., :3], nan=0.0)
    lum = rgb.mean(-1)
    cv = rgb - lum[..., None]
    inb = (u > -2.4) & (u < -0.7)
    aref = median_filter(np.median(lum[:, inb], axis=1), 9, mode='wrap')
    cref = median_filter(np.median(cv[:, inb], axis=1), (9, 1), mode='wrap')
    e = _box(lum - aref[:, None], 0.04)
    cd = np.sqrt(((cv - cref[:, None, :]) ** 2).sum(-1))
    D = _box(np.sqrt(np.maximum(lum - aref[:, None], 0) ** 2 + cd ** 2), 0.04)
    dev = D[:, inb]
    noise = 1.4826 * np.median(np.abs(dev - np.median(dev, axis=1)[:, None]), axis=1)
    noise = median_filter(noise, 9, mode='wrap')
    T = np.maximum(0.07, 5 * noise)
    j_lo, j_hi = np.searchsorted(u, -win), np.searchsorted(u, win)
    k_pk = int(round(0.5 / DD)); k_ln = int(round(0.4 / DD)); k_cl = int(round(0.6 / DD))
    out = {k: np.full(n, np.nan) for k in ('step', 'line', 'contrast', 'line_contrast')}
    out['clipped'] = np.zeros(n, bool); out['inside'] = np.zeros(n, bool); out['why'] = np.zeros(n, np.int8)  # 1 nodata 2 nofeature 3 inside
    for i in range(n):
        Di = D[i]
        if bad[i, j_lo:j_hi].any():
            out['why'][i] = 1
            continue
        above = np.nonzero(Di[j_lo:j_hi] > T[i])[0]
        if not len(above):
            out['why'][i] = 2
            continue
        j0 = j_lo + above[0]
        if j0 == j_lo:                        # already off the asphalt at the inner end: coarse edge too far in
            out['inside'][i] = True; out['why'][i] = 3
            continue
        seg = Di[j0:j0 + k_pk]
        jp = j0 + int(np.argmax(seg)); Dp = Di[jp]
        half = Dp / 2
        k = jp
        while k > j_lo and Di[k] > half:
            k -= 1
        # linear interpolation of the half-maximum crossing between k and k+1
        f = (half - Di[k]) / max(Di[k + 1] - Di[k], 1e-6)
        out['step'][i] = u[k] + np.clip(f, 0, 1) * DD
        out['contrast'][i] = Dp
        out['clipped'][i] = lum[i, j0:j0 + k_cl].max() >= CLIP
        # thin white line: luminance ridge near the onset that drops on its far side
        ei = e[i]
        jl = j0 + int(np.argmax(ei[j0:j0 + k_ln]))
        ep = ei[jl]
        if ep > 0.08 and cd[i, jl] < 0.15:
            far = ei[jl:jl + k_ln]
            if far.min() < 0.8 * ep and ei[max(j_lo, jl - k_ln):jl].min() < 0.4 * ep:
                out['line'][i] = u[0] + _parabola(ei, jl) * DD
                out['line_contrast'][i] = ep
    return out


def adaptive_fit(Y, W, long_wave=40.0, min_wave=6.0, tol=0.08, iters=6, scale=0.06):
    """Robust multi-layer smoothing spline (periodic) with per-station wavelength: start long everywhere, shorten only
    where the locally averaged residual shows a systematic miss (a real bend) larger than tol."""
    n = Y.shape[1]
    wave = np.full(n, long_wave)
    for _ in range(iters):
        z, Wk = robust_whittaker_multi(Y, W, lam_for_wavelength(wave), scale=scale)
        R = np.where(Wk > 0, np.nan_to_num(Y) - z[None], 0.0)
        num = uniform_filter1d((R * Wk).sum(0), 7, mode='wrap'); den = uniform_filter1d(Wk.sum(0), 7, mode='wrap')
        rm = np.where(den > 0.2, num / np.maximum(den, 1e-9), 0.0)
        miss = np.abs(rm) > tol
        if not miss.any():
            break
        grow = uniform_filter1d(miss.astype(float), 21, mode='wrap') > 0
        if not (grow & (wave > min_wave)).any():
            break
        wave = np.where(grow, np.maximum(min_wave, wave * 0.6), wave)
        wave = np.exp(circular_smooth(np.log(wave), 4))
    return z, Wk, wave


# observation layers: (flight, measurement, weight). Line centres from every flight; steps only from the sharp flight.
LAYERS = (('2024', 'line', 1.0), ('2025p', 'line', 0.5), ('2026', 'line', 0.6), ('2024', 'step', 0.35))


def measure_all(samplers, E, side, win=WIN):
    """samplers: dict name -> sampler. Measures every flight along the coarse edge's outward normals."""
    u = np.arange(U0, U1 + DD / 2, DD)
    o = outward_normals(E, side)
    return o, {nm: measure(profiles(smp, E, o, u), u, win) for nm, smp in samplers.items()}


def fit_layers(per, E, o, layers=LAYERS, exclude=(), fixed=None):
    """Fit the edge through the observation layers (flights in exclude are left out, for an independent check).
    fixed: stations held where E already is (a drawn taper with no paint to follow)."""
    Y, W, names = [], [], []
    if fixed is not None and fixed.any():
        Y.append(np.where(fixed, 0.0, np.nan)); W.append(np.full(len(E), 20.0)); names.append('fixed')
    for nm, key, wt in layers:
        if nm not in per or nm in exclude:
            continue
        m = per[nm]
        v = m[key].copy()
        if key == 'step':
            v[np.isfinite(m['line']) | m['clipped']] = np.nan     # a line was found, or the surface is saturated
        if fixed is not None:
            v[fixed] = np.nan
        Y.append(v); W.append(np.full(len(E), wt)); names.append(f'{nm}_{key}')
    Y = np.array(Y); W = np.array(W)
    z, Wk, wave = adaptive_fit(Y, W)
    return dict(E=E + o * z[:, None], z=z, Y=Y, W=W, Wk=Wk, wave=wave, layers=names, o=o)
