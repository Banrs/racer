"""Road surface heights from a terrain grid: a robust 2-D smoothing spline over (station, lane).

The road between the two edges is described by LANES = 17 lateral positions per station: the centreline and 8 per
side at fractions 1/8..8/8 of that side's width (the game's survey-road crown columns). Heights are sampled slightly
inside the paint (EDGE_INSET) so kerbs and verges do not bias the outer lanes; the outermost lane is then
extrapolated to the edge from the fitted cross-slope.

Smoothing: penalised least squares with second differences along the track (per-station wavelength, periodic) and
across the lanes (weak: crowns are allowed), Tukey-reweighted. Along the track the wavelength starts long and is
shortened only where the locally averaged residual shows a systematic miss larger than TOL (a real vertical curve or
camber change), so LiDAR noise cannot make a flat section bumpy.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.ndimage import uniform_filter1d

from common import tangents_closed, circular_smooth
from fitspline import lam_for_wavelength

LANES = 17
FRAC = np.arange(-8, 9) / 8.0          # negative = right side (game convention: d positive left)
EDGE_INSET = 0.45                      # m inside the edge for the outermost sample
TOL = 0.015                            # m: systematic miss that justifies a shorter wavelength
LONG_WAVE, MIN_WAVE = 50.0, 8.0


def lane_offsets(wl, wr, inset=EDGE_INSET):
    """Lateral offsets (n, LANES) of the sampled lanes (left positive), pulled in by `inset` at the edges."""
    sl = np.maximum(wl - inset, 0.5) / np.maximum(wl, 1e-6)
    sr = np.maximum(wr - inset, 0.5) / np.maximum(wr, 1e-6)
    return np.where(FRAC >= 0, FRAC[None] * wl[:, None] * sl[:, None], FRAC[None] * wr[:, None] * sr[:, None])


def sample_lanes(sampler, c, wl, wr, inset=EDGE_INSET):
    """Heights (n, LANES) at the lane offsets along the centreline normals. sampler(x, y) -> z (local frame)."""
    t, nv = tangents_closed(c)
    off = lane_offsets(wl, wr, inset)
    P = c[:, None, :] + nv[:, None, :] * off[..., None]
    return sampler(P[..., 0], P[..., 1]), off


def sample_beyond(sampler, c, w, side, e):
    """Heights (n, len(e)) along the outward normal of one side, at distances e beyond that side's edge
    (side +1 = left, -1 = right; e < 0 is inside the road)."""
    t, nv = tangents_closed(c)
    d = side * (w[:, None] + e[None, :])
    P = c[:, None, :] + nv[:, None, :] * d[..., None]
    return sampler(P[..., 0], P[..., 1])


def _d2_periodic(n):
    e = np.ones(n)
    D = sp.diags([e, -2 * e, e], [-1, 0, 1], shape=(n, n), format='lil')
    D[0, n - 1] = 1; D[n - 1, 0] = 1
    return D.tocsr()


def _d2_open(m):
    e = np.ones(m)
    return sp.diags([e[:-2], -2 * e[:-2], e[:-2]], [0, 1, 2], shape=(m - 2, m), format='csr')


def smooth2d(Z, W, wave, lat_lam=0.3):
    """Penalised fit of Z (n, m) with weights W: second differences along s (lam from per-station wavelength,
    periodic) and across lanes (lat_lam). Returns the fitted surface."""
    n, m = Z.shape
    Ds = _d2_periodic(n)
    lam_s = sp.diags(lam_for_wavelength(wave))
    Ps = Ds.T @ lam_s @ Ds                                  # (n, n)
    Df = _d2_open(m)
    Pf = lat_lam * (Df.T @ Df)                              # (m, m)
    A = sp.diags(W.ravel()) + sp.kron(Ps, sp.identity(m)) + sp.kron(sp.identity(n), Pf)
    b = (W * np.nan_to_num(Z)).ravel()
    return spsolve(A.tocsc(), b).reshape(n, m)


def fit_surface(Z, long_wave=LONG_WAVE, min_wave=MIN_WAVE, tol=TOL, scale=0.03, iters=5):
    """Robust adaptive 2-D fit. Returns (fit, weights, wavelength per station)."""
    n, m = Z.shape
    W0 = np.isfinite(Z).astype(float)
    W = W0.copy()
    wave = np.full(n, long_wave)
    for it in range(iters):
        for _ in range(3):                                  # Tukey reweighting at this wavelength
            F = smooth2d(Z, W, wave)
            r = np.where(W0 > 0, np.nan_to_num(Z) - F, 0.0)
            u = r / (4.685 * scale)
            W = W0 * np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0)
        # systematic miss: residual averaged over 7 stations and over the lanes, per side half
        miss = np.zeros(n, bool)
        for lanes in (slice(0, m // 2 + 1), slice(m // 2, m)):
            num = uniform_filter1d((r * W)[:, lanes].sum(1), 7, mode='wrap')
            den = uniform_filter1d(W[:, lanes].sum(1), 7, mode='wrap')
            miss |= np.abs(np.where(den > 1, num / np.maximum(den, 1e-9), 0)) > tol
        if not miss.any():
            break
        grow = uniform_filter1d(miss.astype(float), 21, mode='wrap') > 0
        if not (grow & (wave > min_wave)).any():
            break
        wave = np.where(grow, np.maximum(min_wave, wave * 0.6), wave)
        wave = np.exp(circular_smooth(np.log(wave)[:, None], 4)[:, 0])
    return F, W, wave


def long_fit(Z, wave=LONG_WAVE, scale=0.03, iters=3):
    """Robust fit at a fixed long wavelength (no adaptation)."""
    W0 = np.isfinite(Z).astype(float); W = W0.copy()
    w = np.full(Z.shape[0], float(wave))
    for _ in range(iters + 1):
        F = smooth2d(Z, W, w)
        u = np.where(W0 > 0, np.nan_to_num(Z) - F, 0.0) / (4.685 * scale)
        W = W0 * np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0)
    return F


def consensus(Za, Zb, tol=0.02, win=7, grow=5):
    """Merge two epochs of lane heights. Za is preferred; Zb is first aligned to it by a smooth along-track offset.
    Short-wave detail (relative to a long-wavelength fit of each epoch) that the two epochs do not share is not
    road shape (a resurfaced road does not dip 8 cm for 20 m): there the locally smoother epoch is used.
    Returns (Z, use_b mask, offset)."""
    from scipy.ndimage import binary_dilation
    d = np.nanmedian(Za - Zb, axis=1)
    offs = circular_smooth(np.nan_to_num(d, nan=np.nanmedian(d))[:, None], 200)[:, 0]
    Zb = Zb + offs[:, None]
    Fa, Fb = long_fit(Za), long_fit(Zb)
    ra = uniform_filter1d(np.nan_to_num(Za - Fa), win, axis=0, mode='wrap')
    rb = uniform_filter1d(np.nan_to_num(Zb - Fb), win, axis=0, mode='wrap')
    dis = np.abs(ra - rb) > tol
    dis = binary_dilation(dis, structure=np.ones((2 * grow + 1, 3), bool))
    use_b = dis & (np.abs(rb) < np.abs(ra)) & np.isfinite(Zb)
    use_b |= ~np.isfinite(Za) & np.isfinite(Zb)
    return np.where(use_b, Zb, Za), use_b, offs


def edge_heights(F, off, wl, wr):
    """Extrapolate the outermost fitted lanes to the true edges (off: sampled offsets, inset)."""
    zl = F[:, -1] + (F[:, -1] - F[:, -2]) / np.maximum(off[:, -1] - off[:, -2], 1e-6) * (wl - off[:, -1])
    zr = F[:, 0] + (F[:, 0] - F[:, 1]) / np.maximum(off[:, 1] - off[:, 0], 1e-6) * (wr + off[:, 0])
    return zl, zr
