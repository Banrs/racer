"""Robust smoothing splines on a closed lap.

A penalised least-squares (Whittaker) smoother is a discrete cubic smoothing spline: minimise
    sum w_i (y_i - z_i)^2 + sum lam_i (z_{i-1} - 2 z_i + z_{i+1})^2
over a periodic sequence z (1 m stations). Weights of zero leave a station unmeasured: the curve bridges it with the
least bending, so a gap is filled by the spline, never by whatever an image shows there. lam may vary along the lap
(stiff on straights, supple in tight corners). The effective cut-off wavelength is about 2*pi*lam**0.25 m.
Robust: iteratively reweighted with Tukey's biweight on the residuals, so isolated wrong measurements lose their say.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def _d2_periodic(n):
    i = np.arange(n)
    rows = np.r_[i, i, i]
    cols = np.r_[(i - 1) % n, i, (i + 1) % n]
    vals = np.r_[np.ones(n), -2 * np.ones(n), np.ones(n)]
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


def whittaker(y, w, lam, periodic=True):
    y = np.nan_to_num(np.asarray(y, float))
    n = len(y)
    w = np.asarray(w, float)
    lam = np.broadcast_to(np.asarray(lam, float), (n,))
    D = _d2_periodic(n) if periodic else sp.diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n))
    if not periodic:
        lam = lam[1:-1]
    A = sp.diags(w) + D.T @ sp.diags(lam) @ D
    return spsolve(A.tocsc(), w * y)


def robust_whittaker(y, w, lam, scale=None, iters=6, c=4.685, periodic=True):
    """Tukey-reweighted Whittaker smoothing. scale: residual scale (m); default from the MAD of the first fit."""
    w0 = np.asarray(w, float).copy()
    w0[~np.isfinite(y)] = 0
    wk = w0.copy()
    z = whittaker(y, wk, lam, periodic)
    for _ in range(iters):
        r = np.where(w0 > 0, y - z, 0)
        s = scale or max(1.4826 * np.median(np.abs(r[w0 > 0])), 1e-3)
        u = r / (c * s)
        wk = w0 * np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0)
        z = whittaker(y, wk, lam, periodic)
    return z, wk


def lam_for_wavelength(wl):
    """lam giving a cut-off wavelength of about wl metres (1 m stations)."""
    return (np.asarray(wl, float) / (2 * np.pi)) ** 4


def robust_whittaker_multi(Y, W, lam, scale=0.06, iters=6, c=4.685, periodic=True):
    """Whittaker smoothing of several observation layers at once (Y, W: (layers, n); NaN = no observation).
    Each observation gets its own Tukey weight, so one bad flight at a station does not spoil the others."""
    Y = np.asarray(Y, float); W0 = np.where(np.isfinite(Y), np.asarray(W, float), 0.0); Y = np.nan_to_num(Y)
    Wk = W0.copy()
    for k in range(iters + 1):
        ws = Wk.sum(0)
        ys = np.where(ws > 0, (Wk * Y).sum(0) / np.maximum(ws, 1e-12), 0.0)
        z = whittaker(ys, ws, lam, periodic)
        if k == iters:
            break
        u = (Y - z[None]) / (c * scale)
        Wk = W0 * np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0)
    return z, Wk
