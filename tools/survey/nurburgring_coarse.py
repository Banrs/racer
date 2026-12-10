"""Coarse track edges (+-1 m) for the Nürburgring from the 2025 LiDAR, tied to OSM (as spa_planform.coarse).

Evidence across the reference line (0.05 m steps, profiles averaged along the track over ALONG stations):
  asphalt   reflectance within ASPH_DB of the road's own median (|u| < 2 m around the reference, 15 stations) and a
            hard-surface pulse width;
  white     hard surface much brighter than the road (paint, kerbs);
  veg       wide pulse (grass, soil, leaves);
  no points (trees, walls, buildings, the far side of a barrier) counts as not asphalt.
edges.boundary_scores() turns the classes into per-offset boundary evidence and edges.viterbi_edge() links each side;
a robust smoothing spline (wavelength 10-30 m by curvature) gives the coarse edges. The reference is re-centred between
them but never more than OSM_TIE from the OSM lap (an untied reference wanders into pit lanes and link roads).
"""
import numpy as np

from common import tangents_closed, circular_smooth, resample_closed, curvature_closed
from edges import boundary_scores, viterbi_edge
from fitspline import robust_whittaker, lam_for_wavelength
from planform import tie_to

DMIN, DMAX = 1.0, 16.0
WMIN = 0.03           # supported sample: Gaussian-weighted points per 0.1 m cell (13 pts/m2 -> ~0.13)
OSM_TIE = 4.0
ALONG = 2.0
ASPH_DB = 1.6
WHITE_DB = 2.8
PW_HARD = 0.15
PW_VEG = 0.22


def cross_profiles(lp, ref, D=DMAX + 1, dd=0.05):
    """Reflectance and pulse-width profiles across ref (rows = stations, cols = offsets -D..D, + = left)."""
    t, nr = tangents_closed(ref)
    offs = np.arange(-D, D + dd / 2, dd)
    out = []
    for mos in (lp.refl, lp.pw):
        S = np.zeros((len(ref), len(offs)), np.float32); W = np.zeros_like(S)
        for a in range(0, len(ref), 300):
            b = min(len(ref), a + 300)
            P = ref[a:b, None, :] + nr[a:b, None, :] * offs[None, :, None]
            v, w = mos.value(P[..., 0], P[..., 1], weight=True)
            ok = np.isfinite(v)
            S[a:b] = np.where(ok, v * w, 0); W[a:b] = np.where(ok, w, 0)
        S = circular_smooth(S, ALONG); W = circular_smooth(W, ALONG)
        out.append(np.where(W > WMIN, S / np.maximum(W, 1e-9), np.nan))
    return offs, out[0], out[1]


def classify(offs, R, Wd, core=2.0, along=15):
    from scipy.ndimage import uniform_filter1d
    mid = np.abs(offs) <= core
    with np.errstate(all='ignore'):
        rref = np.nanmedian(R[:, mid], axis=1); wref = np.nanmedian(Wd[:, mid], axis=1)
    rref = uniform_filter1d(np.nan_to_num(rref, nan=np.nanmedian(rref)), along, mode='wrap')
    wref = uniform_filter1d(np.nan_to_num(wref, nan=np.nanmedian(wref)), along, mode='wrap')
    dr = R - rref[:, None]; dw = Wd - wref[:, None]
    have = np.isfinite(R) & np.isfinite(Wd)
    hard = have & (dw < PW_HARD)
    asphalt = hard & (np.abs(dr) < ASPH_DB)
    white = hard & (dr > WHITE_DB)
    veg = have & (dw > PW_VEG)
    z = np.zeros_like(R, dtype=np.float32)
    return dict(asphalt=asphalt.astype(np.float32), white=white.astype(np.float32), veg=veg.astype(np.float32),
                red=z, yellow=z, green=z, have=have, rref=rref, wref=wref)


def evidence(lp, ref):
    offs, R, Wd = cross_profiles(lp, ref)
    cls = classify(offs, R, Wd)
    return offs, cls, [boundary_scores(offs, cls, s) for s in (0, 1)]


def fit_coarse(ref, dl, dr, wl, wr):
    k = curvature_closed(circular_smooth(ref, 3))
    wave = np.where(np.abs(k) > 1 / 60, 10.0, np.where(np.abs(k) > 1 / 150, 18.0, 30.0))
    lam = lam_for_wavelength(circular_smooth(wave, 8))
    return [robust_whittaker(d, w, lam, scale=0.12)[0] for d, w in ((dl, wl), (dr, wr))]


def coarse(lp, osm, passes=3, log=print):
    """lp: nurburgring_fine.LidarProfiles. osm: smoothed OSM lap (1 m). Returns ref, EL, ER and the last pass's
    per-side raw Viterbi offsets / evidence (for review)."""
    ref = osm.copy()
    for it in range(passes):
        t, nr = tangents_closed(ref)
        offs, cls, sc = evidence(lp, ref)
        D, W, EV = [], [], []
        for side in (0, 1):
            d, ev = viterbi_edge(offs, sc[side], side, dmin=DMIN, dmax=DMAX)
            D.append(d); EV.append(ev)
            W.append(np.where(ev > 0.45, 1.0, np.where(ev > 0.2, 0.3, 0.0)))
        zl, zr = fit_coarse(ref, D[0], D[1], W[0], W[1])
        mid = (zl + zr) / 2
        log(f'coarse pass {it}: |mid| p95 {np.percentile(np.abs(mid), 95):.2f} max {np.abs(mid).max():.2f}  width median '
            f'{np.median(zl - zr):.2f} min {np.min(zl - zr):.2f} max {np.max(zl - zr):.2f}  confident L {np.mean(W[0] > 0.5):.2f} '
            f'R {np.mean(W[1] > 0.5):.2f}')
        if it < passes - 1:
            ref, _ = resample_closed(tie_to(osm, ref + nr * mid[:, None], OSM_TIE), 1.0)
    t, nr = tangents_closed(ref)
    return ref, ref + nr * zl[:, None], ref + nr * zr[:, None], dict(dl=D[0], dr=D[1], evl=EV[0], evr=EV[1], zl=zl, zr=zr)
