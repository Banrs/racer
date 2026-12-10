"""Co-registration of the Sarthe orthophoto flights.

The BD ORTHO editions (2019, 2022, 2025) are independent productions (IGN quotes 0.15-0.25 m EMQ per edition): along
the lap one flight sits up to ~0.25 m to one side of another over hundreds of metres (both track edges move the same
way, so it is a shift of the image, not repainting). Unlike Spa's flights (co-registered to ~0.05 m), they must be
brought into one frame before they can verify each other.

Each flight gets a smooth plan shift field t_f(s) (2 components, per 1 m station of a reference line, wavelength
SHIFT_WAVE): the robust least-squares fit of r_i = o_i . t_f(s_i) to that flight's white-line residuals r_i (both edges;
o_i = the edge's outward normal) against the all-flight fit. A shift moves both edges the same way, so it is told apart
from a width change; on a straight only the across-track part is seen and the along-track part follows the
regularisation (it does not move a straight edge). The frame is the mean of the flights: sum_f t_f = 0.
Shifted samplers then read every flight in that common frame: sample_f(p) = flight_f(p + t_f(nearest station of p)).

    python sarthe_register.py [planform.npz]   -> SURVEY_DATA/sarthe/register.npz (adds to the fields already there)
"""
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from fitspline import lam_for_wavelength, _d2_periodic
from sarthe_sources import SDATA, ortho

SHIFT_WAVE = 250.0
FLIGHTS = ('2025', '2022', '2019')
REG = SDATA / 'register.npz'


def solve_shift(ref, P, o, r, w, lam, iters=5, scale=0.06, c=4.685):
    """2-D shift per station of ref from residuals r (along unit normals o) at points P. Robust (Tukey)."""
    n = len(ref)
    s = cKDTree(ref).query(P)[1]
    D = _d2_periodic(n)
    R = (D.T @ D) * lam
    Rb = sp.block_diag([R, R]).tocsc()
    wk = w.copy()
    for k in range(iters + 1):
        axx = np.bincount(s, wk * o[:, 0] * o[:, 0], n); axy = np.bincount(s, wk * o[:, 0] * o[:, 1], n)
        ayy = np.bincount(s, wk * o[:, 1] * o[:, 1], n)
        bx = np.bincount(s, wk * o[:, 0] * r, n); by = np.bincount(s, wk * o[:, 1] * r, n)
        A = sp.bmat([[sp.diags(axx), sp.diags(axy)], [sp.diags(axy), sp.diags(ayy)]]) + Rb + sp.identity(2 * n) * 1e-6
        t = spsolve(A.tocsc(), np.r_[bx, by]).reshape(2, n).T
        if k == iters:
            break
        u = (r - (o * t[s]).sum(1)) / (c * scale)
        wk = w * np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0)
    return t, wk


def estimate(src='planform.npz'):
    """Shift fields (increments on top of whatever register.npz the run used) from a planform's line residuals."""
    f = np.load(SDATA / src)
    ref = f['ref']
    lam = lam_for_wavelength(SHIFT_WAVE)
    prev = load()
    T = {}
    for fl in FLIGHTS:
        Ps, Os, Rs = [], [], []
        for tag in 'LR':
            base = f[f'Ein{tag}']; o = f[f'o{tag}']; z = f[f'z{tag}']
            v = f[f'{fl}_line{tag}']
            ok = np.isfinite(v)
            if f'skip{tag}' in f:
                ok &= ~f[f'skip{tag}']
            if f'drop_{fl}{tag}' in f:                 # 'changes': the paint moved since this flight, not the image
                ok &= ~f[f'drop_{fl}{tag}']
            Ps.append(base[ok] + o[ok] * v[ok, None]); Os.append(o[ok]); Rs.append((v - z)[ok])
        P = np.vstack(Ps); O = np.vstack(Os); r = np.concatenate(Rs)
        t, wk = solve_shift(ref, P, O, r, np.ones(len(r)), lam)
        T[fl] = t
        print(f'{fl}: {len(r)} line residuals, {np.mean(wk > 0) * 100:.0f} % kept; shift increment |t| p50 '
              f'{np.median(np.hypot(*t.T)):.3f} p95 {np.percentile(np.hypot(*t.T), 95):.3f} max {np.hypot(*t.T).max():.3f} m')
    mean = sum(T.values()) / len(T)
    out = {'ref': ref}
    for fl in FLIGHTS:
        inc = T[fl] - mean
        if prev is not None:
            old = prev[fl] if np.array_equal(prev['ref'].shape, ref.shape) else None
            if old is not None:
                # re-express the previous field on this ref (nearest station) and add the increment
                j = cKDTree(prev['ref']).query(ref)[1]
                inc = inc + prev[fl][j]
        out[fl] = inc
        h = np.hypot(*inc.T)
        print(f'{fl}: total shift |t| p50 {np.median(h):.3f} p95 {np.percentile(h, 95):.3f} max {h.max():.3f} m')
    np.savez(REG, **out)
    print('saved', REG)


def load():
    if not REG.exists():
        return None
    g = np.load(REG)
    return {k: g[k] for k in g.files}


def shifted_sampler(fr, flight, reg=None):
    """Sampler of a flight in the common frame (identity if no field yet)."""
    o = ortho(fr, flight)
    reg = load() if reg is None else reg
    if reg is None or flight not in reg:
        return o.sample
    tree = cKDTree(reg['ref']); t = reg[flight]

    def sample(x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        j = tree.query(np.column_stack([x.ravel(), y.ravel()]))[1]
        d = t[j]
        return o.sample(x + d[:, 0].reshape(x.shape), y + d[:, 1].reshape(y.shape))
    return sample


if __name__ == '__main__':
    estimate(sys.argv[1] if len(sys.argv) > 1 else 'planform.npz')
