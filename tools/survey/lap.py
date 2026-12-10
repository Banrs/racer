"""The game lap: the surveyed centreline re-sampled from the control line, with exact edge offsets.

The planform's centreline (planform.npz) starts wherever the survey happened to start. The game needs station 0 on the
control line and n = round(L) uniformly spaced stations (track.js denseLayout). This re-samples the closed centreline
by a periodic cubic spline from the control line, recomputes the white-line offsets by ray hits along the new normals
(exact, from the measured edge polylines), and keeps the local survey frame; the game frame is this frame shifted so
the control-line point is the origin (x east, y north).
"""
import numpy as np
from scipy.interpolate import CubicSpline

import planform
from common import tangents_closed, closed_length


def periodic_spline(c):
    n = len(c)
    t = np.arange(n + 1, dtype=float)
    return CubicSpline(t, np.vstack([c, c[:1]]), bc_type='periodic')


def build(P, s0_index):
    """P: planform npz (centre, EL, ER). s0_index: control line as a fractional planform station index.
    Returns dict(centre (local frame), wl, wr, C0, s0_index, L, ds)."""
    c = P['centre']
    n = len(c)
    sp = periodic_spline(c)
    q = (s0_index + np.arange(n)) % n
    cn = sp(q)
    L = closed_length(cn)
    t, nv = tangents_closed(cn)
    wl = planform.ray_hits(cn, nv, P['EL'])
    wr = planform.ray_hits(cn, -nv, P['ER'])
    if np.isnan(wl).any() or np.isnan(wr).any():
        raise RuntimeError('edge ray missed at %d stations' % (np.isnan(wl).sum() + np.isnan(wr).sum()))
    return dict(centre=cn, wl=wl, wr=wr, C0=cn[0].copy(), s0_index=float(s0_index), L=L, ds=L / n,
                plan_index=q)


def plan_to_lap(s_plan, s0_index, n):
    """Planform station -> lap station (both in samples; the spacing is the same)."""
    return (np.asarray(s_plan, float) - s0_index) % n
