"""Tensor-product cubic B-spline surfaces ("slabs") with exact derivatives.

A slab is a light rectangular net of control points. Break points carry physical
meaning (stations along the car, courses across it); a break point may be marked
as a crease, which makes the surface C0 along that iso-line and lets it kink.
"""

import numpy as np

DEGREE = 3


def knots(breaks, creases=()):
    """Clamped cubic knot vector on the given break points; creases get triple knots."""
    breaks = np.asarray(breaks, float)
    if np.any(np.diff(breaks) <= 0):
        raise ValueError("break points must increase")
    inner = []
    for value in breaks[1:-1]:
        sharp = any(abs(value - c) < 1e-12 for c in creases)
        inner.extend([value] * (DEGREE if sharp else 1))
    return np.r_[[breaks[0]] * (DEGREE + 1), inner, [breaks[-1]] * (DEGREE + 1)]


def _degree_basis(t, x, degree):
    """Dense Cox-de Boor basis of the given degree, shape (len(x), len(t) - degree - 1)."""
    spans = len(t) - 1
    # Half-open spans; the right end of the domain belongs to the last non-empty span.
    last = np.max(np.flatnonzero(np.diff(t) > 0))
    k = np.clip(np.searchsorted(t, x, side="right") - 1, 0, last)
    values = np.zeros((len(x), spans))
    values[np.arange(len(x)), k] = 1.0
    for q in range(1, degree + 1):
        n = spans - q
        a = t[q : q + n] - t[:n]
        b = t[q + 1 : q + 1 + n] - t[1 : 1 + n]
        with np.errstate(divide="ignore", invalid="ignore"):
            left = np.where(a > 0, (x[:, None] - t[None, :n]) / a, 0.0)
            right = np.where(b > 0, (t[None, q + 1 : q + 1 + n] - x[:, None]) / b, 0.0)
        values = left * values[:, :n] + right * values[:, 1 : n + 1]
    return values


def basis(t, x, derivative=0):
    """Dense matrix (len(x), n) of the cubic basis, or of its derivative, on knot vector t.

    Repeated interior knots are allowed: each derivative is the one-sided value inside
    the span that holds x.
    """
    t = np.asarray(t, float)
    x = np.clip(np.atleast_1d(np.asarray(x, float)), t[0], t[-1])
    if derivative > DEGREE:
        return np.zeros((len(x), len(t) - DEGREE - 1))
    values = _degree_basis(t, x, DEGREE - derivative)
    for q in range(DEGREE - derivative + 1, DEGREE + 1):
        n = len(t) - q - 1
        a = t[q : q + n] - t[:n]
        b = t[q + 1 : q + 1 + n] - t[1 : 1 + n]
        with np.errstate(divide="ignore", invalid="ignore"):
            values = q * (
                np.where(a > 0, values[:, :n] / a, 0.0)
                - np.where(b > 0, values[:, 1 : n + 1] / b, 0.0)
            )
    return values


def greville(t):
    """Parameter of each control point."""
    n = len(t) - DEGREE - 1
    return np.array([t[i + 1 : i + DEGREE + 1].mean() for i in range(n)])


class Slab:
    def __init__(self, name, u_breaks, v_breaks, u_creases=(), v_creases=()):
        self.name = name
        self.u_breaks = np.asarray(u_breaks, float)
        self.v_breaks = np.asarray(v_breaks, float)
        self.u_creases = tuple(u_creases)
        self.v_creases = tuple(v_creases)
        self.tu = knots(u_breaks, u_creases)
        self.tv = knots(v_breaks, v_creases)
        self.nu = len(self.tu) - DEGREE - 1
        self.nv = len(self.tv) - DEGREE - 1
        self.control = np.zeros((self.nu, self.nv, 3))
        self.marks = {}  # named parameter values, e.g. the v of a feature line

    @property
    def domain(self):
        return self.tu[0], self.tu[-1], self.tv[0], self.tv[-1]

    def clamp(self, u, v):
        return np.clip(u, self.tu[0], self.tu[-1]), np.clip(v, self.tv[0], self.tv[-1])

    # -- evaluation ---------------------------------------------------------------
    def grid(self, u, v, du=0, dv=0):
        """Evaluate on the tensor grid u x v: array (len(u), len(v), 3)."""
        bu = basis(self.tu, u, du)
        bv = basis(self.tv, v, dv)
        return np.einsum("ai,bj,ijc->abc", bu, bv, self.control)

    def at(self, u, v, du=0, dv=0):
        """Evaluate at paired parameters: array (N, 3)."""
        u, v = np.atleast_1d(u), np.atleast_1d(v)
        bu = basis(self.tu, u, du)
        bv = basis(self.tv, v, dv)
        return np.einsum("ki,kj,ijc->kc", bu, bv, self.control)

    def frame(self, u, v):
        """Position, unit normal and the two tangents at paired parameters."""
        p = self.at(u, v)
        su = self.at(u, v, 1, 0)
        sv = self.at(u, v, 0, 1)
        n = np.cross(su, sv)
        n /= np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))
        return p, n, su, sv

    def curvature(self, u, v):
        """Principal curvatures (k1 >= k2) and Gaussian/mean curvature at paired parameters."""
        su, sv = self.at(u, v, 1, 0), self.at(u, v, 0, 1)
        suu, suv, svv = self.at(u, v, 2, 0), self.at(u, v, 1, 1), self.at(u, v, 0, 2)
        n = np.cross(su, sv)
        n /= np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))
        E, F, G = (su * su).sum(1), (su * sv).sum(1), (sv * sv).sum(1)
        L, M, N = (suu * n).sum(1), (suv * n).sum(1), (svv * n).sum(1)
        den = np.maximum(1e-18, E * G - F * F)
        K = (L * N - M * M) / den
        H = (E * N - 2 * F * M + G * L) / (2 * den)
        root = np.sqrt(np.maximum(0.0, H * H - K))
        return H + root, H - root, K, H

    # -- rows for the fitting system ----------------------------------------------
    def rows(self, u, v, du=0, dv=0):
        """Dense rows (N, nu*nv) mapping the flattened control net to S^(du,dv)(u, v)."""
        u, v = np.atleast_1d(u), np.atleast_1d(v)
        bu = basis(self.tu, u, du)
        bv = basis(self.tv, v, dv)
        return np.einsum("ki,kj->kij", bu, bv).reshape(len(u), self.nu * self.nv)

    def mirrored(self):
        """Copy reflected through the vehicle centre plane (y -> -y)."""
        other = Slab(self.name, self.u_breaks, self.v_breaks, self.u_creases, self.v_creases)
        other.control = self.control * [1.0, -1.0, 1.0]
        other.marks = dict(self.marks)
        return other

    # -- storage ------------------------------------------------------------------
    def to_dict(self):
        return {
            "uBreaks": self.u_breaks.round(6).tolist(),
            "vBreaks": self.v_breaks.round(6).tolist(),
            "uCreases": list(self.u_creases),
            "vCreases": list(self.v_creases),
            "marks": self.marks,
            "controlMetres": self.control.round(6).tolist(),
        }

    @classmethod
    def from_dict(cls, name, data):
        slab = cls(name, data["uBreaks"], data["vBreaks"], data["uCreases"], data["vCreases"])
        control = np.asarray(data["controlMetres"], float)
        if control.shape != slab.control.shape:
            raise ValueError(f"{name}: stored control net does not match its break points")
        slab.control = control
        slab.marks = dict(data.get("marks", {}))
        return slab
