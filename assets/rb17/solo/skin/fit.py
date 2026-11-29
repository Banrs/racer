"""Variational fitting of a slab: thin-plate fairness with point, plane and tangent constraints.

All terms are linear in the control net, so one sparse least-squares solve gives the
fairest surface that honours the constraints to their weights.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .bspline import DEGREE, basis

GAUSS3 = np.array([-0.7745966692, 0.0, 0.7745966692]) * 0.5 + 0.5
GAUSS3_W = np.array([5.0, 8.0, 5.0]) / 18.0


class Fit:
    def __init__(self, slab):
        self.slab = slab
        self.n = slab.nu * slab.nv
        self._blocks = []
        self._rhs = []

    # -- sparse evaluation rows -----------------------------------------------------
    def _rows(self, u, v, du=0, dv=0):
        s = self.slab
        u, v = np.atleast_1d(np.asarray(u, float)), np.atleast_1d(np.asarray(v, float))
        bu, bv = basis(s.tu, u, du), basis(s.tv, v, dv)
        iu = np.clip(np.searchsorted(s.tu, u, side="right") - 1, DEGREE, s.nu - 1) - DEGREE
        iv = np.clip(np.searchsorted(s.tv, v, side="right") - 1, DEGREE, s.nv - 1) - DEGREE
        k = np.arange(len(u))
        rows, cols, vals = [], [], []
        for a in range(DEGREE + 1):
            for b in range(DEGREE + 1):
                rows.append(k)
                cols.append((iu + a) * s.nv + iv + b)
                vals.append(bu[k, iu + a] * bv[k, iv + b])
        return sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(len(u), self.n),
        )

    def _add(self, scalar_rows, coefficients, rhs, weight):
        """scalar_rows (m, n) applied to each coordinate with per-row coefficients (m, 3)."""
        weight = np.broadcast_to(np.asarray(weight, float), (scalar_rows.shape[0],))
        scale = sparse.diags(weight)
        block = sparse.hstack(
            [scale @ sparse.diags(coefficients[:, c]) @ scalar_rows for c in range(3)]
        )
        # Interleave so the unknown order is (control point, coordinate).
        block = block.tocsc()[:, self._interleave()].tocsr()
        self._blocks.append(block)
        self._rhs.append(weight * rhs)

    def _interleave(self):
        index = np.arange(self.n)
        # Column q of the interleaved system comes from column (q % 3) * n + q // 3.
        return np.column_stack([index + c * self.n for c in range(3)]).ravel()

    # -- constraints ----------------------------------------------------------------
    def point(self, u, v, target, weight=1.0, du=0, dv=0):
        """S^(du,dv)(u, v) = target, coordinate by coordinate."""
        rows = self._rows(u, v, du, dv)
        target = np.broadcast_to(np.asarray(target, float), (rows.shape[0], 3))
        for c in range(3):
            unit = np.zeros((rows.shape[0], 3))
            unit[:, c] = 1.0
            self._add(rows, unit, target[:, c], weight)

    def plane(self, u, v, normal, anchor, weight=1.0, du=0, dv=0):
        """normal . (S^(du,dv)(u, v) - anchor) = 0."""
        rows = self._rows(u, v, du, dv)
        normal = np.broadcast_to(np.asarray(normal, float), (rows.shape[0], 3))
        anchor = np.broadcast_to(np.asarray(anchor, float), (rows.shape[0], 3))
        self._add(rows, normal, (normal * anchor).sum(1), weight)

    def coordinate(self, u, v, axis, value, weight=1.0, du=0, dv=0):
        """One coordinate of S^(du,dv)(u, v) equals value."""
        rows = self._rows(u, v, du, dv)
        unit = np.zeros((rows.shape[0], 3))
        unit[:, axis] = 1.0
        self._add(rows, unit, np.broadcast_to(np.asarray(value, float), (rows.shape[0],)), weight)

    def rows(self, u, v, du=0, dv=0):
        """Sparse evaluation rows, for building custom linear constraints."""
        return self._rows(u, v, du, dv)

    def linear(self, rows, target=0.0, weight=1.0):
        """rows . control = target for each coordinate (rows is a sparse (m, n) combination)."""
        target = np.broadcast_to(np.asarray(target, float), (rows.shape[0], 3))
        for c in range(3):
            unit = np.zeros((rows.shape[0], 3))
            unit[:, c] = 1.0
            self._add(rows, unit, target[:, c], weight)

    def smooth_across(self, u, v, axis, weight=1.0, epsilon=1e-7, order=1):
        """Make the cross derivative of the given order continuous over an iso-line.

        Orders 1 and 2 together undo a crease locally: the surface there is as smooth
        as an ordinary cubic knot line.
        """
        u, v = np.atleast_1d(np.asarray(u, float)), np.atleast_1d(np.asarray(v, float))
        d = (order, 0) if axis == 0 else (0, order)
        lo = (u - epsilon, v) if axis == 0 else (u, v - epsilon)
        self.linear(self._rows(*lo, *d) - self._rows(u, v, *d), 0.0, weight)

    def toward(self, points, normals, weight=1.0, reach=0.05, grid=(220, 160), agreement=0.3, flip=False):
        """Point-to-plane pull toward curated target points (with their normals).

        Each target claims the nearest point of the present surface whose normal agrees.
        Returns the signed gaps (metres) of the targets that were used.
        """
        from scipy.spatial import cKDTree

        slab = self.slab
        u0, u1, v0, v1 = slab.domain
        U, V = (a.ravel() for a in np.meshgrid(np.linspace(u0, u1, grid[0]), np.linspace(v0, v1, grid[1]), indexing="ij"))
        p, n, _, _ = slab.frame(U, V)
        if flip:
            n = -n
        distance, index = cKDTree(p).query(points, distance_upper_bound=reach)
        ok = np.isfinite(distance)
        index = np.where(ok, index, 0)
        ok &= (n[index] * normals).sum(1) > agreement
        if ok.any():
            self.plane(U[index[ok]], V[index[ok]], normals[ok], points[ok], weight)
        return ((p[index[ok]] - points[ok]) * normals[ok]).sum(1)

    def control(self, i, j, target, weight=1.0):
        """Pin control points directly."""
        i, j = np.atleast_1d(i), np.atleast_1d(j)
        rows = sparse.csr_matrix(
            (np.ones(len(i)), (np.arange(len(i)), i * self.slab.nv + j)), shape=(len(i), self.n)
        )
        target = np.broadcast_to(np.asarray(target, float), (len(i), 3))
        for c in range(3):
            unit = np.zeros((len(i), 3))
            unit[:, c] = 1.0
            self._add(rows, unit, target[:, c], weight)

    def stay(self, weight):
        """Keep every control point near its present position (damping between iterations)."""
        i, j = np.divmod(np.arange(self.n), self.slab.nv)
        self.control(i, j, self.slab.control.reshape(-1, 3), weight)

    def _quadrature(self):
        s = self.slab
        us, ws_u = [], []
        for a, b in zip(s.u_breaks[:-1], s.u_breaks[1:]):
            us.extend(a + (b - a) * GAUSS3)
            ws_u.extend((b - a) * GAUSS3_W)
        vs, ws_v = [], []
        for a, b in zip(s.v_breaks[:-1], s.v_breaks[1:]):
            vs.extend(a + (b - a) * GAUSS3)
            ws_v.extend((b - a) * GAUSS3_W)
        U, V = np.meshgrid(us, vs, indexing="ij")
        W = np.outer(ws_u, ws_v)
        return U.ravel(), V.ravel(), W.ravel()

    def fair(self, weight=1.0, u_weight=1.0, v_weight=1.0, twist=1.0, mask=None):
        """Thin-plate energy: integral of |S_uu|^2 + 2|S_uv|^2 + |S_vv|^2."""
        U, V, W = self._quadrature()
        if mask is not None:
            W = W * mask(U, V)
        root = np.sqrt(weight * W)
        zero = np.zeros(3)
        for (du, dv), scale in (((2, 0), u_weight), ((0, 2), v_weight), ((1, 1), np.sqrt(2) * twist)):
            self.point(U, V, zero, root * scale, du, dv)

    def taut(self, weight=1.0):
        """Membrane energy: integral of |S_u|^2 + |S_v|^2. Keeps the net from wandering."""
        U, V, W = self._quadrature()
        root = np.sqrt(weight * W)
        for du, dv in ((1, 0), (0, 1)):
            self.point(U, V, np.zeros(3), root, du, dv)

    # -- solution -------------------------------------------------------------------
    def solve(self):
        A = sparse.vstack(self._blocks).tocsr()
        b = np.concatenate(self._rhs)
        normal = (A.T @ A).tocsc()
        normal = normal + sparse.identity(normal.shape[0], format="csc") * 1e-12
        x = spsolve(normal, A.T @ b)
        residual = A @ x - b
        self.slab.control = x.reshape(self.slab.nu, self.slab.nv, 3)
        return float(np.sqrt((residual**2).mean()))


def loft(slab, u_stations, sections_v, sections_xyz, fair=1e-6, weight=1.0):
    """Initialise a slab through station sections: sections_xyz[i] sampled at sections_v[i]."""
    fit = Fit(slab)
    for u, vs, pts in zip(u_stations, sections_v, sections_xyz):
        fit.point(np.full(len(vs), u), vs, pts, weight)
    fit.fair(fair)
    return fit.solve()
