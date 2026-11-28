"""A low-order master for a smooth panel: a cubic B-spline height (or breadth) field.

The master is fitted to the panel's own surface with outlier rejection, so lips, slots
and openings do not drag it. With knots some 15-20 cm apart it cannot follow waviness
at smaller scales: the difference between the panel and its master is that waviness.
"""

import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skin.bspline import basis, knots


class Field:
    """value(a, b) as a tensor-product cubic B-spline over a rectangle."""

    def __init__(self, a_range, b_range, a_step=0.12, b_step=0.09):
        self.ta = knots(np.linspace(*a_range, max(2, int(round((a_range[1] - a_range[0]) / a_step)) + 1)))
        self.tb = knots(np.linspace(*b_range, max(2, int(round((b_range[1] - b_range[0]) / b_step)) + 1)))
        self.na, self.nb = len(self.ta) - 4, len(self.tb) - 4
        self.c = np.zeros(self.na * self.nb)

    def rows(self, a, b, da=0, db=0):
        ba, bb = sparse.csr_matrix(basis(self.ta, a, da)), sparse.csr_matrix(basis(self.tb, b, db))
        # Row-wise Kronecker product: one row per sample.
        return sparse.vstack([sparse.kron(ba[i], bb[i]) for i in range(ba.shape[0])]).tocsr() if ba.shape[0] < 400 else _rowwise(ba, bb)

    def __call__(self, a, b, da=0, db=0):
        return self.rows(np.atleast_1d(a), np.atleast_1d(b), da, db) @ self.c

    def fit(self, a, b, value, fairness=2e-8, scales=(0.03, 0.02, 0.012, 0.008, 0.005, 0.004, 0.003), report=False):
        """Robust least squares with a bending penalty.

        Samples farther from the field than the current scale are ignored (Tukey weights);
        the scale tightens round by round, so features are shed gradually and the field
        settles on the smooth surface between them. Returns residuals and final weights.
        """
        A = self.rows(a, b)
        ga, gb = [np.linspace(t[0], t[-1], 3 * n) for t, n in ((self.ta, self.na), (self.tb, self.nb))]
        GA, GB = (x.ravel() for x in np.meshgrid(ga, gb, indexing="ij"))
        bend = sparse.vstack([self.rows(GA, GB, 2, 0), np.sqrt(2) * self.rows(GA, GB, 1, 1), self.rows(GA, GB, 0, 2)])
        penalty = fairness * len(a) / bend.shape[0] * (bend.T @ bend)
        w = np.ones(len(a))
        for scale in (None, *scales):
            if scale is not None:
                w = np.where(np.abs(r) < scale, (1 - (r / scale) ** 2) ** 2, 0.0)
            W = sparse.diags(w)
            lhs = (A.T @ W @ A + penalty + 1e-9 * sparse.identity(A.shape[1])).tocsc()
            self.c = spsolve(lhs, A.T @ (w * value))
            r = value - A @ self.c
            if report:
                kept = w > 0.2
                print(f"  scale {scale}: kept {kept.mean():.2f}, rms of kept {1000 * np.sqrt((r[kept] ** 2).mean()):.2f} mm")
        return r, w


def _rowwise(ba, bb):
    """Row-wise Kronecker product of two sparse matrices with the same number of rows."""
    ba, bb = ba.tocsr(), bb.tocsr()
    rows, cols, vals = [], [], []
    nb = bb.shape[1]
    for i in range(ba.shape[0]):
        ia, va = ba.indices[ba.indptr[i]:ba.indptr[i + 1]], ba.data[ba.indptr[i]:ba.indptr[i + 1]]
        ib, vb = bb.indices[bb.indptr[i]:bb.indptr[i + 1]], bb.data[bb.indptr[i]:bb.indptr[i + 1]]
        cols.append((ia[:, None] * nb + ib[None, :]).ravel())
        vals.append((va[:, None] * vb[None, :]).ravel())
        rows.append(np.full(len(ia) * len(ib), i))
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(ba.shape[0], ba.shape[1] * nb))
