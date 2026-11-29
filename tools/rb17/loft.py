"""A height field lofted through rails: the forebody's upper skin.

The skin is h(s, w). A handful of rails run along the car; each is a plan line w_k(s) and a height h_k(s), both
uniform cubic B-splines of s with few coefficients (so nothing shorter than a couple of knot spans can wobble
along the car). At any station the section across the car is the C2 cubic spline through the rails' points,
flat at the centre line (symmetry) and natural at the outer end. Rails follow the car's own lines (shut-line,
bay rims, the fender's shoulder and lip), so a feature that runs along the car stays crisp and consistent.

The height is linear in the rail heights, so fitting them to data is one linear least-squares solve.
"""

import numpy as np

S0, DS, NS = -2.66, 0.10, 24          # B-spline along s: coefficient i sits at S0 + (i - 1) DS; spans to -0.56

# Plan lines of the rails, right-hand side, as (s, w) control points. Between rails with a formula the position
# follows from its neighbours.
RAIL_PLAN = {
    "centre": [(-2.66, 0.0), (-0.56, 0.0)],
    # nose-panel shut-line (photos 001, 002, 005), run on forward of its front corner and aft along the cowl
    "shut": [(-2.66, 0.104), (-2.45, 0.108), (-2.34, 0.113), (-2.29, 0.119), (-2.19, 0.134), (-2.03, 0.155), (-1.88, 0.180),
             (-1.72, 0.210), (-1.57, 0.246), (-1.42, 0.290), (-1.30, 0.318), (-1.15, 0.350), (-1.00, 0.384), (-0.88, 0.412),
             (-0.56, 0.47)],
    # inboard rim of the suspension bay, run on forward and aft
    "bayIn": [(-2.66, 0.215), (-2.40, 0.222), (-2.20, 0.230), (-2.05, 0.240), (-1.95, 0.246), (-1.85, 0.258), (-1.75, 0.272),
              (-1.65, 0.290), (-1.55, 0.310), (-1.45, 0.334), (-1.35, 0.363), (-1.25, 0.398), (-1.15, 0.435), (-1.05, 0.462),
              (-0.95, 0.480), (-0.85, 0.495), (-0.56, 0.53)],
    # outboard rim of the bay (the foot of the fender's inner wall), then the trough beside the cockpit
    "bayOut": [(-2.66, 0.500), (-2.30, 0.515), (-2.10, 0.528), (-1.95, 0.542), (-1.85, 0.558), (-1.75, 0.571), (-1.65, 0.579),
               (-1.55, 0.586), (-1.45, 0.590), (-1.35, 0.591), (-1.25, 0.584), (-1.18, 0.568), (-1.10, 0.555), (-1.00, 0.562),
               (-0.90, 0.590), (-0.80, 0.615), (-0.56, 0.66)],
    # middle of the fender's cap; aft of -1.35 the cap's lip runs along it
    "cap": [(-2.66, 0.760), (-2.20, 0.780), (-2.00, 0.800), (-1.80, 0.815), (-1.60, 0.820), (-1.45, 0.820), (-1.35, 0.818),
            (-1.30, 0.815), (-1.20, 0.817), (-1.10, 0.829), (-1.00, 0.849), (-0.90, 0.865), (-0.56, 0.90)],
    # the lip along the cap's outboard side as far as it goes, then on aft
    "lip": [(-2.66, 0.830), (-2.30, 0.840), (-2.10, 0.860), (-1.96, 0.885), (-1.90, 0.900), (-1.80, 0.930), (-1.70, 0.945),
            (-1.63, 0.951), (-1.55, 0.951), (-1.50, 0.948), (-1.40, 0.944), (-1.20, 0.935), (-1.00, 0.925), (-0.56, 0.92)],
    "edge": [(-2.66, 0.980), (-2.10, 0.985), (-1.90, 0.995), (-1.60, 1.005), (-1.10, 0.987), (-0.56, 0.975)],
}
# Order across the car, and how the derived rails follow their neighbours.
RAIL_ORDER = ["centre", "shut", "bayIn", "bayMid", "bayOut", "wall", "shoulder", "cap", "lip", "edge", "beyond"]
DERIVED = {
    "bayMid": lambda r: 0.5 * (r["bayIn"] + r["bayOut"]),
    "wall": lambda r: r["bayOut"] + 0.045,
    "shoulder": lambda r: r["bayOut"] + 0.112,
    "beyond": lambda r: r["edge"] + 0.075,
}
K = len(RAIL_ORDER)


def basis(x, x0=S0, dx=DS, n=NS):
    """Rows of the uniform cubic B-spline basis: (first index, four weights)."""
    f = np.clip((np.asarray(x, float) - x0) / dx, 0.0, n - 3 - 1e-9)
    i = np.floor(f).astype(int)
    t = f - i
    w = np.stack([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3], axis=-1) / 6.0
    return i, w


def spline_eval(coef, s):
    i, w = basis(s)
    out = np.zeros(np.shape(s))
    for a in range(4):
        out = out + w[..., a] * coef[i + a]
    return out


def fit_1d(s, y, smooth=1e-4):
    """Uniform B-spline coefficients through samples (s, y), lightly smoothed."""
    i, w = basis(s)
    a = np.zeros((len(s), NS))
    for k in range(4):
        a[np.arange(len(s)), i + k] += w[:, k]
    d2 = np.diff(np.eye(NS), 2, axis=0)
    return np.linalg.solve(a.T @ a + smooth * len(s) * (d2.T @ d2) + 1e-10 * np.eye(NS), a.T @ y)


def pchip(points, s):
    from scipy.interpolate import PchipInterpolator

    p = np.asarray(points, float)
    return PchipInterpolator(p[:, 0], p[:, 1], extrapolate=True)(s)


def plan_coefficients():
    """(K, NS) B-spline coefficients of the rails' plan lines."""
    s = np.linspace(S0, S0 + (NS - 3) * DS, 400)
    lines = {name: pchip(pts, s) for name, pts in RAIL_PLAN.items()}
    for name, rule in DERIVED.items():
        lines[name] = rule(lines)
    return np.stack([fit_1d(s, lines[name], 1e-5) for name in RAIL_ORDER])


def section_matrix(x):
    """For rail positions x (K,): Z with second derivatives M = Z @ y (clamped flat at x[0], natural at x[-1])."""
    k = len(x)
    h = np.diff(x)
    a = np.zeros((k, k))
    r = np.zeros((k, k))
    a[0, 0], a[0, 1] = 2 * h[0], h[0]
    r[0, 0], r[0, 1] = -6 / h[0], 6 / h[0]
    for i in range(1, k - 1):
        a[i, i - 1], a[i, i], a[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        r[i, i - 1], r[i, i], r[i, i + 1] = 6 / h[i - 1], -6 / h[i - 1] - 6 / h[i], 6 / h[i]
    a[k - 1, k - 1] = 1.0
    return np.linalg.solve(a, r)


class Loft:
    def __init__(self, plan=None, height=None):
        self.plan = plan_coefficients() if plan is None else np.asarray(plan, float)
        self.height = None if height is None else np.asarray(height, float)

    def rails(self, s):
        """Plan positions of the rails at stations s: (n, K)."""
        return np.stack([spline_eval(c, s) for c in self.plan], axis=-1)

    def weights(self, s, w):
        """Cardinal weights (n, K): h(s, w) = weights @ rail heights at s."""
        s = np.asarray(s, float).ravel()
        w = np.abs(np.asarray(w, float).ravel())
        out = np.zeros((len(s), K))
        uniq, inverse = np.unique(np.round(s, 6), return_inverse=True)
        xs = self.rails(uniq)
        for u in range(len(uniq)):
            x = xs[u]
            z = section_matrix(x)
            sel = np.flatnonzero(inverse == u)
            ww = w[sel]
            i = np.clip(np.searchsorted(x, ww, side="right") - 1, 0, K - 2)
            h = x[i + 1] - x[i]
            a = (x[i + 1] - ww) / h
            b = (ww - x[i]) / h
            c = (a ** 3 - a) * h * h / 6.0
            d = (b ** 3 - b) * h * h / 6.0
            beyond = ww > x[-1]
            rows = np.zeros((len(sel), K))
            rows[np.arange(len(sel)), i] += a
            rows[np.arange(len(sel)), i + 1] += b
            rows += c[:, None] * z[i] + d[:, None] * z[i + 1]
            if beyond.any():
                # straight on with the end slope
                hl = x[-1] - x[-2]
                slope = np.zeros(K)
                slope[-1], slope[-2] = 1 / hl, -1 / hl
                slope += hl / 6.0 * z[-2]          # natural end: M[-1] = 0
                end = np.zeros(K)
                end[-1] = 1.0
                rows[beyond] = end[None, :] + (ww[beyond] - x[-1])[:, None] * slope[None, :]
            out[sel] = rows
        return out

    def design(self, s, w):
        """Sparse design matrix (n, K * NS) of h(s, w) in the rail-height coefficients."""
        from scipy import sparse

        s = np.asarray(s, float).ravel()
        lw = self.weights(s, w)
        i, bw = basis(s)
        n = len(s)
        rows = np.repeat(np.arange(n), K * 4)
        cols = (np.arange(K)[None, :, None] * NS + (i[:, None, None] + np.arange(4)[None, None, :])).reshape(-1)
        vals = (lw[:, :, None] * bw[:, None, :]).reshape(-1)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n, K * NS))

    def fit(self, s, w, h, weight=None, lam=3e-3, lam3=0.0, prior=None, prior_weight=0.0):
        """Rail heights by penalised least squares. lam weighs each rail's bending along the car (second
        differences), lam3 the change of that bending (third differences: a rail then tends to a plain arch).
        Both may be given per rail."""
        a = self.design(s, w)
        wt = np.ones(len(h)) if weight is None else np.asarray(weight, float)
        aw = a.multiply(wt[:, None]).tocsr()
        ata = (a.T @ aw).toarray()
        atb = a.T @ (wt * h)
        d2 = np.diff(np.eye(NS), 2, axis=0) / DS ** 2
        d3 = np.diff(np.eye(NS), 3, axis=0) / DS ** 3
        l2 = np.broadcast_to(np.asarray(lam, float), (K,))
        l3 = np.broadcast_to(np.asarray(lam3, float), (K,))
        pen = np.kron(np.diag(l2), d2.T @ d2) * DS ** 4 + np.kron(np.diag(l3), d3.T @ d3) * DS ** 6
        m = ata + wt.sum() * pen + 1e-9 * np.eye(K * NS)
        if prior is not None and prior_weight > 0:
            m += prior_weight * np.eye(K * NS)
            atb = atb + prior_weight * np.asarray(prior, float).ravel()
        self.height = np.linalg.solve(m, atb).reshape(K, NS)
        return self

    def eval(self, s, w):
        shape = np.shape(s)
        s = np.asarray(s, float).ravel()
        w = np.asarray(w, float).ravel()
        lw = self.weights(s, w)
        y = np.stack([spline_eval(c, s) for c in self.height], axis=-1)
        return (lw * y).sum(axis=1).reshape(shape)

    def grid(self, s, w):
        """Heights on the grid s x w (fast path: one section solve per station)."""
        S, W = np.meshgrid(s, w, indexing="ij")
        return self.eval(S, W)
