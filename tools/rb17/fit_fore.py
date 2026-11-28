"""Fit the forebody's smooth surfaces to the R57 reference car and write them as B-spline data for the generator.

usage (venv python with bpy):
    python tools/rb17/fit_fore.py [--lam 2e-4] [--no-write]

Reads out/scan/top_fore.npz and out/scan/curves_fore.json (tools/rb17/extract.py) and writes
src/world/cars/rb17/fitdata.js plus check images in out/fit/.

  deck    upper skin height h(s, w), a uniform bicubic B-spline field, mirror-symmetric, smoothed
  gap     the edge of the fender crown's upper layer and the drop g(s, w) of the shelf beneath it
  skirt   the roll and outer wall hanging from the deck's edge, a B-spline surface P(t, p):
          t along the plan silhouette from the nose tip aft, p from the deck edge down to the lower edge
  curves  suspension bay, lamp, louvres

R57 is lumpy at short wavelengths; the smoothing weight is what removes that, so check the zebra
renders after changing it.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import scan  # noqa: E402

SCAN = HERE / "out" / "scan"
OUT = HERE / "out" / "fit"
TARGET = ROOT / "src" / "world" / "cars" / "rb17" / "fitdata.js"
SKIN = r"Primary coachwork|flush formed headlamp cover"

# Rough edge of the crown's upper layer, read off the sections; refined against the map below.
GAP_EDGE_ROUGH = [
    (-2.02, 0.865), (-1.96, 0.885), (-1.90, 0.900), (-1.80, 0.930), (-1.70, 0.945), (-1.63, 0.951), (-1.55, 0.951),
    (-1.50, 0.948), (-1.47, 0.941), (-1.43, 0.909), (-1.39, 0.857), (-1.35, 0.825), (-1.31, 0.815), (-1.23, 0.817),
    (-1.15, 0.823), (-1.07, 0.835), (-1.03, 0.843), (-0.97, 0.855),
]
GAP_S = (-1.960, -1.00)   # the lip starts a little behind the lamp pod's outer tip (-1.997)
TAIL_S = -0.86    # a little aft of the forebody's cut at s = -0.88


# ---- Uniform cubic B-spline fields -----------------------------------------------------------------

def basis(x, x0, dx, n):
    """Rows of the uniform cubic B-spline basis: coefficient k sits at x0 + (k - 1) dx. Returns (index, weights)."""
    f = np.clip((np.asarray(x, float) - x0) / dx, 0.0, n - 3 - 1e-9)
    i = np.floor(f).astype(int)
    t = f - i
    w = np.stack([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3], axis=-1) / 6.0
    return i, w


def eval_field(coef, x0, dx, y0, dy, x, y):
    nx, ny = coef.shape
    ix, wx = basis(x, x0, dx, nx)
    iy, wy = basis(y, y0, dy, ny)
    out = np.zeros(np.shape(x))
    for a in range(4):
        for b in range(4):
            out += wx[..., a] * wy[..., b] * coef[ix + a, iy + b]
    return out


def difference(n, order):
    d = np.eye(n)
    for _ in range(order):
        d = d[1:] - d[:-1]
    return d


def fit_field(x, y, z, x0, dx, nx, y0, dy, ny, lam, symmetric=False, weights=None):
    """Penalised least squares. symmetric: mirror the unknowns about the middle of the y range."""
    ix, wx = basis(x, x0, dx, nx)
    iy, wy = basis(y, y0, dy, ny)
    half = (ny + 1) // 2 if symmetric else ny
    fold = (lambda j: np.minimum(j, ny - 1 - j)) if symmetric else (lambda j: j)
    m = nx * half
    ata = np.zeros((m, m))
    atz = np.zeros(m)
    wgt = np.ones(len(z)) if weights is None else weights
    cols = np.empty((len(z), 16), int)
    vals = np.empty((len(z), 16))
    k = 0
    for a in range(4):
        for b in range(4):
            cols[:, k] = (ix + a) * half + fold(iy + b)
            vals[:, k] = wx[:, a] * wy[:, b]
            k += 1
    for a in range(16):
        np.add.at(atz, cols[:, a], vals[:, a] * z * wgt)
        for b in range(16):
            np.add.at(ata, (cols[:, a], cols[:, b]), vals[:, a] * vals[:, b] * wgt)
    # Thin-plate style penalty on the full coefficient grid, folded onto the unknowns.
    unfold = np.zeros((nx * ny, m))
    for i in range(nx):
        for j in range(ny):
            unfold[i * ny + j, i * half + fold(j)] = 1.0
    d2x = np.kron(difference(nx, 2), np.eye(ny))
    d2y = np.kron(np.eye(nx), difference(ny, 2))
    dxy = np.kron(difference(nx, 1), difference(ny, 1))
    pen = (d2x.T @ d2x) / dx ** 4 + (d2y.T @ d2y) / dy ** 4 + 2 * (dxy.T @ dxy) / (dx * dy) ** 2
    pen = unfold.T @ pen @ unfold
    scale = len(z) * dx ** 2 * dy ** 2
    coef = np.linalg.solve(ata + lam * scale * pen + 1e-9 * np.eye(m), atz)
    full = (unfold @ coef).reshape(nx, ny)
    return full


# ---- Curves ----------------------------------------------------------------------------------------

def arc_param(points):
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def smooth_curve(points, spacing, strength):
    """Arc-length resample then penalised smoothing of each coordinate (keeps the ends)."""
    p = np.asarray(points, float)
    arc = arc_param(p)
    n = max(8, int(round(arc[-1] / spacing)) + 1)
    t = np.linspace(0, arc[-1], n)
    q = np.stack([np.interp(t, arc, p[:, i]) for i in range(p.shape[1])], axis=1)
    d2 = difference(n, 2)
    a = np.eye(n) + strength * (d2.T @ d2)
    a[0] = 0; a[0, 0] = 1
    a[-1] = 0; a[-1, -1] = 1
    return np.linalg.solve(a, q)


def polyline_at(points, arc, t):
    return np.stack([np.interp(t, arc, points[:, i]) for i in range(points.shape[1])], axis=-1)


# ---- Deck ------------------------------------------------------------------------------------------

DECK = dict(s0=-2.66, ds=0.04, ns=55, w0=-1.08, dw=0.04, nw=57)  # s to -0.58, w to +-1.08


def distance_to_mask(mask, cells):
    """True within `cells` grid steps of a True cell."""
    from scipy.ndimage import binary_dilation

    return binary_dilation(mask, iterations=cells)


def gap_edge(m):
    """Refine the rough edge: per station, the sharpest step down going outboard near the rough curve."""
    s, w, d = m["s"], m["w"], m["depth_cw"]
    rough = np.array(GAP_EDGE_ROUGH)
    out = []
    for i in range(0, len(s), 4):
        if not (GAP_S[0] <= s[i] <= GAP_S[1]):
            continue
        centre = np.interp(s[i], rough[:, 0], rough[:, 1])
        j0, j1 = np.searchsorted(w, centre - 0.03), np.searchsorted(w, centre + 0.03)
        row = d[i, j0:j1]
        step = row[:-2] - row[2:]
        step = np.where(np.isnan(step), 0, step)
        j = int(np.argmax(step))
        if step[j] > 0.0025:
            out.append((s[i], w[j0 + j] + 0.002, step[j]))
        else:
            out.append((s[i], centre, 0.0))
    out = np.array(out)
    sm = smooth_curve(out[:, :2], 0.012, 6.0)
    return sm, out


def fit_deck(m, curves, edge, lam):
    s, w = m["s"], m["w"]
    names = [str(n) for n in m["names"]]
    import re

    skin_id = np.array([bool(re.search(SKIN, n)) for n in names] + [False])
    cover_id = np.array([("headlamp cover" in n) for n in names] + [False])
    owner = m["owner"]
    S, W = np.meshgrid(s, w, indexing="ij")
    top_is_skin = skin_id[owner]
    is_cover = cover_id[owner]
    h = np.where(is_cover, m["depth_all"], m["depth_cw"])
    upward = (m["normal_cw"][..., 2] > 0.45) | is_cover
    same = np.abs(m["depth_all"] - m["depth_cw"]) < 0.003
    valid = top_is_skin & upward & ~np.isnan(h) & (same | is_cover)
    # Keep clear of the rolled rims of openings and of anything that is not the upper layer.
    valid &= ~distance_to_mask(~valid & (S > -2.2) & (W > 0.15), 6)
    edge_w = np.interp(S, edge[:, 0], edge[:, 1])
    in_gap_range = (S > GAP_S[0]) & (S < GAP_S[1])
    lower = in_gap_range & (W > edge_w - 0.006)
    upper = valid & ~lower
    pick = np.zeros_like(upper)
    pick[::3, ::3] = True
    use = upper & pick
    x, y, z = S[use], W[use], h[use]
    coef = fit_field(np.concatenate([x, x]), np.concatenate([y, -y]), np.concatenate([z, z]),
                     DECK["s0"], DECK["ds"], DECK["ns"], DECK["w0"], DECK["dw"], DECK["nw"], lam, symmetric=True)
    model = eval_field(coef, DECK["s0"], DECK["ds"], DECK["w0"], DECK["dw"], S, W)
    res = np.where(upper, h - model, np.nan)
    v = res[upper] * 1000
    print(f"deck: {use.sum()} samples, residual rms {np.sqrt((v ** 2).mean()):.2f} mm, p95 {np.percentile(np.abs(v), 95):.2f} mm, "
          f"max {np.abs(v).max():.1f} mm")
    return coef, model, res, valid, lower


def fit_gap(m, model, valid, lower, edge):
    """Drop of the shelf below the (extrapolated) upper layer, outboard of the edge."""
    s, w = m["s"], m["w"]
    S, W = np.meshgrid(s, w, indexing="ij")
    h = m["depth_cw"]
    edge_w = np.interp(S, edge[:, 0], edge[:, 1])
    region = valid & lower & (W > edge_w + 0.006) & (m["normal_cw"][..., 2] > 0.45)
    pick = np.zeros_like(region)
    pick[::2, ::2] = True
    use = region & pick
    x, y, z = S[use], W[use], (model - h)[use]
    # Zero drop just outside both ends, so the shelf rises to meet the crown there.
    gs = np.concatenate([np.linspace(GAP_S[0] - 0.09, GAP_S[0], 10), np.linspace(GAP_S[1], GAP_S[1] + 0.09, 10)])
    gw = np.linspace(0.76, 1.04, 15)
    GS, GW = np.meshgrid(gs, gw, indexing="ij")
    x = np.concatenate([x, GS.ravel()]); y = np.concatenate([y, GW.ravel()]); z = np.concatenate([z, np.zeros(GS.size)])
    weight = np.concatenate([np.ones(use.sum()), np.full(GS.size, 30.0)])
    spec = dict(s0=-2.17, ds=0.03, ns=47, w0=0.73, dw=0.03, nw=14)
    coef = fit_field(x, y, z, spec["s0"], spec["ds"], spec["ns"], spec["w0"], spec["dw"], spec["nw"], 2e-5, weights=weight)
    fitted = eval_field(coef, spec["s0"], spec["ds"], spec["w0"], spec["dw"], S[use], W[use])
    v = (fitted - (model - h)[use]) * 1000
    print(f"gap: {use.sum()} samples, drop up to {(model - h)[use].max() * 1000:.1f} mm, residual rms {np.sqrt((v ** 2).mean()):.2f} mm")
    return coef, spec


# ---- Skirt -----------------------------------------------------------------------------------------
# Two B-spline surfaces sharing a row: the skirt proper (deck edge, roll, outer wall down to the lowest
# outward-facing point) and, ahead of the wheel opening, the return (the lip turning under and running inboard).

SKIRT = dict(stations=170, roll_rows=15, wall_rows=23, nt=52, np=16, return_rows=9, return_np=6)


def inset(t_len):
    """Distance of the skirt's start inside the plan silhouette, by arc length from the nose tip (metres)."""
    # The lamp cover reaches to 18 mm from the silhouette along the brow; the skirt starts outside it.
    return np.interp(t_len, [0.0, 0.95, 1.15, 3.2], [0.014, 0.015, 0.026, 0.026])


def return_length(t_len):
    """Length of the under-lip return, by arc length from the nose tip. Behind the leg there is none to see."""
    return np.interp(t_len, [0.0, 0.6, 0.9, 1.10, 1.25, 3.2], [0.030, 0.030, 0.065, 0.065, 0.020, 0.020])


def split_point(pts):
    """Arc length at which the profile (reach, height) has turned to within 18 degrees of straight down."""
    arc = arc_param(pts)
    k = 3
    for i in range(k, len(pts) - k):
        d = pts[i + k] - pts[i - k]
        if np.degrees(np.arctan2(-d[1], d[0])) > 72.0:
            return float(arc[i])
    return float(arc[-1] * 0.6)


def skirt_profiles(r57, sil, debug):
    """Per station: the skirt polyline and the return polyline, in car coordinates, plus the wall's real lower edge."""
    import bpy  # noqa: F401
    from mathutils import Vector
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d

    bvh, ids = r57.bvh(SKIN)
    arc = arc_param(sil)
    total = arc[-1]
    stations = np.linspace(0, total, SKIRT["stations"])
    base = polyline_at(sil, arc, stations)
    ahead = polyline_at(sil, arc, np.clip(stations + 0.004, 0, total))
    behind = polyline_at(sil, arc, np.clip(stations - 0.004, 0, total))
    tangent = ahead - behind
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    normal[0] = (-1.0, 0.0)
    if (normal[len(normal) // 2] @ np.array([0.0, 1.0])) < 0:
        normal = -normal
    rho = inset(stations)
    want = return_length(stations)
    up = Vector((0, 0, 1))
    raw = []
    step = 0.003
    for i in range(len(stations)):
        e = normal[i]
        o = base[i]
        to3 = lambda x, y: Vector((o[0] + e[0] * x, o[1] + e[1] * x, y))
        # From above.
        top = []
        for x in np.arange(-rho[i] - 0.02, 0.0061, step):
            hit = bvh.ray_cast(to3(x, 2.0), -up)
            if hit[0] is None:
                continue
            n = hit[1] if hit[1].z > 0 else -hit[1]
            if n.z > 0.25:
                top.append((x, hit[0].z, n.z))
        top = np.array(top) if top else np.zeros((0, 3))
        # A ray that slips through the seam around the lamp cover lands in the pocket below: lift such points.
        for _ in range(2):
            for k in range(1, len(top) - 1):
                if top[k, 1] < min(top[k - 1, 1], top[k + 1, 1]) - 0.003:
                    top[k, 1] = 0.5 * (top[k - 1, 1] + top[k + 1, 1])
        if len(top) < 3 or top[0, 0] > -rho[i] + 0.004:
            raw.append(None)
            continue
        y_start = np.interp(-rho[i], top[:, 0], top[:, 1])
        tp = top[top[:, 0] >= -rho[i] - 1e-9]
        # Stop the top part where the surface gets steeper than about 50 degrees.
        cut = len(tp)
        for k in range(1, len(tp)):
            if (tp[k, 1] - tp[k - 1, 1]) / (tp[k, 0] - tp[k - 1, 0]) < -1.2 or tp[k, 2] < 0.6:
                cut = k
                break
        pts = [(-rho[i], y_start)] + [(a, b) for a, b, _ in tp[:cut] if a > -rho[i] + 1e-6]
        # From outside.
        ev = Vector((e[0], e[1], 0.0))
        last = pts[-1]
        misses = 0
        y = last[1] - step * 0.5
        while y > 0.03 and misses < 4:
            hit = bvh.ray_cast(to3(0.35, y), -ev)
            ok = False
            if hit[0] is not None:
                n = hit[1] if hit[1].dot(ev) > 0 else -hit[1]
                x = (hit[0].x - o[0]) * e[0] + (hit[0].y - o[1]) * e[1]
                if n.dot(ev) > 0.3 and -0.22 < x < 0.035 and abs(x - last[0]) < 0.02 + 0.02 * misses:
                    pts.append((x, y))
                    last = (x, y)
                    ok = True
            misses = 0 if ok else misses + 1
            y -= step
        s_here = o[0] + e[0] * last[0]
        # From below, ahead of the wheel opening: the lip turns under and runs back inboard.
        ret = [last]
        if s_here < -1.955:
            x = last[0] - step
            misses = 0
            run = 0.0
            while misses < 3 and run < want[i]:
                hit = bvh.ray_cast(to3(x, ret[-1][1] - 0.06), up)
                ok = False
                if hit[0] is not None:
                    n = hit[1] if hit[1].z < 0 else -hit[1]
                    if n.z < -0.2 and abs(hit[0].z - ret[-1][1]) < 0.0045 * (1 + misses):
                        run += float(np.hypot(x - ret[-1][0], hit[0].z - ret[-1][1]))
                        ret.append((x, hit[0].z))
                        ok = True
                misses = 0 if ok else misses + 1
                x -= step
        raw.append((np.array(pts), np.array(ret), o, e, s_here))

    # Where the wheel opening or the tail's rear edge cut the wall short, carry it on below the real edge: down to a
    # smooth rail a little under the lowest edge nearby, easing from the measured end tangent to a fixed gentle
    # tumblehome. The generator trims the real edge back in; the rail only keeps the fitted surface smooth.
    idx = [i for i, r in enumerate(raw) if r is not None]
    end_y = np.array([raw[i][0][-1, 1] for i in idx])
    rail = gaussian_filter1d(minimum_filter1d(end_y, 9, mode="nearest"), 2.5, mode="nearest") - 0.015
    skirt, back, ends = [None] * len(raw), [None] * len(raw), [None] * len(raw)
    edge = []
    for k, i in enumerate(idx):
        pts, ret, o, e, s_here = raw[i]
        ends[i] = pts[-1, 1]
        if s_here > -1.975:
            edge.append((s_here, pts[-1, 1]))
            if pts[-1, 1] > rail[k] + 0.004:
                tail = pts[pts[:, 1] < pts[-1, 1] + 0.03]
                tail = tail if len(tail) >= 3 else pts[-3:]
                lean = (tail[-1, 0] - tail[0, 0]) / min(-1e-4, tail[-1, 1] - tail[0, 1])   # + = inward going down
                lean = float(np.clip(lean, -0.9, 0.25))
                rest = 0.06
                ys = np.arange(pts[-1, 1] - step, rail[k] - 1e-9, -step)
                drop = pts[-1, 1] - ys
                ease = np.exp(-drop / 0.03)
                xs = pts[-1, 0] - (rest * drop + (lean - rest) * 0.03 * (1 - ease))
                pts = np.vstack([pts, np.stack([xs, ys], axis=1)])
            ret = pts[-1:]
        # Return of exactly the wanted length: what was traced, then straight on along its last direction.
        if len(ret) >= 3:
            d = ret[-1] - ret[-3]
        else:
            d = pts[-1] - pts[-3]
            d = np.array([-abs(d[1]) - 0.3 * abs(d[0]), d[1] * 0.3]) if s_here < -1.955 else d   # turn inboard under a lip
        d = d / (np.linalg.norm(d) or 1.0)
        got = arc_param(ret)[-1]
        if got < want[i]:
            ret = np.vstack([ret, ret[-1] + d * (want[i] - got)])
        else:
            a = arc_param(ret)
            ret = np.stack([np.interp(np.linspace(0, want[i], 12), a, ret[:, c]) for c in range(2)], axis=1)
        lift = lambda q: np.stack([o[0] + e[0] * q[:, 0], o[1] + e[1] * q[:, 0], q[:, 1]], axis=1)
        skirt[i], back[i] = (lift(pts), split_point(pts)), lift(ret)
        debug.append((stations[i], pts, ret))
    return stations, skirt, back, ends, np.array(edge)


def resample_profile(points, rows):
    arc = arc_param(points)
    return polyline_at(points, arc, np.linspace(0, 1, rows) * arc[-1])


def resample_skirt(points, split):
    """Roll rows evenly up to the split, wall rows beyond it, with the row spacing continuous across the split."""
    arc = arc_param(points)
    roll, wall = split, max(1e-4, arc[-1] - split)
    u = np.linspace(0, 1, SKIRT["wall_rows"])[1:]
    a = roll / (SKIRT["roll_rows"] - 1) * (SKIRT["wall_rows"] - 1) / wall     # wall spacing at its start, relative to even
    h = a * u + (1 - a) * u ** 2 if a <= 1.0 else 1 - (1 - u) ** min(a, 6.0)
    at = np.concatenate([np.linspace(0, roll, SKIRT["roll_rows"]), roll + wall * h])
    return polyline_at(points, arc, at)


def bspline_design(x, n):
    """Clamped uniform cubic B-spline design matrix on [0, 1] with n coefficients (cad.js uniformKnots)."""
    from scipy.interpolate import BSpline

    inner = n - 3
    knots = np.concatenate([[0] * 4, np.arange(1, inner) / inner, [1] * 4])
    return BSpline.design_matrix(np.clip(x, 0, 1), knots, 3).toarray()


def station_grid(profiles, rows, splits=None):
    """Resample every station to the same rows, bridge the missing ones, and take out single-station outliers."""
    from scipy.ndimage import median_filter

    profiles = list(profiles)
    for _ in range(2):
        idx = [i for i, p in enumerate(profiles) if p is not None]
        top = np.array([profiles[i][0, 2] for i in idx])
        length = np.array([arc_param(profiles[i])[-1] for i in idx])
        cut = np.array([splits[i] for i in idx]) if splits is not None else np.zeros(len(idx))
        def expected(a, k):
            """What the neighbours predict at k: midpoints across it and straight-line run-ons from either side."""
            n, guesses = len(a), []
            for d in (1, 2):
                if k - d >= 0 and k + d < n:
                    guesses.append(0.5 * (a[k - d] + a[k + d]))
            if k - 2 >= 0:
                guesses.append(2 * a[k - 1] - a[k - 2])
            if k + 2 < n:
                guesses.append(2 * a[k + 1] - a[k + 2])
            return np.median(guesses)

        for k, i in enumerate(idx):
            if (abs(top[k] - expected(top, k)) > 0.004 or abs(length[k] - expected(length, k)) > 0.07
                    or abs(cut[k] - expected(cut, k)) > 0.03):
                profiles[i] = None
    have = [i for i, p in enumerate(profiles) if p is not None]
    grid = np.zeros((len(profiles), rows, 3))
    if splits is not None:
        # The split itself wanders a little from station to station: smooth it along the car first.
        from scipy.ndimage import gaussian_filter1d

        cut = np.interp(np.arange(len(profiles)), have, [splits[i] for i in have])
        cut = gaussian_filter1d(cut, 2.0, mode="nearest")
    for i in have:
        grid[i] = resample_skirt(profiles[i], min(cut[i], arc_param(profiles[i])[-1] * 0.95)) if splits is not None else resample_profile(profiles[i], rows)
    for i in range(len(profiles)):
        if profiles[i] is None:
            lo = max([k for k in have if k < i], default=None)
            hi = min([k for k in have if k > i], default=None)
            if lo is None or hi is None:
                grid[i] = grid[hi if lo is None else lo]
            else:
                f = (i - lo) / (hi - lo)
                grid[i] = (1 - f) * grid[lo] + f * grid[hi]
    grid = median_filter(grid, size=(5, 1, 1), mode="nearest")
    return grid, have


def fit_net(grid, n_t, n_p, lam_t, lam_p):
    t = np.linspace(0, 1, grid.shape[0])
    p = np.linspace(0, 1, grid.shape[1])
    bt, bp = bspline_design(t, n_t), bspline_design(p, n_p)
    dt, dp = difference(n_t, 2), difference(n_p, 2)
    at = np.linalg.solve(bt.T @ bt + lam_t * (dt.T @ dt), bt.T)
    ap = np.linalg.solve(bp.T @ bp + lam_p * (dp.T @ dp), bp.T)
    net = np.einsum("ai,ijc,bj->abc", at, grid, ap)
    back = np.einsum("ia,abc,jb->ijc", bt, net, bp)
    return net, back


def fit_skirt(skirt, back, lam_t=0.08, lam_p=0.004):
    rows = SKIRT["roll_rows"] + SKIRT["wall_rows"] - 1
    grid, have = station_grid([s[0] if s is not None else None for s in skirt], rows, [s[1] if s is not None else 0.0 for s in skirt])
    net, fitted = fit_net(grid, SKIRT["nt"], SKIRT["np"], lam_t, lam_p)
    err = np.linalg.norm(fitted - grid, axis=2)[have] * 1000
    print(f"skirt: {len(have)}/{len(skirt)} stations, net {net.shape[:2]}, residual rms {np.sqrt((err ** 2).mean()):.2f} mm, max {err.max():.1f} mm")
    worst = np.argsort(-err.max(axis=1))[:6]
    print("  worst stations: " + ", ".join(f"#{have[k]} s={grid[have[k], 0, 0]:.2f} {err[k].max():.1f} mm" for k in worst))
    # Return: starts exactly on the skirt's last row.
    rgrid, rhave = station_grid([b if s is not None else None for b, s in zip(back, skirt)], SKIRT["return_rows"])
    rgrid += (fitted[:, -1] - rgrid[:, 0])[:, None, :]   # carry each return over to where the smoothed skirt ends
    rnet, rfit = fit_net(rgrid, SKIRT["nt"], SKIRT["return_np"], lam_t * 3, lam_p)
    rnet[:, 0] = net[:, -1]
    rerr = np.linalg.norm(rfit - rgrid, axis=2)[rhave] * 1000
    print(f"return: residual rms {np.sqrt((rerr ** 2).mean()):.2f} mm, max {rerr.max():.1f} mm")
    return net, rnet, grid


# ---- Output ----------------------------------------------------------------------------------------

def num(values, digits):
    return "[" + ",".join(f"{v:.{digits}f}".rstrip("0").rstrip(".") if abs(v) > 0.5 * 10 ** -digits else "0" for v in np.ravel(values)) + "]"


def write_js(deck, gap, gap_spec, edge, net, rnet, curves, wall_edge):
    half = deck[:, DECK["nw"] // 2:]
    lines = [
        "// Generated by tools/rb17/fit_fore.py from the R57 reference car: smooth B-spline surfaces and traced outlines.",
        "// Car frame [s aft, w right, h up], metres. Do not edit by hand; rerun the tool.",
        "const FIT = {",
        f"  deck: {{ s0: {DECK['s0']}, ds: {DECK['ds']}, ns: {DECK['ns']}, w0: 0, dw: {DECK['dw']}, nw: {half.shape[1]}, c: {num(half, 5)} }},",
        f"  gap: {{ s0: {gap_spec['s0']}, ds: {gap_spec['ds']}, ns: {gap_spec['ns']}, w0: {gap_spec['w0']}, dw: {gap_spec['dw']}, nw: {gap_spec['nw']}, "
        f"range: [{GAP_S[0]}, {GAP_S[1]}], c: {num(gap, 5)}, edge: {num(edge, 4)} }},",
        f"  skirt: {{ nt: {net.shape[0]}, np: {net.shape[1]}, rollRows: {SKIRT['roll_rows']}, wallRows: {SKIRT['wall_rows']}, c: {num(net, 5)} }},",
        f"  lipReturn: {{ nt: {rnet.shape[0]}, np: {rnet.shape[1]}, c: {num(rnet, 5)} }},",
        f"  bay: {num(curves['bay'], 4)},",
        f"  lamp: {num(curves['lampCover'], 4)},",
        f"  louvres: {num(curves['louvres'], 4)},",
        f"  wallEdge: {num(wall_edge, 4)},",
        "};",
        "",
        "export { FIT };",
        "",
    ]
    TARGET.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {TARGET} ({TARGET.stat().st_size / 1024:.1f} KB)")


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--lam", type=float, default=2e-4, help="deck smoothing weight")
    cli.add_argument("--no-write", action="store_true")
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(SCAN / "top_fore.npz")
    m = {k: z[k] for k in z.files}
    curves = json.loads((SCAN / "curves_fore.json").read_text())
    s, w = m["s"], m["w"]

    edge, edge_raw = gap_edge(m)
    deck, model, res, valid, lower = fit_deck(m, curves, edge, args.lam)
    gap, gap_spec = fit_gap(m, model, valid, lower, edge)

    # Residual picture: +-3 mm.
    img = scan.colour_map(res, -0.003, 0.003).transpose(1, 0, 2)[::-1]
    im = scan.annotate_axes(Image.fromarray(img), s, w, "s", "w", "deck fit: R57 - fit, red = R57 proud, +-3 mm")
    im.save(OUT / "deck_residual.png")
    relief = scan.annotate_axes(scan.depth_image(model, s, w, "above", 1, contour=0.01).convert("RGB"), s, w, "s", "w",
                                "fitted deck, 10 mm contours")
    draw = ImageDraw.Draw(relief)
    to_px = lambda c: [((p[0] - s[0]) / 0.002, relief.size[1] - (p[1] - w[0]) / 0.002) for p in c]
    draw.line(to_px(edge), fill=(255, 140, 0), width=2)
    relief.save(OUT / "deck_fit.png")

    # Plan silhouette of the painted skin: the front-most skin for each w on the nose, the widest for each s
    # along the flank, from the nose tip on the centre line to the tip of the fender tail.
    import re

    skin_id = np.array([bool(re.search(SKIN, str(n))) for n in m["names"]] + [False])
    skin = skin_id[m["owner"]] | ~np.isnan(m["depth_cw"])   # the mirror overhangs the skin; it is still there beneath
    side = [(s[i], w[np.flatnonzero(skin[i])[-1]] + 0.001) for i in range(len(s)) if -2.02 <= s[i] <= TAIL_S and skin[i].any()]
    w_join = side[0][1]
    nose = [(s[np.flatnonzero(skin[:, j])[0]] - 0.001, w[j]) for j in range(len(w)) if w[j] < w_join - 0.004 and skin[:, j].any()]
    sil = np.array(nose + side)
    mirrored = np.vstack([sil[:0:-1] * [1, -1], sil])
    sm = smooth_curve(mirrored, 0.008, 60.0)
    sil = sm[len(sm) // 2:]
    sil[0, 1] = 0.0
    r57 = scan.load_r57()
    debug = []
    stations, profiles, returns, ends, wall_edge = skirt_profiles(r57, sil, debug)
    net, rnet, grid = fit_skirt(profiles, returns)

    # Profile picture: every 6th station, reach across, height up.
    tiles = []
    for k in range(0, len(debug), max(1, len(debug) // 28)):
        t_len, pts, ret = debug[k]
        im = Image.new("RGB", (200, 260), (16, 18, 24))
        d = ImageDraw.Draw(im)
        px = lambda x, y: (150 + x * 600, 250 - y * 330)
        for gy in np.arange(0.1, 0.75, 0.1):
            d.line([px(-0.25, gy), px(0.08, gy)], fill=(40, 44, 54))
        d.line([px(0, 0), px(0, 0.78)], fill=(60, 64, 78))
        d.line([px(a, b) for a, b in pts], fill=(90, 200, 255), width=2)
        d.line([px(a, b) for a, b in ret], fill=(255, 170, 60), width=2)
        d.text((4, 2), f"arc {t_len:.2f} m", fill=(255, 235, 120))
        tiles.append(im)
    scan.sheet(tiles, 10).save(OUT / "skirt_profiles.png")

    if not args.no_write:
        cv = {
            "bay": np.array(curves["bay"]),
            "lampCover": np.array(curves["lampCover"]),
            "louvres": np.array([[*np.mean(l, axis=0), *np.linalg.svd(np.array(l) - np.mean(l, axis=0))[2][0],
                                  np.ptp((np.array(l) - np.mean(l, axis=0)) @ np.linalg.svd(np.array(l) - np.mean(l, axis=0))[2][0]) / 2]
                                 for l in curves["louvres"]]),
        }
        write_js(deck, gap, gap_spec, edge, net, rnet, cv, wall_edge)
    np.savez(OUT / "fore_fit.npz", deck=deck, gap=gap, edge=edge, net=net, rnet=rnet, grid=grid, sil=sil)


if __name__ == "__main__":
    main()
