"""Deflate the left rear clamshell: refit the earlier skin with one light, fair slab.

u is the station X. v runs from the carbon split (0) through the brow / shoulder rail
(V_BROW) to the foot of the flank (V_END). The earlier skin is the shape baseline: its
outer surface is sampled by ray casting (so its folds, groove and opening walls are left
out) and the slab stays close to it. The photographs then correct it where they are
measured: the split and brow rails (plan and side), four occluding contours, and the
rim of the suspension bay (plan and elevated rear).
"""

import json

import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString, Polygon

from common import PRIOR, WORK, Slab, save
from cameras import Camera
from prior import Prior
import rails
from skin import photo
from skin.fit import Fit

U_BREAKS = [0.30, 0.50, 0.70, 0.85, 1.00, 1.15, 1.30, 1.45, 1.62, 1.80, 2.00, 2.25]
V_BROW, V_END = 0.62, 1.2
V_BREAKS = [0.0, 0.035, 0.07, 0.11, 0.16, 0.22, 0.3, 0.4, 0.52, V_BROW, 0.72, 0.85, 1.0, V_END]
Z_FOOT = 0.25
TIP_X = 0.69  # ahead of this the brow seen from the side is the edge itself
SMOOTH = (0.95, 1.15)  # the brow edge softens into a rolled shoulder between these stations


def trace(name):
    return np.asarray(rails.stored(name)["points"], float)


def measured_rails(prior, plan, side):
    xs = np.linspace(0.38, TIP_X, 14)
    brow = rails.from_plan_and_side(plan, trace("rc.brow.plan"), side, trace("rc.brow.side"), xs)
    xs = np.linspace(0.30, 1.0, 30)
    split = rails.from_plan_and_side(plan, trace("rc.split.plan"), side, trace("rc.split.side"), xs, guess_z=0.75)
    # Behind the cockpit the split is only seen from above; its height comes from the old skin
    # (checked against the elevated rear photograph).
    aft, line = [], trace("rc.split.plan")
    for x in np.linspace(1.05, 2.12, 24):
        z = 0.65
        for _ in range(4):
            ground = plan.on_plane(line, 2, z)
            y = np.interp(x, ground[:, 0], ground[:, 1])
            h = prior.top(x, y - 0.012)
            z = z if np.isnan(h) else h
        aft.append((x, y, z))
    return brow, np.vstack((split, np.asarray(aft)))


def bay_rim(plan, high):
    """Front arc of the bay opening's rim in 3D: plan outline with heights from the elevated rear.

    Rows are (plan px x, plan px y, X, Y, Z). On the far side of the opening the rim is
    where the vertical line above a plan point enters the dark region of the rear view.
    """
    from shapely.geometry import Point

    loop = photo.resample(trace("rc.bay.plan"), 14.0)[:-1]
    seen = Polygon(trace("rc.bay.ruq")).buffer(0)
    zs = np.arange(0.80, 0.46, -0.002)
    rows = []
    for px in loop:
        q = plan.on_plane(np.repeat(px[None], len(zs), 0), 2, zs)
        inside = np.array([seen.contains(Point(a)) for a in high.project(q)[0]])
        k = np.argmax(inside)
        valid = inside.any() and not inside[0] and q[k, 0] < 1.62 and q[k, 2] < 0.66 and q[k, 2] > 0.54
        rows.append((*px, *q[k if valid else len(zs) // 2][:2], q[k, 2] if valid else np.nan))
    rows = np.asarray(rows)
    # Start the loop at its aft end so the measured far arc is one run, then fill its gaps.
    rows = np.roll(rows, -int(np.argmax(rows[:, 2])), axis=0)
    known = np.flatnonzero(np.isfinite(rows[:, 4]))
    arc = np.arange(known[0], known[-1] + 1)
    rows[arc, 4] = np.interp(arc, known, rows[known, 4])
    return rows[arc]


def bay_cap(prior, plan, rim, bay_px):
    """A smooth virtual surface across the bay opening, so the slab stays fair where it is cut away.

    The whole rim in 3D (measured on the far arc, the old skin elsewhere) is spanned by
    a thin-plate interpolant of its heights.
    """
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree

    loop = photo.resample(bay_px, 14.0)[:-1]
    centre = loop.mean(0)
    measured = cKDTree(rim[:, :2])
    edge = []
    for px in loop:
        distance, k = measured.query(px)
        if distance < 25:
            edge.append(rim[k, 2:5])
            continue
        outside = px + 60.0 * (px - centre) / np.linalg.norm(px - centre)
        z = 0.65
        for _ in range(3):
            x, y, _ = plan.on_plane(outside[None], 2, z)[0]
            h = prior.top(x, y)
            z = z if np.isnan(h) else h
        if np.isfinite(h):
            edge.append((*plan.on_plane(px[None], 2, z)[0][:2], z))
    edge = np.asarray(edge)
    height = RBFInterpolator(edge[:, :2], edge[:, 2], kernel="thin_plate_spline", smoothing=1e-5)
    lo, hi = loop.min(0), loop.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], 55.0), np.arange(lo[1], hi[1], 55.0))
    px = np.column_stack((gx.ravel(), gy.ravel()))
    px = px[contains_xy(Polygon(loop), px[:, 0], px[:, 1])]
    xy = plan.on_plane(px, 2, 0.62)[:, :2]
    cap = np.column_stack((xy, height(xy)))
    return np.vstack((cap, edge))


def old_skin(prior, plan, brow_y, lid_px, bay_px, rim):
    """Outer surface of the earlier skin as points with normals, without its local artefacts."""
    points, normals, from_top = [], [], []
    for x in np.arange(0.33, 2.15, 0.03):
        for b in np.arange(0.15, 1.05, 0.02):
            if x < 1.0 and b > -brow_y(x) - 0.03:
                continue  # outboard of the brow is the sidepod, not this panel
            hit, n = prior.ray((x, -b, 1.4), (0, 0, -1))
            if hit is not None and n[2] > 0.5:
                points.append(hit), normals.append(n), from_top.append(True)
    for x in np.arange(1.0, 2.15, 0.03):
        for z in np.arange(0.30, 0.84, 0.02):
            hit, n = prior.ray((x, -1.4, z), (0, 1, 0))
            if hit is not None and n[1] < -0.5:
                points.append(hit), normals.append(n), from_top.append(False)
    points, normals, from_top = np.asarray(points), np.asarray(normals), np.asarray(from_top)
    px = plan.project(points)[0]
    drop = contains_xy(Polygon(bay_px).buffer(45), px[:, 0], px[:, 1])
    drop |= contains_xy(LineString(lid_px).buffer(75), px[:, 0], px[:, 1])  # the old vent groove
    # Where the rim was measured the photographs replace the old skin.
    inboard = rim[rim[:, 3] > rim[:, 3].mean()]  # the bank beside the engine cover
    drop |= contains_xy(LineString(inboard[:, :2]).buffer(200), px[:, 0], px[:, 1])
    keep = ~(drop & from_top)
    return points[keep], normals[keep]


def main(fairness=3e-3, store=True):
    prior = Prior(PRIOR, "coach", (0,))
    plan, side = Camera("rbat_plan"), Camera("rbat_side")
    low, high = Camera("rbat_rear_lq"), Camera("rbat_rear_uq")
    brow, split = measured_rails(prior, plan, side)
    lid_px = np.vstack((trace("rc.brow.plan"), trace("rc.lid.plan")[4:]))
    lid_px = lid_px[lid_px[:, 0] < 12450]
    ground = plan.on_plane(lid_px, 2, 0.62)
    lid_y = lambda x: np.interp(x, ground[:, 0], ground[:, 1])
    hump, crown = trace("rc.brow.side"), trace("rc.crown.side")
    profile_px = np.vstack((hump[hump[:, 0] < 9800], crown[crown[:, 0] >= 9800]))
    outline_px = trace("rc.outline.plan")
    outline_px = outline_px[outline_px[:, 0] < 12200]
    low_px = trace("rc.outline.rlq")
    high_px = trace("rc.outline.ruq")
    high_px = high_px[high_px[:, 0] > 2850]
    rim = bay_rim(plan, high)
    old_p, old_n = old_skin(prior, plan, lid_y, lid_px, trace("rc.bay.plan"), rim)
    cap = bay_cap(prior, plan, rim, trace("rc.bay.plan"))
    print(f"old skin samples {len(old_p)}, measured rim points {len(rim)} (z {rim[:, 4].min():.3f}..{rim[:, 4].max():.3f}), cap points {len(cap)} (z {cap[:, 2].min():.3f}..{cap[:, 2].max():.3f})")
    old_p = np.vstack((old_p, cap))
    old_n = np.vstack((old_n, np.tile([0.0, 0.0, 1.0], (len(cap), 1))))

    slab = Slab("rear-clam", U_BREAKS, V_BREAKS, v_creases=(V_BROW,))
    slab.marks = {"vBrow": V_BROW}
    # Start from a loft through sections of the old skin.
    fit = Fit(slab)
    for x in np.linspace(U_BREAKS[0], 2.17, 30):
        bs = np.arange(0.10, 1.06, 0.004)
        z = np.array([prior.top(x, -b) for b in bs])
        ok = np.isfinite(z)
        b0, b1 = -np.interp(x, split[:, 0], split[:, 1]), -lid_y(x)
        top_b = np.linspace(b0, b1, 16)
        top_z = np.interp(top_b, bs[ok], z[ok])
        f = np.linspace(0.15, 1.0, 8)
        v = np.r_[np.linspace(0.0, V_BROW, 16), V_BROW + f * (V_END - V_BROW)]
        h = top_z[-1] - 0.02 + f * (Z_FOOT - top_z[-1] + 0.02)
        pts = np.vstack((np.column_stack((np.full(16, x), -top_b, top_z)),
                         np.column_stack((np.full(8, x), -(b1 + 0.05 * np.sin(np.pi * f) * (x > 0.9)), h))))
        fit.point(np.full(len(v), x), v, pts)
    fit.fair(1e-4)
    fit.solve()

    # Plan rails: the split (v = 0) and the shoulder rail (v = V_BROW). The shoulder rail is
    # the lid edge, then a constant inset from the outermost outline.
    edge = plan.on_plane(outline_px, 2, 0.60)
    rail_u = np.linspace(U_BREAKS[0], U_BREAKS[-1], 120)
    inset = np.interp(rail_u, edge[:, 0], edge[:, 1]) + 0.062
    blend = np.clip((rail_u - 1.30) / 0.20, 0.0, 1.0)
    rail_y = (1 - blend) * lid_y(rail_u) + blend * inset
    split_y = np.interp(rail_u, split[:, 0], split[:, 1])

    # Each sample keeps a fixed place: on top a plan position (the surface is a height field
    # there), on the flank a height (a breadth field). Only the shoulder roll is free.
    us, vs = np.linspace(U_BREAKS[0], U_BREAKS[-1], 80), np.linspace(0, V_END, 64)
    U, V = (a.ravel() for a in np.meshgrid(us, vs, indexing="ij"))
    top = V <= V_BROW
    plan_y = np.interp(U, rail_u, split_y) + (np.interp(U, rail_u, rail_y) - np.interp(U, rail_u, split_y)) * V / V_BROW
    t = (V - V_BROW) / (V_END - V_BROW)
    low_flank = t > 0.3

    soft = np.linspace(SMOOTH[0], U_BREAKS[-1], 50)
    ramp = np.clip((soft - SMOOTH[0]) / (SMOOTH[1] - SMOOTH[0]), 0, 1)
    report = lambda a, k=1.0: f"{k * np.sqrt((a ** 2).mean()):5.1f}/{k * np.abs(a).max():5.1f} ({len(a)})" if len(a) else "none"
    for step in range(22):
        settled = step >= 8
        near = 0.3 if settled else 1.0
        shoulder_z = slab.at(U, np.full(len(U), V_BROW))[:, 2]
        fit = Fit(slab)
        fit.fair(fairness)
        fit.stay(0.25 if settled else 0.03)
        fit.coordinate(U, V, 0, U, 3.0)
        fit.coordinate(U[top], V[top], 1, plan_y[top], 3.0)
        fit.coordinate(U[low_flank], V[low_flank], 2, (shoulder_z + (Z_FOOT - shoulder_z) * t)[low_flank], 3.0)
        gap = fit.toward(old_p, old_n, 0.5, 0.06 if step < 4 else 0.03, flip=True)
        fit.point(split[:, 0], np.zeros(len(split)), split, 6.0)
        fit.point(brow[:, 0], np.full(len(brow), V_BROW), brow, 5.0)
        fit.smooth_across(soft, np.full(len(soft), V_BROW), 1, 20.0 * ramp)
        fit.smooth_across(soft, np.full(len(soft), V_BROW), 1, 0.4 * ramp, order=2)
        rim_uv, _ = photo.to_uv(slab, plan, rim[:, :2], v_range=(0.0, V_BROW))
        fit.coordinate(rim_uv[:, 0], rim_uv[:, 1], 2, rim[:, 4], 6.0)
        rim_gap = slab.at(rim_uv[:, 0], rim_uv[:, 1])[:, 2] - rim[:, 4]
        a = photo.silhouette(fit, side, profile_px, 5.0, 180.0 * near, (0.74, 2.14), (0.15, V_BROW))
        b = photo.silhouette(fit, plan, outline_px, 5.0, 220.0 * near, (0.98, 1.86), (V_BROW + 0.06, V_END))
        c = photo.silhouette(fit, low, low_px, 5.0, 160.0 * near, (0.70, 1.95), (0.25, V_END)) if step >= 4 else np.zeros(0)
        d = photo.silhouette(fit, high, high_px, 4.0, 120.0 * near, (0.5, 2.1), (0.2, V_END)) if step >= 4 else np.zeros(0)
        fit.solve()
        line = f"old skin {report(gap, 1000)} mm | bay rim {report(rim_gap, 1000)} mm | px: side {report(a)} plan {report(b)} rear-low {report(c)} rear-high {report(d)}"
    print(line)
    if store:
        save(slab, "Left rear clamshell: the earlier skin refitted as one light slab and corrected to the photographs.")
        np.save(WORK / "rear_rim.npy", rim)
    return slab


def ripple(slab):
    """Mean absolute change of mean curvature between neighbouring samples of the top (1/m)."""
    u, v = np.meshgrid(np.linspace(0.4, 2.1, 70), np.linspace(0.04, 0.58, 40), indexing="ij")
    h = slab.curvature(u.ravel(), v.ravel())[3].reshape(u.shape)
    return 0.5 * (np.abs(np.diff(h, axis=0)).mean() + np.abs(np.diff(h, axis=1)).mean())


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "scan":
        for value in (6e-5, 3e-4, 1e-3, 3e-3, 1e-2):
            print(f"fairness {value:g}:", end=" ")
            print(f"   ripple {ripple(main(value, store=False)):.3f}")
    else:
        slab = main(float(sys.argv[1]) if len(sys.argv) > 1 else 3e-3)
        print(f"ripple {ripple(slab):.3f}")
