"""Fit the left rear clamshell master surface.

One smooth slab carries the shoulder beside the engine cover, the fender crown, the
rolled shoulder and the outer flank. u is the station X. v runs from the carbon split
(0) through the brow line (V_BROW, ahead of the wheel) to the foot of the flank (V_END).

The brow, the crown vent, the wheel opening, the suspension bay and the swept leading
edge of the flank are all trims of this surface. Ahead of X = 0.77 m only the part
inboard of the brow exists on the car; the rest of the slab there is its fair extension.

Measured in the photographs: carbon split (plan and side), brow (plan and side), crown
profile (side silhouette), outermost outline (plan silhouette). The earlier model only
supplies a weak pull where the photographs say nothing.
"""

import numpy as np

from common import PRIOR, Slab, save
from cameras import Camera
from prior import Prior
import rails
from skin import photo
from skin.fit import Fit

U_BREAKS = [0.30, 0.55, 0.75, 0.95, 1.20, 1.50, 1.80, 2.05, 2.25]
V_BROW, V_END = 0.62, 1.2
V_BREAKS = [0.0, 0.2, 0.4, 0.52, V_BROW, 0.72, 0.85, 1.0, V_END]
Z_FOOT = 0.25
TIP_X = 0.69  # ahead of this the brow seen from the side is the edge itself
SMOOTH = (0.95, 1.15)  # the brow edge softens into a rolled shoulder between these stations


def trace(name):
    return np.asarray(rails.stored(name)["points"], float)


def measured_rails(prior):
    plan, side = Camera("rbat_plan"), Camera("rbat_side")
    xs = np.linspace(0.38, TIP_X, 14)
    brow = rails.from_plan_and_side(plan, trace("rc.brow.plan"), side, trace("rc.brow.side"), xs)
    xs = np.linspace(0.30, 1.0, 30)
    split = rails.from_plan_and_side(plan, trace("rc.split.plan"), side, trace("rc.split.side"), xs, guess_z=0.75)
    # Behind the cockpit the split is only seen from above; its height comes from the old skin.
    aft = []
    line = trace("rc.split.plan")
    for x in np.linspace(1.05, 2.12, 24):
        z = 0.65
        for _ in range(4):
            ground = plan.on_plane(line, 2, z)
            y = np.interp(x, ground[:, 0], ground[:, 1])
            h = prior.top(x, y - 0.012)
            z = z if np.isnan(h) else h
        aft.append((x, y, z))
    return brow, np.vstack((split, np.asarray(aft)))


def skeleton(prior, x, split, lid_y):
    """Rough section at station x from the old skin: v samples and left-side points."""
    bs = np.arange(0.10, 1.06, 0.004)
    z = np.array([prior.top(x, -b) for b in bs])
    ok = np.isfinite(z)
    b_in = -np.interp(x, split[:, 0], split[:, 1])
    b_out = -lid_y(x)
    top_b = np.linspace(b_in, b_out, 16)
    top_z = np.interp(top_b, bs[ok], z[ok])
    v = list(np.linspace(0.0, V_BROW, len(top_b)))
    pts = [(x, -b, h) for b, h in zip(top_b, top_z)]
    for f in np.linspace(0.15, 1.0, 8):
        h = top_z[-1] - 0.02 + f * (Z_FOOT - top_z[-1] + 0.02)
        v.append(V_BROW + f * (V_END - V_BROW))
        pts.append((x, -(b_out + 0.05 * np.sin(np.pi * f) * (x > 0.9)), h))
    return np.array(v), np.array(pts)


def main():
    prior = Prior(PRIOR, "coach", (0,))
    plan, side = Camera("rbat_plan"), Camera("rbat_side")
    low, high = Camera("rbat_rear_lq"), Camera("rbat_rear_uq")
    brow, split = measured_rails(prior)
    lid_px = np.vstack((trace("rc.brow.plan"), trace("rc.lid.plan")[4:]))
    lid_px = lid_px[lid_px[:, 0] < 11150]  # as far as the lid follows the shoulder
    ground = plan.on_plane(lid_px, 2, 0.62)
    lid_y = lambda x: np.interp(x, ground[:, 0], ground[:, 1])
    hump, crown = trace("rc.brow.side"), trace("rc.crown.side")
    profile_px = np.vstack((hump[hump[:, 0] < 9800], crown[crown[:, 0] >= 9800]))
    outline_px = trace("rc.outline.plan")
    outline_px = outline_px[outline_px[:, 0] < 12200]
    low_px = trace("rc.outline.rlq")
    high_px = trace("rc.outline.ruq")
    high_px = high_px[high_px[:, 0] > 2850]

    slab = Slab("rear-clam", U_BREAKS, V_BREAKS, v_creases=(V_BROW,))
    slab.marks = {"vBrow": V_BROW}
    fit = Fit(slab)
    for x in np.linspace(U_BREAKS[0], 2.17, 26):
        v, pts = skeleton(prior, x, split, lid_y)
        fit.point(np.full(len(v), x), v, pts)
    fit.fair(1e-4)
    print("skeleton rms", fit.solve())

    us, vs = np.linspace(U_BREAKS[0], 2.2, 70), np.linspace(0, V_END, 56)
    U, V = (a.ravel() for a in np.meshgrid(us, vs, indexing="ij"))
    foot = np.linspace(0.95, 2.2, 40)
    lid_u = np.linspace(0.38, 1.42, 60)
    lid_v = np.full(len(lid_u), V_BROW)
    soft = np.linspace(SMOOTH[0], U_BREAKS[-1], 50)
    ramp = np.clip((soft - SMOOTH[0]) / (SMOOTH[1] - SMOOTH[0]), 0, 1)
    report = lambda a: f"{np.sqrt((a ** 2).mean()):5.1f}/{np.abs(a).max():5.1f} px ({len(a)})" if len(a) else "none"
    for step in range(18):
        reach = 1.0 if step > 3 else 2.0
        views = step >= 4  # the oblique views join once plan and side have settled
        fit = Fit(slab)
        fit.fair(2e-4)
        fit.stay(0.03)
        fit.coordinate(U, V, 0, U, 0.5)
        fit.point(split[:, 0], np.zeros(len(split)), split, 6.0)
        # The lid edge: seen as an edge from above everywhere, and from the side ahead of the tip.
        lid = photo.iso_line(fit, plan, lid_px, lid_u, lid_v, 5.0, 200.0)
        fit.point(brow[:, 0], np.full(len(brow), V_BROW), brow, 5.0)
        fit.smooth_across(soft, np.full(len(soft), V_BROW), 1, 2.0 * ramp)
        fit.coordinate(foot, np.full(len(foot), V_END), 2, Z_FOOT, 2.0)
        # Occluding contours in four photographs.
        a = photo.silhouette(fit, side, profile_px, 4.0, 90.0 * reach, (0.74, 2.14), (0.15, 0.95))
        b = photo.silhouette(fit, plan, outline_px, 4.0, 110.0 * reach, (0.98, 1.86), (V_BROW, V_END))
        c = photo.silhouette(fit, low, low_px, 4.0, 160.0, (0.70, 1.95), (0.25, V_END)) if views else np.zeros(0)
        d = photo.silhouette(fit, high, high_px, 3.0, 120.0, (0.5, 2.1), (0.2, V_END)) if views else np.zeros(0)
        ok, gap = prior.attract(fit, U, V, 0.08, 0.035, 0.5, flip=True)
        fit.solve()
        print(f"step {step}: side {report(a)} | plan {report(b)} | rear-low {report(c)} | rear-high {report(d)} | lid {report(lid)}")
    save(slab, "Left rear clamshell master surface, fitted to five photographs.")


if __name__ == "__main__":
    main()
