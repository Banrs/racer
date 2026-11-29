"""Fit the forebody's upper skin (tools/rb17/loft.py) to the photographs.

usage: python tools/rb17/fit_deck.py [--lam 3e-3] [--no-photo] [--rounds 3] [--rays fore_side_gen]

What the surface is fitted to, in order of trust:
  1. lines measured in three dimensions from the photographs (tools/rb17/photo-curves.json, measure.py): the nose
     panel's shut-line, the suspension bay's rim, points on the centre line ...
  2. outlines of the photographs (out/sil/*.json, silcheck.py): each outline pixel is a ray the skin must just touch
  3. the earlier Blender-built car R57 (out/scan/top_fore.npz). It has the photographs' outlines on the fenders but
     is lumpy, and between the bays its nose is up to 40 mm low and lacks the raised centre panel. So it only fills
     in: the misfit of 1 and 2 against it is spread out as a smooth correction and added to it before the final
     fit, and between the bays it carries almost no weight.
Writes out/fit/deck_loft.npz (plan, cap, low coefficients) for fit_fore.py to put into fitdata.js, and pictures.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "assets" / "rb17" / "solo" / "tools"))

import loft as L  # noqa: E402
import scan  # noqa: E402
from cameras import Camera  # noqa: E402

SCAN = HERE / "out" / "scan"
OUT = HERE / "out" / "fit"
SKIN = r"Primary coachwork|flush formed headlamp cover"
CAMERA_SCALE = 3.150 / 3.185
GAP_S = (-1.960, -1.00)
GAP_EASE = 0.06

# Points on the centre line triangulated from the overhead photograph with the front and the high-front ones
# (Red Bull roundel, front of the nose panel's shut-line, front of the wiper housing, middle of its emblem).
CENTRE_POINTS = [(-2.529, 0.405), (-2.371, 0.483), (-1.906, 0.603), (-1.762, 0.640)]
# The rim of the bay rolls in. Along the far rim (inboard and aft) the photographs show the roll's foot, which lies
# below and inside the skin's own edge; along the near rim (front) they show the skin itself.
SKIN_LINES = ("shut", "bay")     # lines of photo-curves.json measured in space, which the skin must pass through
BAY_ROLL_DROP = 0.018
BAY_ROLL_REACH = 0.015


def r57_samples():
    z = np.load(SCAN / "top_fore.npz")
    m = {k: z[k] for k in z.files}
    s, w = m["s"], m["w"]
    names = [str(n) for n in m["names"]]
    skin_id = np.array([bool(re.search(SKIN, n)) for n in names] + [False])
    cover_id = np.array([("headlamp cover" in n) for n in names] + [False])
    owner = m["owner"]
    S, W = np.meshgrid(s, w, indexing="ij")
    is_cover = cover_id[owner]
    h = np.where(is_cover, m["depth_all"], m["depth_cw"])
    upward = (m["normal_cw"][..., 2] > 0.45) | is_cover
    same = np.abs(m["depth_all"] - m["depth_cw"]) < 0.003
    valid = skin_id[owner] & upward & ~np.isnan(h) & (same | is_cover)
    from scipy.ndimage import binary_dilation

    valid &= ~binary_dilation(~valid & (S > -2.2) & (W > 0.15), iterations=6)
    return s, w, S, W, h, valid


def ghosts(s, w, h, valid):
    """Weak stand-ins where a layer of the skin has no data: beyond its outer edge (carried on along its own slope
    there) and across the bay's opening and under the canopy (bridged straight), so the rails there do not wander."""
    gs, gw, gh = [], [], []
    for i in range(0, len(s), 6):
        row = np.flatnonzero(valid[i])
        if len(row) < 8:
            continue
        j1 = row[-1]
        back = row[row >= j1 - 20]
        slope = np.polyfit(w[back], h[i, back], 1)[0] if len(back) > 6 else 0.0
        slope = float(np.clip(slope, -0.6, 0.3))
        for d in np.arange(0.02, 0.16, 0.02):
            gs.append(s[i]); gw.append(w[j1] + d); gh.append(h[i, j1] + slope * d)
        for b in np.flatnonzero(np.diff(row) > 15):
            ja, jb = row[b], row[b + 1]
            for j in range(ja + 10, jb - 9, 10):
                f = (j - ja) / (jb - ja)
                gs.append(s[i]); gw.append(w[j]); gh.append((1 - f) * h[i, ja] + f * h[i, jb])
        j0 = row[0]
        if w[j0] > 0.03:
            for j in range(0, j0, 10):
                gs.append(s[i]); gw.append(w[j]); gh.append(h[i, j0])
    return np.array(gs), np.array(gw), np.array(gh)


def slot_points():
    """The fender's cap and the shoulder beneath its edge, read off the side photograph column by column
    (out/slot_side.json: s, w of the lip, top of the cap's edge, its underside, crest of the shoulder)."""
    path = HERE / "out" / "slot_side.json"
    if not path.exists():
        return np.zeros((0, 5))
    rows = np.array(json.loads(path.read_text()))
    return rows[(rows[:, 0] > -1.77) & (rows[:, 0] < -1.42)]


def photo_points():
    """Measured points [s, w, h, weight] from photo-curves.json and the centre line."""
    out = []
    path = HERE / "photo-curves.json"
    curves = json.loads(path.read_text()) if path.exists() else {}
    for name, rec in curves.items():
        if name not in SKIN_LINES:
            continue          # lines laid on the skin (the lamp's outline) say nothing about where the skin is
        p = np.asarray(rec["points"], float)
        if name == "bay":
            front = (p[:, 0] < -1.96) & (p[:, 1] > 0.25) & (p[:, 1] < 0.50)
            far = (p[:, 1] < 0.26 + 0.36 * (p[:, 0] + 2.1)) & (p[:, 0] > -2.02) & (p[:, 0] < -1.17)
            for q in p[front]:
                out.append((q[0], q[1], q[2] + 0.002, 1.0))
            for q in p[far]:
                out.append((q[0], q[1] - BAY_ROLL_REACH, q[2] + BAY_ROLL_DROP, 0.6))
        else:
            for q in p:
                out.append((q[0], q[1], q[2], 1.0))
    for s, hh in CENTRE_POINTS:
        out.append((s, 0.0, hh, 1.0))
    return np.array(out)


def load_rays(names):
    """Outline pixels of the photographs as rays: (name, origin (3,), directions (n, 3), matched model points)."""
    rays = []
    for name in names:
        path = HERE / "out" / "sil" / f"{name}.json"
        if not path.exists():
            print(f"no outline file {path}")
            continue
        rec = json.loads(path.read_text())
        cam = Camera(rec["camera"])
        cam.C = cam.C * CAMERA_SCALE
        px = np.asarray(rec["pixels"], float)
        rays.append((name, cam.C.copy(), cam.ray(px), np.asarray(rec["model"], float)))
    return rays


def centre_from_side(rays, s_range=(-2.56, -2.22)):
    """The side photograph's upper outline is the centre line of the nose ahead of the fenders: points [s, h]."""
    out = []
    for name, origin, dirs, matched in rays:
        if "side" not in name:
            continue
        t = (0.0 - origin[1]) / dirs[:, 1]
        p = origin[None, :] + t[:, None] * dirs
        ok = (p[:, 0] > s_range[0]) & (p[:, 0] < s_range[1]) & (matched[:, 2] > 0.36) & (np.abs(matched[:, 1]) < 0.75)
        out.append(p[ok][:, [0, 2]])
    if not out:
        return np.zeros((0, 2))
    pts = np.vstack(out)
    bins = np.floor(pts[:, 0] / 0.02).astype(int)
    return np.array([(pts[bins == b, 0].mean(), np.median(pts[bins == b, 1])) for b in np.unique(bins) if (bins == b).sum() >= 2])


def touch_points(model, rays, edge, lip):
    """Where each outline ray comes closest to the cap from above: [s, w, ray height there, gap]."""
    out = []
    lip_s, lip_w = lip[:, 0], lip[:, 1]
    for name, origin, dirs, matched in rays:
        side = np.sign(origin[1]) if abs(origin[1]) > 3.0 else 0.0
        for d, m in zip(dirs, matched):
            if m[2] < 0.36 or (side != 0 and m[1] * side < -0.05):
                continue
            t0 = (m - origin) @ d
            t = t0 + np.linspace(-1.3, 1.3, 261)
            p = origin[None, :] + t[:, None] * d[None, :]
            ok = (p[:, 0] > -2.62) & (p[:, 0] < -0.92) & (np.abs(p[:, 1]) < 1.02)
            if side != 0:
                ok &= p[:, 1] * side > -0.02           # the near half of the car hides the far half
            w_edge = np.interp(p[:, 0], edge[:, 0], edge[:, 1])
            w_lip = np.where((p[:, 0] > GAP_S[0]) & (p[:, 0] < GAP_S[1]), np.interp(p[:, 0], lip_s, lip_w), 9.0)
            ok &= (np.abs(p[:, 1]) < np.minimum(w_edge - 0.004, w_lip))
            if ok.sum() < 3:
                continue
            q = p[ok]
            gap = q[:, 2] - model.eval(q[:, 0], np.abs(q[:, 1]))
            k = int(np.argmin(gap))
            if abs(gap[k]) < 0.045:
                out.append((q[k, 0], abs(q[k, 1]), q[k, 2], gap[k]))
    return np.array(out) if out else np.zeros((0, 4))


def correction_field(points, residual, weight, reach=0.07, power=1.5):
    """A smooth, bounded spread of the misfit (Shepard's weighting, mirror-symmetric): each place takes the misfit of
    the measured points near it, and far from any it settles to their general level instead of running away."""
    xy = np.vstack([points, points * [1, -1]])
    val = np.concatenate([residual, residual])
    wt = np.concatenate([weight, weight])

    def field(q):
        q = np.asarray(q, float)
        out = np.empty(len(q))
        for a in range(0, len(q), 4000):
            d2 = ((q[a:a + 4000, None, :] - xy[None, :, :]) ** 2).sum(-1)
            k = wt[None, :] / (d2 + reach * reach) ** power
            out[a:a + 4000] = (k * val[None, :]).sum(1) / k.sum(1)
        return out

    return field


def section_sheet(models, s_values, data, points, path):
    tiles = []
    colours = [(90, 130, 170), (255, 170, 60), (120, 255, 140)]
    S, W, H, V = data
    for sv in s_values:
        im = Image.new("RGB", (640, 290), (16, 18, 24))
        d = ImageDraw.Draw(im)
        px = lambda w, h: (10 + w * 590, 280 - (h - 0.38) * 640)
        for gy in np.arange(0.40, 0.82, 0.05):
            d.line([px(0, gy), px(1.05, gy)], fill=(40, 44, 54))
        ws = np.linspace(0, 1.04, 209)
        i = np.argmin(np.abs(S[:, 0] - sv))
        for j in range(0, W.shape[1], 3):
            if V[i, j]:
                d.point(px(W[i, j], H[i, j]), fill=(110, 110, 120))
        for model, col in zip(models, colours):
            hh = model.eval(np.full_like(ws, sv), ws)
            d.line([px(a, b) for a, b in zip(ws, hh)], fill=col, width=1)
        for x in models[0].rails(np.array([sv]))[0]:
            d.line([px(x, 0.38), px(x, 0.395)], fill=(255, 235, 120))
        if points is not None:
            for q in points[np.abs(points[:, 0] - sv) < 0.025]:
                x, y = px(q[1], q[2])
                d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(255, 60, 60))
        d.text((6, 4), f"s {sv:.2f}", fill=(255, 235, 120))
        tiles.append(im)
    scan.sheet(tiles, 3).save(path)


def loft_line(rim, lamp):
    """The loft as one line of fitdata.js."""
    from fit_bay import fitted_heights
    z = np.load(OUT / "deck_loft.npz")
    cap = fitted_heights(z["plan"], z["cap"], rim, lamp)
    low = z["low"] + cap - z["cap"]
    num = lambda v: "[" + ",".join(f"{x:.5f}".rstrip("0").rstrip(".") if abs(x) > 5e-6 else "0" for x in np.ravel(v)) + "]"
    return (f"  loft: {{ s0: {L.S0}, ds: {L.DS}, n: {L.NS}, k: {L.K}, rails: {json.dumps(L.RAIL_ORDER)}, "
            f"plan: {num(z['plan'])}, cap: {num(cap)}, low: {num(low)} }},")


def step_line():
    """Height of the cap's edge above the shoulder along the lip's forward run, from the side photograph: the edge's
    own thickness plus the slot under it. Pairs (s, step); the generator eases it to nothing at the lip's start."""
    slot = slot_points()
    step = slot[:, 2] - slot[:, 4]
    # a fair line through the readings
    coef = np.polyfit(slot[:, 0], step, 3)
    s = np.linspace(slot[:, 0].min(), slot[:, 0].max(), 9)
    fair = np.polyval(coef, s)
    print("step of the cap's edge above the shoulder: " + ", ".join(f"{a:.2f}: {b * 1000:.1f} mm" for a, b in zip(s, fair)))
    return "  gapStep: [" + ",".join(f"{a:.3f},{b:.4f}" for a, b in zip(s, fair)) + "],"


def lamp_line(p, n=140):
    """The lamp's outline as traced in the front photograph and laid on the skin (onskin.py): its two long sides
    from the pod's head to the tip of the strip along the brow, as (s, w) pairs at even spacing."""
    tip = int(np.argmin(p[:, 1]))
    # The head of the pod is a rounded end; the outline is split at its middle: the point furthest along the pod's
    # own axis (the principal direction of the outline's last 180 mm).
    pod = p[p[:, 0] > p[:, 0].max() - 0.18]
    axis = np.linalg.svd(pod - pod.mean(0))[2][0]
    axis = axis if axis[0] > 0 else -axis
    apex = int(np.argmax((p - pod.mean(0)) @ axis - 10.0 * (p[:, 0] < p[:, 0].max() - 0.18)))
    m = len(p)
    one = p[[(apex + k) % m for k in range((tip - apex) % m + 1)]]
    two = p[[(apex - k) % m for k in range((apex - tip) % m + 1)]]

    def even(q):
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        u = np.linspace(0, arc[-1], n)
        return np.column_stack([np.interp(u, arc, q[:, 0]), np.interp(u, arc, q[:, 1])])

    one, two = even(one), even(two)
    aft, brow = (one, two) if one[n // 2, 0] > two[n // 2, 0] else (two, one)
    num = lambda v: "[" + ",".join(f"{x:.4f}" for x in np.ravel(v)) + "]"
    return f"  lampOutline: {{ aft: {num(aft)}, brow: {num(brow)} }},"


def shut_line(n=44):
    """Plan line of the nose panel's shut-line (measure.py, `shut`): from the centre line across the nose, round
    its front corner and aft beside the bay, as (s, w) pairs at even spacing. The last readings wander; left off."""
    path = HERE / "photo-curves.json"
    curves = json.loads(path.read_text()) if path.exists() else {}
    if "shut" not in curves:
        return None
    p = np.asarray(curves["shut"]["points"], float)[:-2, :2]
    p[0, 1] = 0.0
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.linspace(0, arc[-1], n)
    q = np.column_stack([np.interp(u, arc, p[:, 0]), np.interp(u, arc, p[:, 1])])
    return "  shutLine: [" + ",".join(f"{x:.4f}" for x in q.ravel()) + "],"


def update_fitdata():
    """Put the loft into the generator's fitdata.js, in place of an earlier loft or of the old deck fields."""
    from fit_bay import measured_rim, measured_lamp, louvre_guides
    rim = measured_rim()
    bezel = measured_lamp()
    target = ROOT / "src" / "world" / "cars" / "rb17" / "fitdata.js"
    lines = target.read_text(encoding="utf-8").split("\n")
    kept = [ln for ln in lines if not re.match(r"\s*(deck|deckLow|loft|bay|gapStep|lampOutline|shutLine|louvreGuides|louvres):", ln)]
    kept[0] = "// Generated by fit_fore.py and fit_deck.py from the r57 sections and the final-design image measurements."
    at = next(i for i, ln in enumerate(kept) if ln.startswith("const FIT = {")) + 1
    kept.insert(at, loft_line(rim, bezel))
    kept.insert(at + 1, "  louvreGuides: " + json.dumps(louvre_guides(), separators=(",", ":")) + ",")
    kept.insert(at + 1, "  bay: [" + ",".join(f"{v:.5f}" for v in rim[:, :2].ravel()) + "],")
    kept.insert(at + 1, step_line())
    lamp = lamp_line(bezel)
    if lamp:
        kept.insert(at + 2, lamp)
    shut = shut_line()
    if shut:
        kept.insert(at + 2, shut)
    target.write_text("\n".join(kept), encoding="utf-8", newline="\n")
    print(f"updated {target} ({target.stat().st_size / 1024:.1f} KB)")


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--no-write", action="store_true", help="leave fitdata.js alone")
    cli.add_argument("--lam", type=float, default=6e-4)
    cli.add_argument("--lam3", type=float, default=1.2e-2, help="weight of the third differences on the fender's rails")
    cli.add_argument("--no-photo", action="store_true")
    cli.add_argument("--rounds", type=int, default=3)
    cli.add_argument("--rays", default="fore_side_gen", help="comma-separated outline files of out/sil to use")
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    s, w, S, W, h, valid = r57_samples()
    old = np.load(OUT / "fore_fit.npz")
    lip, sil = old["edge"], old["sil"]
    edge_w = np.interp(S, lip[:, 0], lip[:, 1])
    in_gap = (S > GAP_S[0] + GAP_EASE) & (S < GAP_S[1] - GAP_EASE)
    beyond = in_gap & (W > edge_w - 0.006)
    within = in_gap & (W < edge_w + 0.006) & (W > edge_w - 0.10)
    pick = np.zeros_like(valid)
    pick[::3, ::3] = True
    ghost = {"cap": ghosts(s, w, h, valid & ~beyond), "low": ghosts(s, w, h, valid & ~within)}
    slot = slot_points()
    plan = L.Loft()
    rails_at = plan.rails(S[:, 0])
    rail = {name: rails_at[:, k] for k, name in enumerate(L.RAIL_ORDER)}
    trust = np.where(W >= rail["bayOut"][:, None] - 0.02, 1.0, np.where(W >= rail["bayIn"][:, None], 0.25, 0.04))

    def fit(keep, corr=None, extra=None, label="", layer="cap"):
        use = keep & pick
        xs, ws, hs = S[use], W[use], h[use].copy()
        gs, gw, gh = ghost[layer]
        ghs = gh.copy()
        if corr is not None:
            hs += corr(np.column_stack([xs, ws]))
            ghs += corr(np.column_stack([gs, gw]))
        a_s = np.concatenate([xs, gs]); a_w = np.concatenate([ws, gw]); a_h = np.concatenate([hs, ghs])
        wt = np.concatenate([trust[use] if corr is not None else np.ones(len(xs)), np.full(len(gs), 0.02)])
        if extra is not None and len(extra):
            a_s = np.concatenate([a_s, extra[:, 0]]); a_w = np.concatenate([a_w, extra[:, 1]])
            a_h = np.concatenate([a_h, extra[:, 2]]); wt = np.concatenate([wt, extra[:, 3] * 40.0])
        # Between the bays the measured lines shape the rails, and the nose dives at its front, so those rails are
        # left supple. On the fender each rail is a plain arch over the wheel: there the change of bending is held
        # down hard, which is what keeps the earlier car's lumps out.
        arch = {"bayOut": 0.1, "wall": 0.2, "shoulder": 0.2, "cap": 1.0, "lip": 0.3, "edge": 0.3, "beyond": 1.0}
        lam3 = np.array([arch.get(name, 0.0) for name in L.RAIL_ORDER]) * args.lam3
        model = L.Loft().fit(a_s, a_w, a_h, wt, lam=np.where(lam3 > 0, args.lam * 0.3, args.lam), lam3=lam3)
        res = (model.eval(xs, ws) - hs) * 1000
        strong = trust[use] > 0.5
        print(f"{label}: {len(xs)} samples; on the fenders residual rms {np.sqrt((res[strong] ** 2).mean()):.2f} mm, "
              f"95 % {np.percentile(np.abs(res[strong]), 95):.2f}, worst {np.abs(res[strong]).max():.1f}")
        return model

    cap0 = fit(valid & ~beyond, label="cap, R57 alone")
    low0 = fit(valid & ~within, label="shelf, R57 alone", layer="low")
    cap, low, corr, pts = cap0, low0, None, None
    if not args.no_photo:
        rays = load_rays([r for r in args.rays.split(",") if r])
        centre = centre_from_side(rays)
        if len(centre):
            print(f"centre line from the side photograph: {len(centre)} points, s {centre[:, 0].min():.2f} to {centre[:, 0].max():.2f}")
        # Where the earlier car is believed: the fender's cap and outer shoulder (its outline in the side photograph
        # is right to a few millimetres) and the lamp's surround (the lamp lies on the photographs in three views).
        # The lamp's anchors run all round its outline: a few single ones each leave a dimple of their own.
        cover = np.asarray(json.loads((SCAN / "curves_fore.json").read_text())["lampCover"], float)[::8]
        # The front edge of the nose is right in the earlier car as well (side photograph, s < -2.5): pin the
        # correction there, or the raised centre panel behind it lifts the brow's lip too.
        tip = sil[(sil[:, 1] < 0.30)][::6] + [0.012, 0.0]
        anchors = np.array([(a, b) for a in np.arange(-2.0, -0.85, 0.10) for b in np.arange(0.72, 1.03, 0.075)]
                           + [(a, b) for a, b in cover] + [(a, b) for a, b in tip])
        pts = photo_points()
        if len(slot):
            # the top of the cap's edge, a few millimetres in from the lip
            pts = np.vstack([pts, np.column_stack([slot[:, 0], slot[:, 1] - 0.004, slot[:, 2], np.full(len(slot), 6.0)])])
        if len(centre):
            pts = np.vstack([pts, np.column_stack([centre[:, 0], np.zeros(len(centre)), centre[:, 1], np.ones(len(centre))])])
        for it in range(args.rounds):
            residual = pts[:, 2] - cap0.eval(pts[:, 0], pts[:, 1])
            tp = touch_points(cap, rays, sil, lip)
            tp = tp[tp[:, 0] > -2.2] if len(tp) else tp          # ahead of that the centre line has them already
            allp = [pts[:, :2], anchors]
            allr = [residual, np.zeros(len(anchors))]
            allw = [pts[:, 3], np.full(len(anchors), 0.5)]
            if len(tp):
                sel = np.arange(0, len(tp), max(1, len(tp) // 120))
                allp.append(tp[sel, :2])
                allr.append((cap.eval(tp[sel, 0], tp[sel, 1]) + tp[sel, 3]) - cap0.eval(tp[sel, 0], tp[sel, 1]))
                allw.append(np.full(len(sel), 0.5))
            corr = correction_field(np.vstack(allp), np.concatenate(allr), np.concatenate(allw))
            cap = fit(valid & ~beyond, corr, pts, label=f"cap, round {it + 1}")
            miss = (cap.eval(pts[:, 0], pts[:, 1]) - pts[:, 2]) * 1000
            k = int(np.argmax(np.abs(miss)))
            print(f"   measured points: {len(pts)}, model minus photograph mean {miss.mean():+.1f} mm, worst {miss[k]:+.1f} mm at s {pts[k, 0]:.2f} w {pts[k, 1]:.2f}")
            if len(tp):
                k = int(np.argmax(np.abs(tp[:, 3])))
                print(f"   outline rays: {len(tp)} touch the skin; gap mean {tp[:, 3].mean() * 1000:+.1f} mm, worst {tp[k, 3] * 1000:+.1f} mm at s {tp[k, 0]:.2f} w {tp[k, 1]:.2f}")
        shoulder = np.column_stack([slot[:, 0], slot[:, 1] + 0.006, slot[:, 4], np.full(len(slot), 6.0)]) if len(slot) else None
        low = fit(valid & ~within, corr, shoulder, label="shelf, corrected", layer="low")
        if shoulder is not None:
            miss = (low.eval(shoulder[:, 0], shoulder[:, 1]) - shoulder[:, 2]) * 1000
            print(f"   shoulder under the cap's edge: model minus photograph mean {miss.mean():+.1f} mm, worst {miss[np.argmax(np.abs(miss))]:+.1f} mm")
    # Pictures
    section_sheet([cap0, cap, low], np.arange(-2.5, -0.85, 0.1), (S, W, h, valid), pts, OUT / "loft_sections.png")
    grid_s, grid_w = s[::2], w[::2]
    hh = cap.grid(grid_s, grid_w)
    relief = scan.annotate_axes(scan.depth_image(hh, grid_s, grid_w, "above", 1, contour=0.01).convert("RGB"), grid_s, grid_w, "s", "w",
                                "lofted cap, 10 mm contours; rails yellow")
    draw = ImageDraw.Draw(relief)
    ds, dw = grid_s[1] - grid_s[0], grid_w[1] - grid_w[0]
    rails = cap.rails(grid_s)
    for k in range(L.K):
        draw.line([((a - grid_s[0]) / ds, relief.size[1] - (b - grid_w[0]) / dw) for a, b in zip(grid_s, rails[:, k])], fill=(255, 235, 120), width=1)
    relief.save(OUT / "loft_cap.png")
    if corr is not None:
        G = np.column_stack([np.repeat(grid_s, len(grid_w)), np.tile(grid_w, len(grid_s))])
        cc = corr(G).reshape(len(grid_s), len(grid_w))
        img = scan.colour_map(cc, -0.04, 0.04).transpose(1, 0, 2)[::-1]
        scan.annotate_axes(Image.fromarray(img), grid_s, grid_w, "s", "w", "correction added to R57, red = raised, +-40 mm").save(OUT / "loft_correction.png")
    extra = {}
    if corr is not None:
        # the correction on a grid, for the skirt's fit to carry its top rows along with the deck
        cs, cw = np.arange(-2.70, -0.75, 0.02), np.arange(0.0, 1.12, 0.02)
        G = np.column_stack([np.repeat(cs, len(cw)), np.tile(cw, len(cs))])
        extra = dict(corr_s=cs, corr_w=cw, corr=corr(G).reshape(len(cs), len(cw)))
    np.savez(OUT / "deck_loft.npz", plan=cap.plan, cap=cap.height, low=low.height, **extra)
    print(f"wrote {OUT / 'deck_loft.npz'}")
    if not args.no_write:
        update_fitdata()


if __name__ == "__main__":
    main()
