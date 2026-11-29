"""Heights of plan-view features from the other photographs.

usage: python tools/rb17/measure.py FEATURE [--views 001,002] [--plan NAME] [--step 0.02] [--write]

A feature is a line whose plan position is known from the overhead photograph (trace FEATURE.005 in
out/traces.json) and which was also traced in other photographs (FEATURE.001, FEATURE.002, ...). Each plan point
defines a vertical line; where that line's image meets the trace in another photograph gives the point's height.
Two photographs give two readings per point, and their agreement is the check on the cameras.

Results go to tools/rb17/photo-curves.json (with --write): {feature: [[s, w, h], ...]} for the car's right side.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "assets" / "rb17" / "solo" / "tools"))
sys.path.insert(0, str(HERE))

from cameras import Camera  # noqa: E402

OUT = HERE / "out"
CURVES = HERE / "photo-curves.json"
CAMERA_SCALE = 3.150 / 3.185
VIEW = {"001": "rbat_front", "002": "tg02_high_front", "003": "tg03_front34", "004": "rbat_side", "005": "rbat_plan",
        "010": "tg10_low_front_detail", "011": "tg11_rearward_detail"}


def camera(name):
    cam = Camera(name)
    cam.C = cam.C * CAMERA_SCALE
    return cam


def resample(points, step, closed=False):
    p = np.asarray(points, float)
    if closed and np.linalg.norm(p[0] - p[-1]) > 1e-9:
        p = np.vstack([p, p[0]])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(4, int(round(arc[-1] / step)))
    t = np.linspace(0, arc[-1], n, endpoint=not closed)
    return np.stack([np.interp(t, arc, p[:, i]) for i in range(p.shape[1])], axis=1)


def plan_points(trace, height):
    """Plan trace (native pixels of the overhead photograph) to car-frame [s, w] on the right-hand side."""
    cam = camera(trace["camera"])
    px = np.asarray(trace["points"], float)
    h = height if np.ndim(height) else np.full(len(px), float(height))
    d = cam.ray(px)
    t = (h - cam.C[2]) / d[:, 2]
    p = cam.C + t[:, None] * d
    return np.stack([p[:, 0], np.abs(p[:, 1])], axis=1)


def segment_hits(a, b, poly):
    """Parameters t in [0, 1] along a->b where it crosses the polyline `poly` (N, 2)."""
    p, q = poly[:-1], poly[1:]
    r, s = b - a, q - p
    den = r[0] * s[:, 1] - r[1] * s[:, 0]
    ok = np.abs(den) > 1e-12
    qp = p - a
    t = np.where(ok, (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / np.where(ok, den, 1), -1)
    u = np.where(ok, (qp[:, 0] * r[1] - qp[:, 1] * r[0]) / np.where(ok, den, 1), -1)
    good = ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    sin = np.abs(den) / (np.linalg.norm(r) * np.linalg.norm(s, axis=1) + 1e-12)
    return t[good], sin[good]


def heights_from(trace, sw, guess, span=0.12):
    """Per plan point: the height where its vertical line meets the trace, nearest to `guess`; nan if none.
    Also the sine of the crossing angle (near 0 = the reading is ill-conditioned)."""
    cam = camera(trace["camera"])
    poly = np.asarray(trace["points"], float)
    if trace.get("closed"):
        poly = np.vstack([poly, poly[0]])
    sign = -1.0 if trace.get("side", "R") == "L" else 1.0
    out = np.full(len(sw), np.nan)
    quality = np.zeros(len(sw))
    for i, (s, w) in enumerate(sw):
        lo = np.array([s, sign * w, guess[i] - span]); hi = np.array([s, sign * w, guess[i] + span])
        a, b = cam.project(np.stack([lo, hi]))[0]
        t, sin = segment_hits(a, b, poly)
        if len(t):
            h = lo[2] + t * (hi[2] - lo[2])
            k = np.argmin(np.abs(h - guess[i]))
            out[i], quality[i] = h[k], sin[k]
    return out, quality


def smooth_loop(values, weights, strength, closed):
    n = len(values)
    ok = ~np.isnan(values)
    a = np.zeros((n, n)); rhs = np.zeros(n)
    for i in range(n):
        if ok[i]:
            a[i, i] += weights[i]; rhs[i] += weights[i] * values[i]
    for i in range(n):
        j0, j1 = i - 1, i + 1
        if closed:
            j0 %= n; j1 %= n
        elif j0 < 0 or j1 >= n:
            continue
        row = np.zeros(n); row[j0] += 1; row[i] -= 2; row[j1] += 1
        a += strength * np.outer(row, row)
    return np.linalg.solve(a + 1e-9 * np.eye(n), rhs)


def model_height(sw):
    """The generator's present deck height at plan points (for the first guess and for the comparison)."""
    import subprocess

    arg = json.dumps(np.round(sw, 5).tolist())
    cmd = ["node", str(HERE / "debug.mjs"), "forebody", "deckUpper", f"{arg}.map(([s, w]) => deckUpper(s, w))"]
    return np.asarray(json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout), float)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("feature")
    cli.add_argument("--views", default="001,002")
    cli.add_argument("--step", type=float, default=0.02, help="spacing of the plan points in metres")
    cli.add_argument("--smooth", type=float, default=4.0)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--quiet", action="store_true")
    args = cli.parse_args()
    traces = json.loads((OUT / "traces.json").read_text())
    plan = traces[f"{args.feature}.005"]
    closed = plan.get("closed", False)
    sw = resample(plan_points(plan, 0.6), args.step, closed)
    guess = model_height(sw)
    sw = resample(plan_points(plan, np.interp(np.linspace(0, 1, len(plan["points"])), np.linspace(0, 1, len(guess)), guess)), args.step, closed)
    guess = model_height(sw)
    readings, weights = {}, {}
    for v in args.views.split(","):
        key = f"{args.feature}.{v}"
        if key not in traces:
            print(f"no trace {key}")
            continue
        readings[v], weights[v] = heights_from(traces[key], sw, guess)
    stack = np.stack(list(readings.values()))
    wts = np.stack(list(weights.values())) ** 2
    wts = np.where(np.isnan(stack), 0, wts)
    mean = np.where(wts.sum(0) > 0, np.nansum(np.where(np.isnan(stack), 0, stack) * wts, axis=0) / np.maximum(wts.sum(0), 1e-9), np.nan)
    fair = smooth_loop(mean, wts.sum(0), args.smooth, closed)
    if not args.quiet:
        names = list(readings)
        print("   s       w     model  " + "  ".join(f" {n} " for n in names) + "   mean   fair   fair-model (mm)")
        for i in range(len(sw)):
            cells = "  ".join("  .  " if np.isnan(readings[n][i]) else f"{readings[n][i] * 1000:5.0f}" for n in names)
            print(f"{sw[i, 0]:7.3f} {sw[i, 1]:6.3f}  {guess[i] * 1000:5.0f}  {cells}  {mean[i] * 1000:5.0f}  {fair[i] * 1000:5.0f}  {1000 * (fair[i] - guess[i]):+5.0f}")
    if len(readings) > 1:
        a, b = list(readings.values())[:2]
        both = ~np.isnan(a) & ~np.isnan(b) & (list(weights.values())[0] > 0.3) & (list(weights.values())[1] > 0.3)
        if both.any():
            d = (a - b)[both] * 1000
            print(f"agreement of the first two views where both read well: mean {d.mean():+.1f} mm, rms {np.sqrt((d ** 2).mean()):.1f} mm, n {both.sum()}")
    d = (fair - guess) * 1000
    print(f"{args.feature}: {len(sw)} points, photographs minus model: mean {np.nanmean(d):+.1f} mm, min {np.nanmin(d):+.1f}, max {np.nanmax(d):+.1f}")
    if args.write:
        done = json.loads(CURVES.read_text()) if CURVES.exists() else {}
        done[args.feature] = {"closed": closed, "views": list(readings), "points": np.round(np.column_stack([sw, fair]), 4).tolist()}
        CURVES.write_text(json.dumps(done, separators=(",", ":")) + "\n")
        print(f"wrote {CURVES}")


if __name__ == "__main__":
    main()
