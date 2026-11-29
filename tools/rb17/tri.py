"""A closed outline traced in two photographs, as a curve in three dimensions.

usage: python tools/rb17/tri.py FEATURE VIEW_A VIEW_B [--check VIEW_C] [--n 240] [--write NAME]

Each point of the outline in photograph A is a ray; the depth along it is where its image in photograph B falls
on the outline traced there. The first guess is where the ray meets the generator's skin (deckray.mjs), and the
table shows how far the skin is from the triangulated outline: that is the skin's error at the feature.
Traces of the left-hand side are mirrored, so the result is for the right-hand side. --check projects the result
into a third photograph and reports the distance to its trace.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "assets" / "rb17" / "solo" / "tools"))
sys.path.insert(0, str(HERE))

from cameras import Camera  # noqa: E402
from measure import CURVES, VIEW, camera, resample, segment_hits  # noqa: E402

OUT = HERE / "out"


def skin_hits(origin, dirs):
    tmp = OUT / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "rays.json").write_text(json.dumps({"origin": list(map(float, origin)), "dirs": np.round(dirs, 7).tolist()}))
    subprocess.run(["node", str(HERE / "deckray.mjs"), str(tmp / "rays.json"), str(tmp / "hits.json")], check=True, capture_output=True)
    return json.loads((tmp / "hits.json").read_text())


def mirrored(cam):
    """The same camera seen in a car mirrored left to right."""
    import copy

    m = copy.copy(cam)
    flip = np.diag([1.0, -1.0, 1.0])
    m.C = flip @ cam.C
    m.R = flip @ cam.R
    m.R[:, 0] *= -1          # keep the image the same way round: its x axis runs the other way now
    m.c = np.array([cam.size[0] - cam.c[0], cam.c[1]])
    return m


def view_of(trace):
    cam = camera(trace["camera"])
    pts = np.asarray(trace["points"], float)
    if trace.get("side", "R") == "L":
        cam = mirrored(cam)
        pts = pts * [-1, 1] + [cam.size[0], 0]
    return cam, pts


def distance_to_polyline(p, poly):
    a, b = poly[:-1], poly[1:]
    ab = b - a
    t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0, 1)
    q = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(p[:, None, :] - q, axis=-1).min(axis=1)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("feature")
    cli.add_argument("a")
    cli.add_argument("b")
    cli.add_argument("--check", default="")
    cli.add_argument("--n", type=int, default=240)
    cli.add_argument("--reach", type=float, default=0.12)
    cli.add_argument("--write", default="")
    args = cli.parse_args()
    traces = json.loads((OUT / "traces.json").read_text())
    ta, tb = traces[f"{args.feature}.{args.a}"], traces[f"{args.feature}.{args.b}"]
    cam_a, px_a = view_of(ta)
    cam_b, px_b = view_of(tb)
    step = np.linalg.norm(np.diff(px_a, axis=0), axis=1).sum() / args.n
    px = resample(px_a, step, closed=ta.get("closed", False))
    dirs = cam_a.ray(px)
    hits = skin_hits(cam_a.C, dirs)
    poly_b = np.vstack([px_b, px_b[0]]) if tb.get("closed") else px_b
    out, off = [], []
    for d, hit in zip(dirs, hits):
        if hit is None:
            out.append(None); off.append(np.nan)
            continue
        t0 = (np.asarray(hit) - cam_a.C) @ d
        t = t0 + np.linspace(-args.reach, args.reach, 49)
        line = cam_b.project(cam_a.C[None] + t[:, None] * d[None])[0]
        best = None
        for k in range(len(t) - 1):
            u, sin = segment_hits(line[k], line[k + 1], poly_b)
            for uu, ss in zip(u, sin):
                tt = t[k] + uu * (t[k + 1] - t[k])
                if ss > 0.25 and (best is None or abs(tt - t0) < abs(best - t0)):
                    best = tt
        if best is None:
            out.append(None); off.append(np.nan)
        else:
            out.append(cam_a.C + best * d)
            off.append(best - t0)
    ok = [p is not None for p in out]
    pts = np.array([p for p in out if p is not None])
    off = np.array(off)
    skin = np.array([h for h, good in zip(hits, ok) if good])
    gap = np.linalg.norm(pts - skin, axis=1) * np.sign(off[ok]) * 1000
    print(f"{args.feature}: {len(pts)} of {len(out)} points triangulated from {args.a} and {args.b}")
    print(f"  the skin as built lies {np.abs(gap).mean():.1f} mm (mean), {np.abs(gap).max():.1f} mm (worst) from the outline; "
          f"along the rays of {args.a}: mean {gap.mean():+.1f} mm (+ = the outline is beyond the skin)")
    lo, hi = pts.min(0), pts.max(0)
    print(f"  s {lo[0]:.3f} to {hi[0]:.3f}, w {lo[1]:.3f} to {hi[1]:.3f}, h {lo[2]:.3f} to {hi[2]:.3f}")
    if args.check:
        tc = traces[f"{args.feature}.{args.check}"]
        cam_c, px_c = view_of(tc)
        poly_c = np.vstack([px_c, px_c[0]]) if tc.get("closed") else px_c
        proj, depth = cam_c.project(pts)
        d = distance_to_polyline(proj, poly_c) * depth / cam_c.f * 1000
        print(f"  in {args.check}: the triangulated outline lies {d.mean():.1f} mm (mean), {d.max():.1f} mm (worst) from the trace there")
        proj_s = cam_c.project(skin)[0]
        ds = distance_to_polyline(proj_s, poly_c) * depth / cam_c.f * 1000
        print(f"  in {args.check}: the same points taken on the skin as built: {ds.mean():.1f} mm (mean), {ds.max():.1f} mm (worst)")
    if args.write:
        done = json.loads(CURVES.read_text()) if CURVES.exists() else {}
        done[args.write] = {"closed": bool(ta.get("closed", False)), "views": [args.a, args.b], "points": np.round(pts, 4).tolist()}
        CURVES.write_text(json.dumps(done, separators=(",", ":")) + "\n")
        print(f"  wrote {args.write} to {CURVES}")


if __name__ == "__main__":
    main()
