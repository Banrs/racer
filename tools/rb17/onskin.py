"""Lay a line traced in one photograph onto the generator's skin.

usage: python tools/rb17/onskin.py FEATURE VIEW [--n 400] [--check VIEW,VIEW] [--write NAME]

Every traced pixel is a ray; where it meets the forebody's upper skin (deckray.mjs) is the line's point. This is
for features that lie in the skin (the lamp's outline, a shut-line) once the skin itself has been checked there.
--check projects the result into other photographs and reports the distance to the trace of the same feature.
Results are for the right-hand side: [s, w, h] points in tools/rb17/photo-curves.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tri  # noqa: E402
from measure import CURVES, resample  # noqa: E402

OUT = HERE / "out"


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("feature")
    cli.add_argument("view")
    cli.add_argument("--n", type=int, default=400)
    cli.add_argument("--check", default="")
    cli.add_argument("--write", default="")
    args = cli.parse_args()
    traces = json.loads((OUT / "traces.json").read_text())
    trace = traces[f"{args.feature}.{args.view}"]
    cam, px = tri.view_of(trace)
    closed = trace.get("closed", False)
    step = np.linalg.norm(np.diff(px, axis=0), axis=1).sum() / args.n
    px = resample(px, step, closed=closed)
    hits = tri.skin_hits(cam.C, cam.ray(px))
    pts = np.array([h for h in hits if h is not None])
    print(f"{args.feature} from {args.view}: {len(pts)} of {len(hits)} points on the skin; "
          f"s {pts[:, 0].min():.3f} to {pts[:, 0].max():.3f}, w {pts[:, 1].min():.3f} to {pts[:, 1].max():.3f}, h {pts[:, 2].min():.3f} to {pts[:, 2].max():.3f}")
    for v in [c for c in args.check.split(",") if c]:
        other = traces[f"{args.feature}.{v}"]
        cam_c, px_c = tri.view_of(other)
        poly = np.vstack([px_c, px_c[0]]) if other.get("closed") else px_c
        proj, depth = cam_c.project(pts)
        inside = (proj[:, 0] > px_c[:, 0].min() - 40) & (proj[:, 0] < px_c[:, 0].max() + 40) & (proj[:, 1] > px_c[:, 1].min() - 40) & (proj[:, 1] < px_c[:, 1].max() + 40)
        d = tri.distance_to_polyline(proj[inside], poly) * depth[inside] / cam_c.f * 1000
        k = int(np.argmax(d))
        print(f"  against the trace in {v}: {inside.sum()} points, mean {d.mean():.1f} mm, worst {d[k]:.1f} mm at s {pts[inside][k, 0]:.2f} w {pts[inside][k, 1]:.2f}")
    if args.write:
        done = json.loads(CURVES.read_text()) if CURVES.exists() else {}
        done[args.write] = {"closed": bool(closed), "views": [args.view], "points": np.round(pts, 4).tolist()}
        CURVES.write_text(json.dumps(done, separators=(",", ":")) + "\n")
        print(f"  wrote {args.write} to {CURVES}")


if __name__ == "__main__":
    main()
