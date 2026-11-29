"""Run the photo traces listed in lines/trace-spec.json and store them in lines/traces.json.

usage: run_traces.py [name-prefix ...] [--sheets DIR]
Each spec entry: camera, seeds (native pixels), optional mode/corridor/sigma/snap/closed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from common import LINES
import refview
import trace
from cameras import Camera


def run(prefixes, sheets):
    spec = json.loads((LINES / "trace-spec.json").read_text())
    path = LINES / "traces.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    for name, entry in spec.items():
        if prefixes and not any(name.startswith(p) for p in prefixes):
            continue
        cam = Camera(entry["camera"])
        options = {k: entry[k] for k in ("mode", "corridor", "sigma", "snap", "smoothing", "refine", "gamma") if k in entry}
        closed = entry.get("closed", False)
        points, quality = trace.follow(cam.photo, entry["seeds"], closed=closed, waypoints=closed or entry.get("waypoints", False), **options)
        line = LineString(points).simplify(0.25)
        kept = np.asarray(line.coords)
        done[name] = {"camera": entry["camera"], "closed": closed, "points": kept.round(2).tolist()}
        kink = np.abs(np.diff(points, 2, axis=0)).max() if len(points) > 2 else 0.0
        print(f"{name}: {len(points)} samples -> {len(kept)} kept, edge strength {quality:.2f}, worst kink {kink:.1f} px")
        if sheets:
            sheets.mkdir(parents=True, exist_ok=True)
            lo, hi = points.min(0) - 60, points.max(0) + 60
            scale = min(1.0, 1240 / (hi[0] - lo[0]), 1000 / (hi[1] - lo[1]))
            grid = 100 if scale > 0.8 else 250 if scale > 0.3 else 500
            image = refview.crop(cam.photo, [*lo, *hi], scale, grid=grid, curves=[(points, (0, 255, 0), 1)],
                                 marks=[(s, (255, 60, 60), "") for s in entry["seeds"]])
            image.save(sheets / f"{name}.png")
    path.write_text(json.dumps(done, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefixes", nargs="*")
    cli.add_argument("--sheets", type=Path)
    args = cli.parse_args()
    run(args.prefixes, args.sheets)
