"""Compare the emitted painted shell to independent side, plan and front readings.

Usage: python tools/rb17/check_nose.py DUMP [--out DIRECTORY]
The camera and its scale are fixed for every revision. The envelope at each
image row/column is an intersection with projected triangle edges, so upper
and lower edges cannot be exchanged to obtain a smaller error.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import ImageDraw
from photo import camera_of, crop

HERE = Path(__file__).resolve().parent
READINGS = json.loads((HERE / "front-landmarks.json").read_text())
VIEWS = [
    ("noseSide004", "side", 1, min, [970, 4230, 1260, 4460]),
    ("shellSide004", "side", 1, min, [935, 4200, 1275, 4490]),
    ("keelSide004", "side", 1, min, [950, 4250, 1450, 4820]),
    ("shellPlan005", "plan", 1, min, [1260, 4050, 2360, 6400]),
    ("shellFront001", "front", 0, max, [2530, 3290, 5510, 3765]),
]


def forebody_edges(dump, painted=True):
    obj = next(o for o in json.loads((dump / "mesh.json").read_text())["objects"] if o["name"] == "forebody")
    buf = (dump / "mesh.bin").read_bytes()
    p = np.frombuffer(buf, "<f4", obj["vertices"] * 3, obj["positions"]).reshape(-1, 3)
    f = np.frombuffer(buf, "<u4", obj["triangles"] * 3, obj["indices"]).reshape(-1, 3)
    zone = np.frombuffer(buf, "u1", obj["vertices"], obj["zones"])
    f = f[p[f, 0].min(axis=1) < -2.14]
    if painted:
        f = f[np.all(zone[f] == 0, axis=1)]
    edges = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    return p, np.unique(np.sort(edges, axis=1), axis=0)


def envelope(px, edges, axis, values, extreme):
    a, b = px[edges[:, 0]], px[edges[:, 1]]
    result = []
    for value in values:
        crosses = (a[:, axis] > value) != (b[:, axis] > value)
        aa, bb = a[crosses], b[crosses]
        if len(aa) == 0:
            result.append(np.nan)
            continue
        u = (value - aa[:, axis]) / (bb[:, axis] - aa[:, axis])
        result.append(extreme(aa[:, 1 - axis] + u * (bb[:, 1 - axis] - aa[:, 1 - axis])))
    return np.asarray(result)


def check(dump, out=None):
    p, painted = forebody_edges(dump)
    _, combined = forebody_edges(dump, painted=False)
    result = {}
    for key, view, axis, extreme, rect in VIEWS:
        cam, _ = camera_of(view)
        edges = combined if key in ("noseSide004", "keelSide004") else painted
        obs = np.asarray(READINGS[key]["points"])
        if key == "shellPlan005":
            obs = obs[:, ::-1]
        px = cam.project(p)[0]
        line = envelope(px, edges, axis, obs[:, axis], extreme)
        err = line - obs[:, 1 - axis]
        result[key] = dict(pixels=np.round(err, 2).tolist(), worstPx=round(max(abs(err)), 2))
        print(f"{key}: native pixels, model minus image {np.round(err, 1).tolist()}")
        if out is None:
            continue
        out.mkdir(parents=True, exist_ok=True)
        im, _, scale = crop(view, rect, 1000 if view != "plan" else 620, 0)
        draw = ImageDraw.Draw(im)
        along = np.linspace(min(obs[:, axis]), max(obs[:, axis]), 220)
        across = envelope(px, edges, axis, along, extreme)
        curve = np.column_stack((along, across)) if axis == 0 else np.column_stack((across, along))
        native = lambda points: (points - rect[:2]) * scale
        draw.line([tuple(q) for q in native(curve)], fill=(8, 222, 239), width=2)
        for x, y in native(obs):
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 122, 40))
        im.save(out / f"{key}-silhouette.png")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dump", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    check(args.dump, args.out)
