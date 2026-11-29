"""Reshape the prior between the engine cover and the haunch into the flow channel of the reference car.

usage: python tools/rb17/skin/channel.py        (reads prior.v4.json, writes prior.json)

Behind the cockpit the painted deck between the carbon engine cover (the sill rail) and the haunch's gilled wall
(banks.js wallFoot) was one even slope of about 45 degrees: the top read wide from behind (008). On the car the
cover's flank drops steeply from the carbon edge onto a flat floor that runs between it and the gilled wall back into
the rear suspension bay: the floor's height is that of the seam D1 (the bankFoot rail, 0.57 falling to 0.55), and the
bay's rim, read from 005 and 008 together, sits at that height at its front. In plan (005) the floor is the bright
band beside the carbon edge; the flank is near vertical at the front, so hidden from above, and lies back to about
45 degrees where it meets the bay's inboard rim.

The flank itself is the bank "cover" of banks.js (rising inboard from its foot to the carbon edge); here the prior is
given the same section so the field under the bank is the flat floor.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "prior.v4.json"
DST = HERE / "prior.json"


def sstep5(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * t * (t * (t * 6 - 15) + 10)


def ease(u):
    u = np.asarray(u, float)
    return np.where(u <= 0, 0.0, np.where(u >= 1, u - .5, u ** 4 * (u * u - 3 * u + 2.5)))


def ramp(t, a, b):
    return 2 * a * ease((t + a) / (2 * a)) - 2 * b * ease((t - 1 + b) / (2 * b))


# Foot of the cover's flank in plan: close outside the carbon edge at the front, out to the bay's inboard rim at
# its tip (rearBayFit 1.01..1.05, w 0.43..0.39). Mirrors COVER_FOOT in banks.js.
COVER_FOOT = np.array([[.25, .500], [.35, .488], [.45, .470], [.60, .450], [.75, .438], [.90, .430], [1.02, .428],
                       [1.20, .428]])
WALL_FOOT = np.array([[.20, .571], [.50, .571], [.76, .568], [.98, .578], [1.18, .598]])
A, B = .25, .35          # rounding of the flank's foot and of its top (banks.js cover.a, .b)


def main():
    P = json.loads(SRC.read_text())
    G = P["grid"]; ns, nw, s0, d, unit = G["ns"], G["nw"], G["s0"], G["d"], G["unit"]
    H = np.asarray(G["h"], float).reshape(ns, nw) * unit
    M = np.asarray(G["mask"]).reshape(ns, nw)
    rails = {r["name"]: np.asarray(r["pts"], float) for r in P["rails"]}
    sill, seam = rails["sill"], rails["bankFoot"]
    sill = sill[np.argsort(sill[:, 0])]; seam = seam[np.argsort(seam[:, 0])]
    gs = s0 + d * np.arange(ns); gw = d * np.arange(nw)
    S, W = np.meshgrid(gs, gw, indexing="ij")
    ws = np.interp(S, sill[:, 0], sill[:, 1]); hs = np.interp(S, sill[:, 0], sill[:, 2])
    floor = np.interp(S, seam[:, 0], seam[:, 2]) + .004
    foot = np.interp(S, COVER_FOOT[:, 0], COVER_FOOT[:, 1])
    wall = np.interp(S, WALL_FOOT[:, 0], WALL_FOOT[:, 1])
    t = (foot - W) / np.maximum(foot - ws, .02)
    target = floor + (hs - floor) * ramp(t, A, B)
    k = sstep5(.22, .38, S) * (W > ws + .002) * (1 - sstep5(wall - .035, wall, W)) * (M == 2)
    new = H + (target - H) * k
    changed = k > 0
    print(f"cells changed {changed.sum()}, mean |dh| {np.abs(new - H)[changed].mean() * 1000:.1f} mm, "
          f"max {np.abs(new - H).max() * 1000:.1f} mm")
    for s in (.35, .5, .65, .8, .95):
        i = int(round((s - s0) / d)); row = " ".join(f"{new[i, j]:.3f}" for j in range(12, 52, 4))
        print(f"  s {s:.2f}: w .15..: {row}")
    G["h"] = np.rint(new / unit).astype(int).ravel().tolist()
    DST.write_text(json.dumps(P))
    print(f"wrote {DST.name}")


if __name__ == "__main__":
    main()
