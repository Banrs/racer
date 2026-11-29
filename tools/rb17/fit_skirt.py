"""Refit the skirt (brow lip, cheek, leg, fender roll and wall) for fair surfaces, and carry its top along with the deck.

usage: python tools/rb17/fit_skirt.py [--flank 8] [--brow 2] [--corner 1] [--lam 0.08] [--no-write]

Works from the station grid that fit_fore.py cut from the earlier car R57 (out/fit/fore_fit.npz, key `grid`:
stations along the plan silhouette x rows down the roll and wall x [s, w, h]). Two things are done to it:
  1. The deck is no longer R57's: it was corrected to the photographs (fit_deck.py), by up to 40 mm on the nose.
     The same correction (out/fit/deck_loft.npz, `corr`) lifts the skirt's roll rows, fading out down the wall, so
     the skirt's top row is the deck's edge again.
  2. The B-spline net is fitted with more smoothing along the car on the flank and the brow than at the front
     corner, where the lamp, cheek and leg change shape quickly. R57's lumps along the flank are what goes.
Rewrites the `skirt:` and `lipReturn:` lines of fitdata.js; the lip's return is moved with the skirt's last row.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from fit_fore import SKIRT, bspline_design, difference, num  # noqa: E402

OUT = HERE / "out" / "fit"
TARGET = ROOT / "src" / "world" / "cars" / "rb17" / "fitdata.js"


def bilinear(gs, gw, field, s, w):
    fs = np.clip((s - gs[0]) / (gs[1] - gs[0]), 0, len(gs) - 1.001)
    fw = np.clip((np.abs(w) - gw[0]) / (gw[1] - gw[0]), 0, len(gw) - 1.001)
    i, j = np.floor(fs).astype(int), np.floor(fw).astype(int)
    a, b = fs - i, fw - j
    return (field[i, j] * (1 - a) * (1 - b) + field[i + 1, j] * a * (1 - b) + field[i, j + 1] * (1 - a) * b + field[i + 1, j + 1] * a * b)


def fit_net(grid, n_t, n_p, lam_t, lam_p, weight_t):
    t = np.linspace(0, 1, grid.shape[0])
    p = np.linspace(0, 1, grid.shape[1])
    bt, bp = bspline_design(t, n_t), bspline_design(p, n_p)
    dt, dp = difference(n_t, 2), difference(n_p, 2)
    # weight of each second difference along t, taken at its middle control point
    wt = weight_t(np.linspace(0, 1, n_t)[1:-1])
    at = np.linalg.solve(bt.T @ bt + lam_t * (dt.T @ (wt[:, None] * dt)), bt.T)
    ap = np.linalg.solve(bp.T @ bp + lam_p * (dp.T @ dp), bp.T)
    net = np.einsum("ai,ijc,bj->abc", at, grid, ap)
    back = np.einsum("ia,abc,jb->ijc", bt, net, bp)
    return net, back


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--lam", type=float, default=0.08)
    cli.add_argument("--brow", type=float, default=3.0)
    cli.add_argument("--corner", type=float, default=1.5)
    cli.add_argument("--flank", type=float, default=7.0)
    cli.add_argument("--no-write", action="store_true")
    args = cli.parse_args()
    old = np.load(OUT / "fore_fit.npz")
    grid, old_net, old_rnet = old["grid"].copy(), old["net"], old["rnet"]
    loft = np.load(OUT / "deck_loft.npz")
    rows = grid.shape[1]
    roll = SKIRT["roll_rows"]
    # 1. carry the roll along with the corrected deck
    fade = np.ones(rows)
    tail = 12
    fade[roll:roll + tail] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(tail) + 1) / (tail + 1))
    fade[roll + tail:] = 0.0
    lift = bilinear(loft["corr_s"], loft["corr_w"], loft["corr"], grid[:, 0, 0], grid[:, 0, 1])
    grid[:, :, 2] += lift[:, None] * fade[None, :]
    print(f"top row lifted by {lift.min() * 1000:+.1f} to {lift.max() * 1000:+.1f} mm (most at the nose)")

    # 2. smoothing along the car by region: t runs from the nose tip aft along the plan silhouette
    def weight(t):
        brow = 1 - np.clip((t - 0.24) / 0.08, 0, 1)
        flank = np.clip((t - 0.54) / 0.08, 0, 1)
        return args.corner + (args.brow - args.corner) * brow + (args.flank - args.corner) * flank

    net, fitted = fit_net(grid, SKIRT["nt"], SKIRT["np"], args.lam, 0.004, weight)
    err = np.linalg.norm(fitted - grid, axis=2) * 1000
    t = np.linspace(0, 1, grid.shape[0])
    for label, sel in (("brow", t < 0.28), ("corner", (t >= 0.28) & (t < 0.58)), ("flank", t >= 0.58)):
        e = err[sel]
        print(f"  {label:7s} against the lifted R57 stations: rms {np.sqrt((e ** 2).mean()):.2f} mm, 95 % {np.percentile(e, 95):.2f}, worst {e.max():.1f}")
    # how wavy is the flank's wall along the car: second differences of w along t on the wall rows
    wall = fitted[t >= 0.58][:, roll + 4:, 1]
    raw = grid[t >= 0.58][:, roll + 4:, 1]
    print(f"  flank wall waviness (rms second difference of w along the car, mm): stations {np.sqrt((np.diff(raw, 2, axis=0) ** 2).mean()) * 1000:.3f}, fitted {np.sqrt((np.diff(wall, 2, axis=0) ** 2).mean()) * 1000:.3f}")

    # the lip's return hangs from the skirt's last row
    rnet = old_rnet + (net[:, -1] - old_net[:, -1])[:, None, :]
    rnet[:, 0] = net[:, -1]
    if args.no_write:
        return
    lines = TARGET.read_text(encoding="utf-8").split("\n")
    out = []
    for ln in lines:
        if re.match(r"\s*skirt:", ln):
            out.append(f"  skirt: {{ nt: {net.shape[0]}, np: {net.shape[1]}, rollRows: {SKIRT['roll_rows']}, wallRows: {SKIRT['wall_rows']}, c: {num(net, 5)} }},")
        elif re.match(r"\s*lipReturn:", ln):
            out.append(f"  lipReturn: {{ nt: {rnet.shape[0]}, np: {rnet.shape[1]}, c: {num(rnet, 5)} }},")
        else:
            out.append(ln)
    TARGET.write_text("\n".join(out), encoding="utf-8", newline="\n")
    np.savez(OUT / "skirt_fit.npz", net=net, rnet=rnet, grid=grid)
    print(f"updated {TARGET} ({TARGET.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
