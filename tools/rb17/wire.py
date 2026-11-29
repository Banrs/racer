"""Plan-view wireframe of the dump's triangles, coloured by zone, for checking trims and seams.

usage: python tools/rb17/wire.py S0 S1 W0 W1 [--ppm 4000] [--objects REGEX] [--out FILE.png] [--side s|w]
--side s: look along w instead (s across, h up; the box is then S0 S1 H0 H1 and --slab W0 W1 limits the depth).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan  # noqa: E402

COLOURS = {0: (235, 80, 80), 2: (150, 150, 160), 3: (80, 200, 255), 4: (255, 230, 60), 8: (170, 120, 255)}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("box", type=float, nargs=4)
    cli.add_argument("--ppm", type=float, default=4000.0)
    cli.add_argument("--objects", default="forebody")
    cli.add_argument("--side", default=None)
    cli.add_argument("--slab", type=float, nargs=2, default=None)
    cli.add_argument("--out", type=Path, default=HERE / "out" / "wire.png")
    args = cli.parse_args()
    d = scan.load_dump()
    m = d.select(args.objects)
    tri, zone = d.tris[m], d.zones[m]
    p = d.verts[tri]
    ia, ib = (0, 2) if args.side else (0, 1)
    a0, a1, b0, b1 = args.box
    c = p.mean(1)
    keep = (c[:, ia] > a0) & (c[:, ia] < a1) & (c[:, ib] > b0) & (c[:, ib] < b1)
    if args.slab:
        keep &= (c[:, 1] > args.slab[0]) & (c[:, 1] < args.slab[1])
    W, H = round((a1 - a0) * args.ppm), round((b1 - b0) * args.ppm)
    im = Image.new("RGB", (W, H), (12, 14, 18))
    draw = ImageDraw.Draw(im)
    px = lambda q: ((q[ia] - a0) * args.ppm, (b1 - q[ib]) * args.ppm)
    for t, z in zip(p[keep], zone[keep]):
        col = COLOURS.get(int(z), (120, 255, 120))
        draw.line([px(t[0]), px(t[1]), px(t[2]), px(t[0])], fill=col, width=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    im.save(args.out)
    print(f"{keep.sum()} triangles -> {args.out} {im.size}")


if __name__ == "__main__":
    main()
