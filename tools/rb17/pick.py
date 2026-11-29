"""What is at a pixel of a QA view: position, normal and the nearest triangles of the dump.

usage: python tools/rb17/pick.py VIEW X Y [X Y ...] [--width 1200]
X, Y are pixel coordinates in a panel rendered at --width (the default panel width of render.py).
"""

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render  # noqa: E402
import scan  # noqa: E402

ZONE = {0: "PAINT", 1: "ACCENT", 2: "CARBON", 3: "GLASS", 4: "HEADLIGHT", 8: "METAL", 12: "TRIM", 19: "CHROME"}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("view")
    cli.add_argument("xy", type=int, nargs="+")
    cli.add_argument("--width", type=int, default=1200)
    args = cli.parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    render.load_dump(HERE / "out" / "dump", scene)
    cam, rect = render.view_camera(args.view)
    geo = render.passes.render(scene, cam, rect, args.width / (rect[2] - rect[0]))
    soup = scan.load_dump()
    centres = soup.verts[soup.tris].mean(1)
    for x, y in np.asarray(args.xy).reshape(-1, 2):
        if not geo["hit"][y, x]:
            print(f"({x}, {y}): nothing")
            continue
        p, n = geo["P"][y, x], geo["N"][y, x]
        near = np.argsort(np.linalg.norm(centres - p, axis=1))[:3]
        what = ", ".join(f"{soup.names[soup.owner[k]]}/{ZONE.get(int(soup.zones[k]), soup.zones[k])}" for k in near)
        print(f"({x}, {y}): s {p[0]:+.4f} w {p[1]:+.4f} h {p[2]:.4f}  n [{n[0]:+.2f} {n[1]:+.2f} {n[2]:+.2f}]  {what}")


if __name__ == "__main__":
    main()
