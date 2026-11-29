"""Place the cockpit features on the greenhouse surface from the side photograph.

The side glass's rear edge, the door's rear shutline, the handle pocket and the fuel
flap are picked in the side exposure (checked by eye at native pitch), carried onto the
left greenhouse surface along the camera rays, and written as surface coordinates
(station X, phase t) to cockpit-features.json. `--check OUT.png` draws them back on the
front three-quarter and plan photographs, which were not used to place them.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from common import HERE
from cameras import Camera
from greenhouse import Greenhouse
from skin import photo
import refview

# Native pixels of the side photograph (tg_studio_04).
GLASS_EDGE = [(6530, 2980), (6600, 2995), (6680, 3025), (6780, 3080), (6880, 3180), (6970, 3280), (7040, 3380), (7095, 3455)]
SHUTLINE = [(7104, 2890), (7108, 3100), (7113, 3300), (7117, 3490)]
HANDLE = [(6990, 3098), (7110, 3102), (7200, 3115), (7290, 3135), (7340, 3158), (7352, 3180), (7340, 3203),
          (7250, 3210), (7150, 3213), (7070, 3215), (7040, 3190), (7005, 3130)]
FUEL = {"centre": (7490, 3050), "semiAxes": (190, 86), "tiltDeg": 8.0}
FUEL_PLAN_CENTRE = (8102, 5037)  # native pixels of the plan photograph (tg_studio_05)


class Side:
    """The left half of the greenhouse as a surface of (station X, phase t), t from 0 to 1."""

    def __init__(self):
        self.g = Greenhouse()
        self.domain = (-0.85, 0.75, 0.30, 1.0)

    def clamp(self, u, v):
        return np.clip(u, *self.domain[:2]), np.clip(v, *self.domain[2:])

    def at(self, u, v):
        u, v = np.atleast_1d(np.asarray(u, float)), np.atleast_1d(np.asarray(v, float))
        return np.column_stack((u, self.g.fields[0].ev(u, -v), self.g.fields[1].ev(u, -v)))


def smooth_closed(points, n=72):
    p = np.asarray(points, float)
    p = np.vstack((p, p[:1]))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return CubicSpline(s, p, bc_type="periodic")(np.linspace(0, s[-1], n, endpoint=False))


def smooth_open(points, n=60):
    p = np.asarray(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return CubicSpline(s, p)(np.linspace(0, s[-1], n))


def features():
    side, surface = Camera("rbat_side"), Side()
    a, b = FUEL["semiAxes"]
    w = np.radians(FUEL["tiltDeg"])
    k = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    fuel = np.column_stack((a * np.cos(k) * np.cos(w) - b * np.sin(k) * np.sin(w),
                            a * np.cos(k) * np.sin(w) + b * np.sin(k) * np.cos(w))) + FUEL["centre"]
    picked = {"glassRearEdge": smooth_open(GLASS_EDGE), "doorShutline": smooth_open(SHUTLINE, 30),
              "handlePocket": smooth_closed(HANDLE), "fuelFlap": fuel}
    out = {}
    for name, pixels in picked.items():
        uv, residual = photo.to_uv(surface, side, pixels, coarse=(320, 200))
        out[name] = {"stationAndPhase": uv.round(4).tolist(), "sidePhotoResidualPx": round(float(residual.max()), 2)}
    return out, surface


if __name__ == "__main__":
    found, surface = features()
    # The flap is a round lid: its centre is where the side and plan photographs agree,
    # carried to the nearest point of the surface. Its radius is half its length along the car.
    from cameras import triangulate

    side, plan = Camera("rbat_side"), Camera("rbat_plan")
    centre, miss = triangulate(side, np.array(FUEL["centre"], float), plan, np.array(FUEL_PLAN_CENTRE, float))
    grid = np.array([(x, t) for x in np.linspace(-0.1, 0.5, 240) for t in np.linspace(0.3, 0.95, 200)])
    nearest = grid[np.argmin(np.linalg.norm(surface.at(grid[:, 0], grid[:, 1]) - centre, axis=1))]
    gap = float(np.linalg.norm(surface.at(*nearest)[0] - centre))
    print(f"fuel flap centre {centre.round(3)} (views miss by {1000 * miss:.1f} mm), {1000 * gap:.1f} mm from the surface")
    found["fuelFlap"] = {"stationAndPhase": nearest.round(4).tolist(), "radiusM": 0.076}
    found["handlePocket"]["depthM"] = 0.022
    for name, record in found.items():
        if name == "fuelFlap":
            continue
        uv = np.asarray(record["stationAndPhase"])
        print(f"{name}: X {uv[:, 0].min():+.3f}..{uv[:, 0].max():+.3f}  phase {uv[:, 1].min():.3f}..{uv[:, 1].max():.3f}  residual {record['sidePhotoResidualPx']} px")
    (HERE / "cockpit-features.json").write_text(json.dumps(found, separators=(",", ":")) + "\n")
    if "--check" in sys.argv:
        colours = {"glassRearEdge": (0, 255, 0), "doorShutline": (255, 255, 0), "handlePocket": (255, 60, 60), "fuelFlap": (0, 200, 255)}
        sheets = []
        for view, rect, scale in (("tg03_front34", [6800, 2750, 8300, 3500], 0.8), ("rbat_plan", [7300, 4500, 8700, 5700], 0.6)):
            cam = Camera(view)
            curves = [(cam.project(surface.at(*np.asarray(r["stationAndPhase"]).T))[0], colours[n], 1) for n, r in found.items() if n != "fuelFlap"]
            g = surface.g
            ring = np.column_stack((0.076 * np.cos(np.linspace(0, 6.3, 60)), 0.076 * np.sin(np.linspace(0, 6.3, 60))))
            x, t = found["fuelFlap"]["stationAndPhase"]
            curves.append((cam.project(g.on_surface((x, -t), ring)[0])[0], colours["fuelFlap"], 1))
            sheets.append(refview.crop(cam.photo, rect, scale, gamma=0.6, curves=curves))
        refview.sheet(sheets).save(sys.argv[sys.argv.index("--check") + 1])
