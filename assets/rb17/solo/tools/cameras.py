"""Calibrated publisher cameras: project vehicle-space points to native photo pixels and back.

Vehicle space is metres, X aft, Y right, Z up. Pixel coordinates are native
top-left coordinates of the publisher original named by the camera record.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
REGISTRY = json.loads((HERE / "photo-cameras.json").read_text())


class Camera:
    def __init__(self, name):
        record = REGISTRY["cameras"][name]
        self.name = name
        self.photo = record["photo"]
        self.size = tuple(record["native"])
        self.f = float(record["focalPixels"])
        self.c = np.asarray(record["principalPoint"], float)
        self.R = np.asarray(record["cameraToWorld"], float)  # columns: right, up, back
        self.C = np.asarray(record["location"], float)

    def to_camera(self, points):
        return (np.asarray(points, float) - self.C) @ self.R

    def project(self, points):
        """World points (..., 3) to native pixels (..., 2) and depth along the view axis."""
        p = self.to_camera(points)
        depth = -p[..., 2]
        u = self.c[0] + self.f * p[..., 0] / depth
        v = self.c[1] - self.f * p[..., 1] / depth
        return np.stack((u, v), axis=-1), depth

    def ray(self, pixels):
        """Native pixels (..., 2) to world ray directions (unit) from the camera centre."""
        px = np.asarray(pixels, float)
        d = np.stack(
            (
                (px[..., 0] - self.c[0]) / self.f,
                -(px[..., 1] - self.c[1]) / self.f,
                -np.ones(px.shape[:-1]),
            ),
            axis=-1,
        )
        d = d @ self.R.T
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def on_plane(self, pixels, axis, value):
        """Intersect pixel rays with the plane {axis = value}; axis is 0, 1 or 2."""
        d = self.ray(pixels)
        t = (value - self.C[axis]) / d[..., axis]
        return self.C + t[..., None] * d

    def pixels_per_metre(self, point):
        return self.f / self.project(point)[1]


def triangulate(cam_a, px_a, cam_b, px_b):
    """Midpoint of the common perpendicular of two pixel rays, and their miss distance."""
    da, db = cam_a.ray(px_a), cam_b.ray(px_b)
    w = cam_a.C - cam_b.C
    a, b, c = (da * da).sum(-1), (da * db).sum(-1), (db * db).sum(-1)
    d, e = (da * w).sum(-1), (db * w).sum(-1)
    den = a * c - b * b
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    pa = cam_a.C + s[..., None] * da
    pb = cam_b.C + t[..., None] * db
    return (pa + pb) / 2, np.linalg.norm(pa - pb, axis=-1)


def window(name):
    view, rect = REGISTRY["windows"][name]
    return Camera(view), rect
