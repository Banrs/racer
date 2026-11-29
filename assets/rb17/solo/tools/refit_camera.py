"""Test and refit a calibrated camera against control points that do not depend on it.

Control points are features located in the two near-orthographic photographs (side and
plan) and so known in 3D, with the pixel where each appears in the view under test.
"Keep" points hold regions where the existing fit is trusted at their present
projections. The refit adjusts pose and focal length only.
"""

import copy
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cameras import Camera


def adjusted(cam, p):
    """A copy of cam turned by rotation vector p[:3], moved by p[3:6] and zoomed by exp(p[6])."""
    new = copy.copy(cam)
    new.R = Rotation.from_rotvec(p[:3]).as_matrix() @ cam.R
    new.C = cam.C + p[3:6]
    new.f = cam.f * np.exp(p[6])
    return new


def refit(cam, points, pixels, weights, keep, keep_weight=1.0):
    keep_px = cam.project(keep)[0]

    def residual(p):
        new = adjusted(cam, p)
        a = (new.project(points)[0] - pixels) * weights[:, None]
        b = (new.project(keep)[0] - keep_px) * keep_weight
        return np.concatenate((a.ravel(), b.ravel()))

    result = least_squares(residual, np.zeros(7), x_scale=[1e-3, 1e-3, 1e-3, 0.05, 0.05, 0.05, 0.01])
    return adjusted(cam, result.x), result.x
