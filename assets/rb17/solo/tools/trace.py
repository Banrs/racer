"""Trace feature lines in the publisher originals at native pixel pitch.

A trace is steered by a few seed points given in native pixels. Between seeds the
path follows the strongest image edge (or the darkest or brightest ridge) inside a
corridor around the seed polyline, then every sample is refined to sub-pixel
position across the feature.
"""

import numpy as np
from scipy import ndimage
from scipy.interpolate import splev, splprep
from skimage.graph import route_through_array

import refview


def _luminance(rgb):
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def response(name, rect, mode="edge", sigma=1.5, gamma=1.0):
    """Feature strength on a native crop: gradient magnitude, or a dark/bright ridge.

    gamma below one lifts the shadows first, for edges between two dark surfaces.
    """
    x0, y0, x1, y1 = rect
    lum = _luminance(refview.pixels(name)[y0:y1, x0:x1].astype(np.float32))
    if gamma != 1.0:
        lum = 255.0 * (lum / 255.0) ** gamma
    if mode == "edge":
        gx = ndimage.gaussian_filter(lum, sigma, order=(0, 1))
        gy = ndimage.gaussian_filter(lum, sigma, order=(1, 0))
        return np.hypot(gx, gy), gx, gy
    # A ridge is where the smoothed image departs from its wider surroundings.
    fine = ndimage.gaussian_filter(lum, sigma)
    wide = ndimage.gaussian_filter(lum, sigma * 3.0)
    ridge = (wide - fine) if mode == "dark" else (fine - wide)
    ridge = np.maximum(ridge, 0.0)
    gx = ndimage.gaussian_filter(ridge, 1.0, order=(0, 1))
    gy = ndimage.gaussian_filter(ridge, 1.0, order=(1, 0))
    return ridge, gx, gy


def _corridor(shape, seeds, width):
    mask = np.ones(shape, bool)
    for a, b in zip(seeds[:-1], seeds[1:]):
        n = int(max(abs(b - a).max(), 1)) + 1
        line = np.linspace(a, b, n).round().astype(int)
        ok = (
            (line[:, 0] >= 0)
            & (line[:, 0] < shape[1])
            & (line[:, 1] >= 0)
            & (line[:, 1] < shape[0])
        )
        mask[line[ok, 1], line[ok, 0]] = False
    return ndimage.distance_transform_edt(mask) <= width


def smooth(points, spacing=4.0, smoothing=0.6, closed=False):
    """Resample a polyline through a smoothing spline. smoothing is RMS pixels allowed."""
    p = np.asarray(points, float)
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]
    p = p[keep]
    if closed and np.linalg.norm(p[0] - p[-1]) > 1e-6:
        p = np.vstack((p, p[0]))
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    tck, _ = splprep(p.T, u=length, s=len(p) * smoothing**2, per=closed, k=3)
    n = max(8, int(length[-1] / spacing) + 1)
    u = np.linspace(0, length[-1], n)
    return np.column_stack(splev(u, tck))


def follow(name, seeds, mode="edge", sigma=2.0, corridor=45, snap=18, refine=6,
           spacing=4.0, smoothing=0.6, closed=False, waypoints=False, gamma=1.0):
    """Return an (N, 2) native-pixel polyline along the feature steered by the seeds."""
    seeds = np.asarray(seeds, float)
    if closed:
        seeds = np.vstack((seeds, seeds[0]))
    margin = corridor + 12
    x0, y0 = np.floor(seeds.min(0)).astype(int) - margin
    x1, y1 = np.ceil(seeds.max(0)).astype(int) + margin
    w, h = refview.photo(name).size
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    strength, gx, gy = response(name, (x0, y0, x1, y1), mode, sigma, gamma)
    local = seeds - [x0, y0]
    inside = _corridor(strength.shape, local, corridor)
    scale = np.percentile(strength[inside], 99.5) + 1e-6
    cost = 1.0 / (0.02 + np.clip(strength / scale, 0, 1)) ** 2
    cost[~inside] = 1e6
    # Interior seeds only shape the corridor. The two ends are snapped to the feature.
    ends = [local[0], local[-1]] if not waypoints else list(local)
    snapped = []
    for sx, sy in ends:
        if snap:
            r = int(snap)
            cx, cy = int(round(sx)), int(round(sy))
            ya, yb = max(cy - r, 0), min(cy + r + 1, strength.shape[0])
            xa, xb = max(cx - r, 0), min(cx + r + 1, strength.shape[1])
            window = strength[ya:yb, xa:xb]
            yy, xx = np.mgrid[ya:yb, xa:xb]
            window = np.where((xx - sx) ** 2 + (yy - sy) ** 2 <= r * r, window, -1)
            k = np.unravel_index(np.argmax(window), window.shape)
            snapped.append((ya + k[0], xa + k[1]))
        else:
            snapped.append((int(round(sy)), int(round(sx))))
    if closed and not waypoints:
        # A closed outline needs intermediate anchors to go around instead of standing still.
        raise ValueError("closed traces need waypoints=True")
    path = []
    for a, b in zip(snapped[:-1], snapped[1:]):
        indices, _ = route_through_array(cost, a, b, fully_connected=True, geometric=True)
        path.extend(indices if not path else indices[1:])
    path = np.asarray(path, float)[:, ::-1]  # to (x, y) in the crop
    # Sub-pixel refinement across the feature, along the local normal of the path.
    coarse = smooth(path, spacing=2.0, smoothing=1.0, closed=False)
    tangent = np.gradient(coarse, axis=0)
    tangent /= np.maximum(1e-9, np.linalg.norm(tangent, axis=1, keepdims=True))
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    offsets = np.arange(-refine, refine + 0.01, 0.25)
    samples = coarse[:, None, :] + offsets[None, :, None] * normal[:, None, :]
    values = ndimage.map_coordinates(
        strength, [samples[..., 1], samples[..., 0]], order=3, mode="nearest"
    )
    best = values.argmax(axis=1)
    refined = coarse + offsets[best][:, None] * normal
    quality = values.max(axis=1) / scale
    out = smooth(refined, spacing=spacing, smoothing=smoothing, closed=closed)
    return out + [x0, y0], float(np.median(quality))


def contours(name, rect, level, sigma=1.0, minimum=120, channel=None):
    """Closed and open iso-luminance contours inside a native rect, longest first."""
    from skimage import measure

    x0, y0, x1, y1 = rect
    rgb = refview.pixels(name)[y0:y1, x0:x1].astype(np.float32)
    field = _luminance(rgb) if channel is None else rgb[..., channel]
    field = ndimage.gaussian_filter(field, sigma)
    found = [c[:, ::-1] + [x0, y0] for c in measure.find_contours(field, level)]
    found = [c for c in found if len(c) >= minimum]
    return sorted(found, key=len, reverse=True)
