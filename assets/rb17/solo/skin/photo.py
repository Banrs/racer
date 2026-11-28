"""Tie slabs to the calibrated publisher photographs.

A contour traced in a photograph constrains the surface in three ways:
  * as the projection of a known iso-line of the slab (a crease or an edge),
  * as the occluding contour (silhouette) of the smooth surface,
  * as a trim: the contour is projected through the camera onto the surface.
"""

import numpy as np
from scipy.spatial import cKDTree


def _polyline(points):
    p = np.asarray(points, float)
    tangent = np.gradient(p, axis=0)
    tangent /= np.maximum(1e-12, np.linalg.norm(tangent, axis=1, keepdims=True))
    return p, tangent


def view_planes(cam, contour, pixels):
    """For each pixel, the plane through the camera holding the contour's nearest tangent.

    Returns unit plane normals (N, 3), the pixel distance to the contour (N,) and the
    index of the nearest contour sample. A surface point P whose projection lies on
    the contour line satisfies normal . (P - cam.C) = 0.
    """
    line, tangent = _polyline(contour)
    tree = cKDTree(line)
    distance, index = tree.query(pixels)
    q, t = line[index], tangent[index]
    # Signed pixel offset across the contour.
    across = np.column_stack((-t[:, 1], t[:, 0]))
    offset = ((np.asarray(pixels) - q) * across).sum(1)
    a = cam.ray(q)
    b = cam.ray(q + t)
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return normal, offset, index


def iso_line(fit, cam, contour, u, v, weight=1.0, reach=60.0):
    """Hold the slab points S(u, v) (a crease, an edge, a station...) on a photo contour."""
    slab = fit.slab
    pixels, _ = cam.project(slab.at(u, v))
    normal, offset, _ = view_planes(cam, contour, pixels)
    ok = np.abs(offset) < reach
    if ok.any():
        fit.plane(np.asarray(u)[ok], np.asarray(v)[ok], normal[ok], cam.C, weight)
    return offset


def silhouette_uv(slab, cam, u_range=None, v_range=None, n=(160, 120)):
    """Parameters of the slab's occluding contour seen from the camera, as polylines."""
    from skimage import measure

    u0, u1, v0, v1 = slab.domain
    if u_range:
        u0, u1 = u_range
    if v_range:
        v0, v1 = v_range
    us = np.linspace(u0, u1, n[0])
    vs = np.linspace(v0, v1, n[1])
    U, V = np.meshgrid(us, vs, indexing="ij")
    p, normal, _, _ = slab.frame(U.ravel(), V.ravel())
    view = p - cam.C
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    g = (normal * view).sum(1).reshape(U.shape)
    out = []
    for c in measure.find_contours(g, 0.0):
        out.append(np.column_stack((np.interp(c[:, 0], np.arange(n[0]), us),
                                    np.interp(c[:, 1], np.arange(n[1]), vs))))
    return out


def resample(points, spacing):
    p = np.asarray(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(2, int(s[-1] / spacing) + 1))
    return np.column_stack([np.interp(t, s, p[:, k]) for k in range(2)])


def silhouette(fit, cam, contour, weight=1.0, reach=40.0, u_range=None, v_range=None,
               n=(160, 120), spacing=10.0, outward=None):
    """Pull the slab's occluding contour onto a contour traced in the photograph.

    Every sample of the photo contour claims one point of the slab's present silhouette
    within reach, and that point is held on the contour's view plane. With `outward`
    (an image direction pointing away from the body) the claim goes to the outermost
    silhouette branch at that station, as the photograph's contour is the outermost one;
    otherwise to the nearest. Call inside an iteration: the silhouette moves with the fit.
    Returns the signed pixel offsets of the matched samples.
    """
    slab = fit.slab
    branches = [uv for uv in silhouette_uv(slab, cam, u_range, v_range, n) if len(uv) >= 3]
    if not branches:
        return np.zeros(0)
    uv = np.vstack(branches)
    pixels, _ = cam.project(slab.at(uv[:, 0], uv[:, 1]))
    line = resample(contour, spacing)
    tangent = np.gradient(line, axis=0)
    tangent /= np.maximum(1e-12, np.linalg.norm(tangent, axis=1, keepdims=True))
    tree = cKDTree(pixels)
    chosen = np.full(len(line), -1)
    if outward is None:
        distance, index = tree.query(line, distance_upper_bound=reach)
        chosen = np.where(np.isfinite(distance), index, -1)
    else:
        outward = np.asarray(outward, float) / np.linalg.norm(outward)
        for i, near in enumerate(tree.query_ball_point(line, reach)):
            if not near:
                continue
            near = np.asarray(near)
            along = np.abs((pixels[near] - line[i]) @ tangent[i])
            near = near[along <= 1.5 * spacing]
            if len(near):
                chosen[i] = near[np.argmax(pixels[near] @ outward)]
    ok = chosen >= 0
    if not ok.any():
        return np.zeros(0)
    q, t, k = line[ok], tangent[ok], chosen[ok]
    normal = np.cross(cam.ray(q), cam.ray(q + t))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    fit.plane(uv[k, 0], uv[k, 1], normal, cam.C, weight)
    across = np.column_stack((-t[:, 1], t[:, 0]))
    return ((pixels[k] - q) * across).sum(1)


def to_uv(slab, cam, pixels, u_range=None, v_range=None, iterations=25, coarse=(240, 160),
          nearest=True):
    """Project photo pixels through the camera onto the slab: (N, 2) parameters, residual px.

    Where several sheets of the slab cover a pixel the one nearest the camera wins.
    Pixels that miss the slab end on its boundary with a large residual.
    """
    u0, u1, v0, v1 = slab.domain
    lo = np.array([u_range[0] if u_range else u0, v_range[0] if v_range else v0])
    hi = np.array([u_range[1] if u_range else u1, v_range[1] if v_range else v1])
    us = np.linspace(lo[0], hi[0], coarse[0])
    vs = np.linspace(lo[1], hi[1], coarse[1])
    U, V = np.meshgrid(us, vs, indexing="ij")
    grid_px, grid_depth = cam.project(slab.at(U.ravel(), V.ravel()))
    tree = cKDTree(grid_px)
    pixels = np.asarray(pixels, float)
    k = 12 if nearest else 1
    distance, index = tree.query(pixels, k=k)
    if k > 1:
        # Among the candidates about as close in the image, take the one nearest the camera.
        close = distance <= distance[:, :1] * 1.6 + 2.0
        depth = np.where(close, grid_depth[index], np.inf)
        index = index[np.arange(len(pixels)), depth.argmin(1)]
    uv = np.column_stack((U.ravel()[index], V.ravel()[index]))
    h = 1e-5
    for _ in range(iterations):
        p0, _ = cam.project(slab.at(uv[:, 0], uv[:, 1]))
        pu, _ = cam.project(slab.at(*slab.clamp(uv[:, 0] + h, uv[:, 1])))
        mu, _ = cam.project(slab.at(*slab.clamp(uv[:, 0] - h, uv[:, 1])))
        pv, _ = cam.project(slab.at(*slab.clamp(uv[:, 0], uv[:, 1] + h)))
        mv, _ = cam.project(slab.at(*slab.clamp(uv[:, 0], uv[:, 1] - h)))
        ju = (pu - mu) / (2 * h)
        jv = (pv - mv) / (2 * h)
        r = pixels - p0
        det = ju[:, 0] * jv[:, 1] - ju[:, 1] * jv[:, 0]
        det = np.where(np.abs(det) < 1e-9, 1e-9, det)
        du = (r[:, 0] * jv[:, 1] - r[:, 1] * jv[:, 0]) / det
        dv = (ju[:, 0] * r[:, 1] - ju[:, 1] * r[:, 0]) / det
        step = np.column_stack((du, dv))
        # Limit the stride to a fraction of the domain; clamp to the search window.
        limit = 0.15 * (hi - lo)
        step = np.clip(step, -limit, limit)
        uv = np.clip(uv + step, lo, hi)
    residual = np.linalg.norm(cam.project(slab.at(uv[:, 0], uv[:, 1]))[0] - pixels, axis=1)
    # Where the refinement wandered (steep or folded surface) keep the sampled candidate.
    start = np.column_stack((U.ravel()[index], V.ravel()[index]))
    first = np.linalg.norm(grid_px[index] - pixels, axis=1)
    worse = residual > np.maximum(2.0, first)
    uv[worse], residual[worse] = start[worse], first[worse]
    return uv, residual
