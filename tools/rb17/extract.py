"""Feature curves of the R57 reference car, traced from a top-down ray map of the forebody.

usage (venv python with bpy):
    python tools/rb17/extract.py topmap          # cast the map once (cached in out/scan/top_fore.npz)
    python tools/rb17/extract.py curves          # trace outlines, write out/scan/curves_fore.json and a labelled image

Curves are in the car frame [s aft, w right], metres, right-hand side of the car (w > 0).
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan  # noqa: E402

OUT = HERE / "out" / "scan"
STEP = 0.002
BOX = (-2.64, -0.80, 0.0, 1.06)  # s0, s1, w0, w1


def grid():
    s = np.arange(BOX[0], BOX[1] + 1e-9, STEP)
    w = np.arange(BOX[2], BOX[3] + 1e-9, STEP)
    return s, w


def topmap():
    r57 = scan.load_r57()
    s, w = grid()
    depth_all, _, tri_all = scan.ray_map(r57, "above", s, w, None)
    depth_cw, normal_cw, _ = scan.ray_map(r57, "above", s, w, "Primary coachwork")
    owner = np.where(tri_all >= 0, r57.owner[np.maximum(tri_all, 0)], -1)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "top_fore.npz", s=s, w=w, depth_all=depth_all, depth_cw=depth_cw,
                        normal_cw=normal_cw.astype(np.float32), owner=owner, names=np.array(r57.names))
    print(f"top map {depth_all.shape} at {STEP * 1000:.0f} mm -> {OUT / 'top_fore.npz'}")


def load():
    z = np.load(OUT / "top_fore.npz")
    return {k: z[k] for k in z.files}


def contours(mask, s, w, min_points=20):
    """Closed or open outlines of a boolean map, as arrays of (s, w)."""
    from skimage import measure

    out = []
    for c in measure.find_contours(mask.astype(float), 0.5):
        if len(c) < min_points:
            continue
        out.append(np.stack([np.interp(c[:, 0], np.arange(len(s)), s), np.interp(c[:, 1], np.arange(len(w)), w)], axis=1))
    return sorted(out, key=len, reverse=True)


def resample(curve, spacing, closed=False, smooth=0.0):
    """Even arc-length points along a polyline, optionally smoothed by a periodic or open moving average."""
    p = np.asarray(curve, float)
    if closed and np.linalg.norm(p[0] - p[-1]) > 1e-9:
        p = np.vstack([p, p[0]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    n = max(8, int(round(arc[-1] / spacing)))
    t = np.linspace(0, arc[-1], n, endpoint=not closed)
    q = np.stack([np.interp(t, arc, p[:, 0]), np.interp(t, arc, p[:, 1])], axis=1)
    if smooth > 0:
        k = max(1, int(round(smooth / spacing)))
        kernel = np.hanning(2 * k + 3)[1:-1]
        kernel /= kernel.sum()
        pad = len(kernel) // 2
        if closed:
            ext = np.vstack([q[-pad:], q, q[:pad]])
        else:
            ext = np.vstack([np.repeat(q[:1], pad, 0), q, np.repeat(q[-1:], pad, 0)])
        q = np.stack([np.convolve(ext[:, i], kernel, mode="valid") for i in range(2)], axis=1)
    return q


def curves():
    m = load()
    s, w = m["s"], m["w"]
    names = [str(n) for n in m["names"]]
    owner, d_all, d_cw, n_cw = m["owner"], m["depth_all"], m["depth_cw"], m["normal_cw"]
    cw = np.array([n.startswith("Primary coachwork") for n in names] + [False])[owner]
    S, W = np.meshgrid(s, w, indexing="ij")
    found = {}

    def owned(pattern):
        import re

        keep = np.array([bool(re.search(pattern, n)) for n in names] + [False])
        return keep[owner]

    # Plan silhouette of everything painted or glazed above the floor: coachwork, lamps, light guides.
    body = owned(r"Primary coachwork|headlamp cover|light guide|optical cassette|roof hoop|windscreen")
    sil = contours(body | (W < 0.004), s, w)
    if sil:
        c = sil[0]
        c = c[(c[:, 0] < -0.86) & (c[:, 1] > 0.001)]
        order = np.argsort(np.arctan2(c[:, 1], -(c[:, 0] + 1.2)))
        found["silhouette"] = resample(c[order], 0.01, smooth=0.03)

    # Lamp cover and light guide, as seen from above.
    for key, pattern in (("lampCover", r"flush formed headlamp cover"), ("lightGuide", r"bonnet light guide")):
        cs = contours(owned(pattern), s, w)
        if cs:
            found[key] = resample(cs[0], 0.006, closed=True, smooth=0.012)

    # Suspension bay: where the coachwork seen from above is missing or is its own inner flange, inside the fender.
    upward = n_cw[..., 2] > 0.35
    skin = ~np.isnan(d_cw) & upward
    hole = ~skin & (S > -2.2) & (S < -1.05) & (W > 0.18) & (W < 0.70)
    for c in contours(hole, s, w, 200):
        if abs(c[:, 1].mean() - 0.44) < 0.1 and np.ptp(c[:, 0]) > 0.5:
            found["bay"] = resample(c, 0.01, closed=True, smooth=0.02)
            break

    # Cowl and windscreen base: the boundary of the painted skin against the carbon greenhouse on the centre line.
    green = owned(r"roof hoop|windscreen|Wiper|engine coaming") & (S < -1.0)
    cs = contours(green | ((W < 0.004) & (S > -1.95)), s, w, 100)
    if cs:
        c = cs[0]
        c = c[(c[:, 1] > 0.001) & (c[:, 0] < -1.02)]
        found["greenhouse"] = resample(c[np.argsort(c[:, 0])], 0.008, smooth=0.012)

    # Fender gap: the step down from the upper crown to the lower shelf, looking for the sharpest drop outboard.
    drop = np.full(d_cw.shape, 0.0)
    k = 3
    drop[:, :-k] = d_cw[:, :-k] - d_cw[:, k:]
    edge = []
    for i in range(0, len(s), 5):
        if not (-2.05 < s[i] < -0.93):
            continue
        band = (w > 0.74) & (w < 0.985)
        row = np.where(band, np.nan_to_num(drop[i], nan=0.0), 0.0)
        j = int(np.argmax(row))
        if row[j] > 0.004:
            edge.append((s[i], w[j] + 0.5 * k * STEP, row[j]))
    if edge:
        found["gapEdge"] = np.array(edge)

    # Small louvres inboard of the gap: closed holes in the upward skin.
    louvres = []
    small = ~skin & (S > -1.85) & (S < -1.05) & (W > 0.56) & (W < 0.80)
    for c in contours(small, s, w, 12):
        span = np.ptp(c, axis=0)
        if 0.02 < max(span) < 0.16 and np.linalg.norm(c[0] - c[-1]) < 0.01:
            louvres.append(c)
    found["louvres"] = louvres

    # Picture: shaded relief with the curves drawn on it.
    zoom = 1
    relief = scan.depth_image(np.where(cw, d_cw, np.nan), s, w, "above", zoom, contour=0.01).convert("RGB")
    draw = ImageDraw.Draw(relief)
    to_px = lambda c: [((p[0] - s[0]) / STEP * zoom, relief.size[1] - (p[1] - w[0]) / STEP * zoom) for p in c]
    palette = {"silhouette": (255, 60, 60), "lampCover": (255, 220, 0), "lightGuide": (0, 255, 160), "bay": (80, 200, 255),
               "greenhouse": (255, 120, 255), "gapEdge": (255, 140, 0)}
    for key, c in found.items():
        if key == "louvres":
            for l in c:
                draw.line(to_px(l), fill=(120, 255, 120), width=2)
            continue
        draw.line(to_px(c[:, :2]), fill=palette[key], width=2)
    relief = scan.annotate_axes(relief, s, w, "s", "w", "R57 coachwork from above, 10 mm contours, traced curves")
    relief.save(OUT / "curves_fore.png")
    report = {}
    for key, c in found.items():
        if key == "louvres":
            report[key] = [np.round(l, 4).tolist() for l in c]
        else:
            report[key] = np.round(c, 4).tolist()
    (OUT / "curves_fore.json").write_text(json.dumps(report))
    for key, c in found.items():
        print(key, len(c))


if __name__ == "__main__":
    {"topmap": topmap, "curves": curves}[sys.argv[1]]()
