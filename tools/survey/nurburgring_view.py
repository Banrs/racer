"""Gridded plan views of the Nürburgring sources (EPSG:25832 grid, labels = last 4 digits of E / N), side by side:
DOP20 2023 | LiDAR 2025 reflectance. Optional overlays from an npz (EL/ER/centre, or coarse edges).

    python nurburgring_view.py <name> <E0> <N0> <E1> <N1> [mpp] [npz] [sources]
      sources: comma list of dop, dopreg, lidar, lidarw (support weight), lidarA, lidarB   (default dop,lidar)
Writes SURVEY_DATA/nurburgring/review/zone_<name>.png. Green = left edge, red = right edge, magenta = centreline,
cyan = OSM / coarse reference; labels = station numbers.
"""
import sys

import numpy as np
from PIL import Image, ImageDraw

from nurburgring_sources import ND, frame, EPSG
from nurburgring_raster import DopMosaic, LidarMosaic


def make_sampler(name, fr):
    if name == 'dop':
        return DopMosaic(fr).sample_native
    if name == 'dopreg':
        from nurburgring_register import dop_shift
        D = DopMosaic(fr, shift=dop_shift())
        return lambda X, Y: D.sample_native(*[a + b for a, b in zip((np.asarray(X), np.asarray(Y)), D.shift(X, Y))])
    if name == 'lidar':
        L = LidarMosaic(fr)
        return lambda X, Y: np.repeat(np.clip((L.sample_native(X, Y) - L.lo) / (L.hi - L.lo), 0, 1)[..., None], 3, -1)
    if name == 'lidarw':
        L = LidarMosaic(fr)
        return lambda X, Y: np.repeat(np.clip(L.sample_native(X, Y, weight=True)[1] / 2.0, 0, 1)[..., None], 3, -1)
    raise KeyError(name)


def grid_image(sampler, E0, N0, E1, N1, mpp):
    xs = np.arange(E0 + mpp / 2, E1, mpp); ys = np.arange(N1 - mpp / 2, N0, -mpp)
    X, Y = np.meshgrid(xs, ys)
    a = np.clip(np.nan_to_num(sampler(X, Y)), 0, 1)
    im = Image.fromarray((a * 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    span = max(E1 - E0, N1 - N0)
    g = 1.0 if span <= 60 else 5.0 if span <= 300 else 25.0
    lab = 5 * g
    for e in np.arange(np.ceil(E0 / g) * g, E1, g):
        x = int((e - E0) / mpp); c = (255, 255, 0) if e % lab == 0 else (110, 110, 40)
        for yy in range(0, im.height, 3):
            im.putpixel((min(x, im.width - 1), yy), c)
        if e % lab == 0:
            dr.text((x + 2, 2), f'{e % 10000:g}', fill=(255, 255, 0))
    for nn in np.arange(np.ceil(N0 / g) * g, N1, g):
        y = int((N1 - nn) / mpp)
        if y >= im.height:
            continue
        c = (0, 255, 255) if nn % lab == 0 else (40, 110, 110)
        for xx in range(0, im.width, 3):
            im.putpixel((xx, y), c)
        if nn % lab == 0:
            dr.text((2, y + 2), f'{nn % 10000:g}', fill=(0, 255, 255))
    return im


def draw_line(im, fr, P, E0, N1, mpp, col, every=10, labels=True, dy=-10):
    dr = ImageDraw.Draw(im)
    Ee, Nn = fr.native(EPSG, P[:, 0], P[:, 1])
    px = (np.asarray(Ee) - E0) / mpp; py = (N1 - np.asarray(Nn)) / mpp
    idx = np.nonzero((px > -50) & (px < im.width + 50) & (py > -50) & (py < im.height + 50))[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b == a + 1:
            dr.line([(px[a], py[a]), (px[b], py[b])], fill=col, width=1)
    if labels:
        for i in idx:
            if i % every == 0:
                dr.text((px[i] + 3, py[i] + dy), str(i), fill=col)


def overlays(im, fr, f, E0, N1, mpp):
    if f is None:
        return
    keys = f.files
    if 'osm' in keys:
        draw_line(im, fr, f['osm'], E0, N1, mpp, (0, 200, 255), labels=False)
    if 'ref' in keys and 'EL' not in keys:
        draw_line(im, fr, f['ref'], E0, N1, mpp, (0, 200, 255), every=20)
    for k, col, dy in (('EL', (0, 255, 0), -10), ('ER', (255, 40, 40), 2)):
        if k in keys:
            draw_line(im, fr, f[k], E0, N1, mpp, col, dy=dy)
    if 'centre' in keys:
        draw_line(im, fr, f['centre'], E0, N1, mpp, (255, 0, 255), every=20)


def main():
    name = sys.argv[1]; E0, N0, E1, N1 = map(float, sys.argv[2:6])
    mpp = float(sys.argv[6]) if len(sys.argv) > 6 else 0.05
    npz = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] != '-' else None
    srcs = (sys.argv[8] if len(sys.argv) > 8 else 'dop,lidar').split(',')
    fr = frame()
    f = np.load(ND / npz) if npz else None
    ims = []
    for s in srcs:
        im = grid_image(make_sampler(s, fr), E0, N0, E1, N1, mpp)
        overlays(im, fr, f, E0, N1, mpp)
        ImageDraw.Draw(im).text((4, im.height - 14), s, fill=(255, 255, 255))
        ims.append(im)
    W = sum(i.width + 6 for i in ims); H = max(i.height for i in ims)
    out = Image.new('RGB', (W, H)); x = 0
    for i in ims:
        out.paste(i, (x, 0)); x += i.width + 6
    (ND / 'review').mkdir(parents=True, exist_ok=True)
    p = ND / 'review' / f'zone_{name}.png'
    out.save(p); print(p, out.size)


if __name__ == '__main__':
    main()
