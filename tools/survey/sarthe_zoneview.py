"""Gridded plan view (Lambert-93, EPSG:2154) of a zone of the Sarthe orthophotos, with optional overlays.
    python sarthe_zoneview.py <name> <E0> <N0> <E1> <N1> [mpp] [flight] [npz|-] [osm]
Grid: 1 m lines (labels every 5 m) for boxes up to 60 m wide, else 5 m (labels every 10 m); labels are E/N mod 1000.
Overlays from an npz in SURVEY_DATA/sarthe: EL green, ER red, centre magenta (station labels); a coarse npz (ref, EL, ER)
works too. 'osm' draws the OSM lap in cyan; 'guides' draws anchors/sarthe_guides.json (orange snap runs, yellow tapers,
blue bridge ends, white anchors; SARTHE_GUIDES=<path> overrides the file); 'shift' renders the co-registered flight
(sarthe_register shift field) instead of the raw tiles."""
import sys

import numpy as np
from PIL import Image, ImageDraw

from sarthe_sources import frame, ortho, SDATA, osm_lap, EPSG

OUT = SDATA / 'review'


def render(fr, flight, E0, N0, E1, N1, mpp, shift=False):
    o = ortho(fr, flight)
    xs = np.arange(E0 + mpp / 2, E1, mpp); ys = np.arange(N1 - mpp / 2, N0, -mpp)
    X, Y = np.meshgrid(xs, ys)
    if shift:
        from sarthe_register import shifted_sampler
        a = shifted_sampler(fr, flight)(*fr.local(EPSG, X, Y))
    else:
        a = o.sample_native(X, Y)
    return Image.fromarray((np.clip(np.nan_to_num(a), 0, 1) * 255).astype(np.uint8))


def draw_guides(dr, fr, E0, N1, mpp, path=None):
    import json, os
    from pathlib import Path
    path = Path(path or os.environ.get('SARTHE_GUIDES') or Path(__file__).parent / 'anchors' / 'sarthe_guides.json')
    if not path.exists():
        return
    G = json.load(open(path, encoding='utf-8'))
    px = lambda e, n: ((e - E0) / mpp, (N1 - n) / mpp)
    for g in G.get('guides', []):
        for r in g['runs']:
            if r['mode'] == 'snap':
                q = [px(e, n) for e, n in r['pts']]
                dr.line(q, fill=(255, 150, 0), width=1)
                for a, b in q:
                    dr.ellipse([a - 3, b - 3, a + 3, b + 3], outline=(255, 150, 0))
            else:
                dr.line([px(*r['from']), px(*r['to'])], fill=(255, 255, 0), width=1)
    for b in G.get('bridges', []):
        for key in ('from', 'to'):
            a, c = px(*b[key])
            dr.rectangle([a - 4, c - 4, a + 4, c + 4], outline=(60, 120, 255))
            dr.text((a + 5, c - 5), b.get('side', 'LR') + key[0], fill=(60, 120, 255))
    for a in G.get('anchors', []):
        x, y = px(a['e'], a['n'])
        dr.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(255, 255, 255))


def grid(im, E0, N0, E1, N1, mpp):
    dr = ImageDraw.Draw(im)
    g = 1.0 if (E1 - E0) <= 60 else 5.0; lab = 5.0 if g == 1.0 else 10.0
    for e in np.arange(np.ceil(E0 / g) * g, E1, g):
        x = int((e - E0) / mpp); c = (255, 255, 0) if e % lab == 0 else (100, 100, 40)
        for yy in range(0, im.height, 3): im.putpixel((min(x, im.width - 1), yy), c)
        if e % lab == 0: dr.text((x + 2, 2), f'{e % 1000:g}', fill=(255, 255, 0))
    for nn in np.arange(np.ceil(N0 / g) * g, N1, g):
        y = int((N1 - nn) / mpp)
        if y >= im.height: continue
        c = (0, 255, 255) if nn % lab == 0 else (40, 100, 100)
        for xx in range(0, im.width, 3): im.putpixel((xx, y), c)
        if nn % lab == 0: dr.text((2, y + 2), f'{nn % 1000:g}', fill=(0, 255, 255))
    return dr


def draw_line(dr, fr, P, col, E0, N1, mpp, W, H, every=10, lab=True, dy=-10, closed=True):
    Ee, Nn = fr.native(EPSG, P[:, 0], P[:, 1])
    px = (Ee - E0) / mpp; py = (N1 - Nn) / mpp
    idx = np.nonzero((px > -50) & (px < W + 50) & (py > -50) & (py < H + 50))[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b == a + 1: dr.line([(px[a], py[a]), (px[b], py[b])], fill=col, width=1)
    if lab:
        for i in idx:
            if i % every == 0: dr.text((px[i] + 3, py[i] + dy), str(i), fill=col)


def main(argv):
    name = argv[1]; E0, N0, E1, N1 = map(float, argv[2:6])
    mpp = float(argv[6]) if len(argv) > 6 else 0.05
    flight = argv[7] if len(argv) > 7 else '2025'
    npz = argv[8] if len(argv) > 8 else '-'
    fr = frame()
    im = render(fr, flight, E0, N0, E1, N1, mpp, shift='shift' in argv[9:])
    dr = grid(im, E0, N0, E1, N1, mpp)
    W, H = im.size
    if 'osm' in argv[9:]:
        p, _ = osm_lap(fr)
        draw_line(dr, fr, p, (0, 200, 255), E0, N1, mpp, W, H, every=50)
    if npz != '-':
        f = np.load(SDATA / npz)
        if 'EL' in f:
            draw_line(dr, fr, f['EL'], (0, 255, 0), E0, N1, mpp, W, H)
            draw_line(dr, fr, f['ER'], (255, 40, 40), E0, N1, mpp, W, H, dy=2)
        if 'centre' in f:
            draw_line(dr, fr, f['centre'], (255, 0, 255), E0, N1, mpp, W, H, every=20)
        elif 'ref' in f:
            draw_line(dr, fr, f['ref'], (255, 0, 255), E0, N1, mpp, W, H, every=20)
    if 'guides' in argv[9:]:
        draw_guides(dr, fr, E0, N1, mpp)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f'zone_{name}_{flight}.png'
    im.save(p)
    print(p, im.size)


if __name__ == '__main__':
    main(sys.argv)


def box_at(s, half, src='osm'):
    """L93 box (E0, N0, E1, N1) of half-size `half` m around station s of the OSM lap (or of an npz centre/ref)."""
    fr = frame()
    if src == 'osm':
        c, _ = osm_lap(fr)
    else:
        f = np.load(SDATA / src); c = f['centre'] if 'centre' in f else f['ref']
    E, N = fr.native(EPSG, *c[int(s) % len(c)])
    return E - half, N - half, E + half, N + half
