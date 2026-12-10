"""Contact sheets of straightened strips along a Sarthe line, with edges drawn (green left, red right).
    python sarthe_review.py <npz|osm> [flight] [s0 s1] [--len L] [--per P] [--pxm 8] [--dspx 4] [--D 0] [--tag x]
npz: a file in SURVEY_DATA/sarthe with 'centre' (+ wl, wr) or 'ref' (+ EL, ER: drawn as offsets along ref normals).
'osm' draws strips along the OSM lap with no edges. Output: SURVEY_DATA/sarthe/review/<tag>_<flight>_<s0>.png
--shift: the co-registered flight (sarthe_register shift field); --guides: guide polylines of anchors/sarthe_guides.json
(or SARTHE_GUIDES) in orange."""
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from common import tangents_closed, circular_smooth, resample_closed
from sarthe_sources import frame, ortho, SDATA, osm_lap
from strips import strip


def opt(argv, k, d, f=float):
    return f(argv[argv.index(k) + 1]) if k in argv else d


def offsets_of(ref, E, sign):
    """Signed offset of closed polyline E along ref's left normals (nearest point of a dense copy of E)."""
    t, nv = tangents_closed(ref)
    D, _ = resample_closed(E, 0.1)
    out = np.full(len(ref), np.nan)
    # intersect each normal with E: nearest dense point to the normal line within 25 m
    tree = cKDTree(D)
    for i in range(len(ref)):
        idx = tree.query_ball_point(ref[i], 30.0)
        if not idx:
            continue
        Q = D[idx] - ref[i]
        along = Q @ t[i]; lat = Q @ nv[i]
        ok = (np.abs(along) < 0.2) & (np.sign(lat) == sign)
        if ok.any():
            out[i] = lat[ok][np.argmin(np.abs(lat[ok]))]
    return out


def open_offsets(ref, P, step=0.1):
    """Signed offset along ref's left normals of an open polyline P (NaN where its normals miss it)."""
    t, nv = tangents_closed(ref)
    seg = np.hypot(*np.diff(P, axis=0).T)
    k = np.r_[0, np.cumsum(seg)]
    ss = np.arange(0, k[-1], step)
    D = np.c_[np.interp(ss, k, P[:, 0]), np.interp(ss, k, P[:, 1])]
    out = np.full(len(ref), np.nan)
    tree = cKDTree(D)
    for i in range(len(ref)):
        idx = tree.query_ball_point(ref[i], 30.0)
        if not idx:
            continue
        Q = D[idx] - ref[i]
        along = Q @ t[i]; lat = Q @ nv[i]
        ok = np.abs(along) < 0.2
        if ok.any():
            out[i] = lat[ok][np.argmin(np.abs(along[ok]))]
    return out


def guide_lines(fr, ref):
    import json, os
    from pathlib import Path
    path = Path(os.environ.get('SARTHE_GUIDES') or Path(__file__).parent / 'anchors' / 'sarthe_guides.json')
    if not path.exists():
        return []
    G = json.load(open(path, encoding='utf-8'))
    out = []
    for g in G.get('guides', []):
        pts = []
        for r in g['runs']:
            pts += r['pts'] if r['mode'] == 'snap' else [r['from'], r['to']]
        P = np.array([fr.local(2154, e, n) for e, n in pts])
        out.append(open_offsets(ref, P))
    return out


def main(argv):
    pos = [a for a in argv[1:] if not a.startswith('--')]
    skip = set()
    for k in ('--len', '--per', '--pxm', '--dspx', '--D', '--tag'):
        if k in argv:
            skip.add(argv[argv.index(k) + 1])
    pos = [a for a in pos if a not in skip]
    src = pos[0]; flight = pos[1] if len(pos) > 1 else '2025'
    fr = frame()
    lines = {}
    if src == 'osm':
        c, _ = osm_lap(fr)
        c, _ = resample_closed(circular_smooth(c, 3), 1.0)
    else:
        f = np.load(SDATA / src)
        if 'centre' in f:
            c = f['centre']
            lines = {'L': (f['wl'], (0, 255, 0)), 'R': (-f['wr'], (255, 40, 40))}
        else:
            c = f['ref']
            if 'zl' in f:
                lines = {'L': (f['zl'], (0, 255, 0)), 'R': (f['zr'], (255, 40, 40))}
            else:
                lines = {'L': (offsets_of(c, f['EL'], 1), (0, 255, 0)), 'R': (offsets_of(c, f['ER'], -1), (255, 40, 40))}
    n = len(c)
    s0 = int(pos[2]) if len(pos) > 2 else 0; s1 = int(pos[3]) if len(pos) > 3 else n
    L = opt(argv, '--len', 150, int); per = opt(argv, '--per', 6, int)
    pxm = opt(argv, '--pxm', 8, int); dspx = opt(argv, '--dspx', 4, int); D0 = opt(argv, '--D', 0.0)
    tag = opt(argv, '--tag', 'strip' if src == 'osm' else src.replace('.npz', ''), str)
    o = ortho(fr, flight)
    sample = o.sample
    if '--shift' in argv:
        from sarthe_register import shifted_sampler
        sample = shifted_sampler(fr, flight)
    gl = guide_lines(fr, c) if '--guides' in argv else []
    starts = list(range(s0, s1, L))
    out_paths = []
    for sh in range(0, len(starts), per):
        ims = []
        for a in starts[sh:sh + per]:
            idx = np.arange(a, a + L) % n
            D = D0
            if not D:
                D = 12.0
                for v, _ in lines.values():
                    if np.isfinite(v[idx]).any():
                        D = max(D, float(np.ceil(np.nanmax(np.abs(v[idx])) + 2)))
            p = strip(sample, c, a, a + L, str(SDATA / 'review' / f'_tmp_{tag}_{flight}.png'), D=D, lines=lines, px_per_m=pxm, ds_px=dspx)
            im = Image.open(p).copy()
            if gl:
                from PIL import ImageDraw
                dr = ImageDraw.Draw(im)
                st = np.arange(a, a + L, 1.0 / dspx)
                for v in gl:
                    vv = np.interp(st, np.arange(-n, 2 * n), np.r_[v, v, v])
                    for x in range(len(st) - 1):
                        if np.isfinite(vv[x]) and np.isfinite(vv[x + 1]):
                            dr.line([(x, (D - vv[x]) * pxm), (x + 1, (D - vv[x + 1]) * pxm)], fill=(255, 150, 0))
            ims.append(im)
        W = max(i.width for i in ims); H = sum(i.height + 4 for i in ims)
        out = Image.new('RGB', (W, H)); y = 0
        for i in ims:
            out.paste(i, (0, y)); y += i.height + 4
        p = SDATA / 'review' / f'{tag}_{flight}_{starts[sh]:05d}.png'
        out.save(p); out_paths.append(p); print(p, out.size, flush=True)
    return out_paths


if __name__ == '__main__':
    main(sys.argv)
