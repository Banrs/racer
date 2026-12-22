"""Paved ground beyond the barriers: paddocks, service roads, car parks and paths, read off the orthophotos.

Asphalt, concrete and gravel are grey: next to no excess green and little saturation, where turf, crops, dry grass and
bare soil all carry colour. Where there are infrared photographs, plants also give themselves away there. Each cell of the
mask holds the share of it that is paved, in fifteenths, so that a road three metres wide survives a coarser cell and the
game can find a smooth edge at one half.

Frame: the regional true-north map of the heightfield (stations.py), x east and y north, metres.
"""
import argparse
import json
from pathlib import Path
import zlib
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from sources import SURVEY
from stations import transform
from alignment import SURVEY as PAIRS
from orthophoto import sample

ASSETS = Path(__file__).resolve().parents[2] / 'src' / 'assets'
CELL, FINE = 2.5, 0.5
# region: circuits that share the map, photographs, reach beyond the centreline (m), half-width left to the circuit's
# own surveyed ground
REGION = {
    'spa': (['spa'], ['spw24', 'spw26'], 270),
    'sarthe': (['sarthe'], ['ign25'], 200),
    'nurburgring': (['nordschleife', 'nurburgring24h'], ['dop'], 240),
}


# how much redder than blue paving may be, by photograph: bare soil measures 0.034 and up at the Nürburgring, where
# asphalt and gravel stay under 0.013; the older photographs of Spa have a warm cast
WARM = {'dop': .030}
# what looks paved and is not (x, y, radius in the region's frame): a pond beside the Hunaudières, dry in the photograph
NOT_PAVED = {'sarthe': [(2403, -2348, 74)]}


def centre(name):
    pair = np.load(PAIRS / f'{name}-pair.npz')
    x, y = transform(name).transform(*((pair['L']+pair['R'])*.5).T)
    return np.column_stack((x, y))


def paved(rgb, warmest=.085):
    """0 .. 1 per pixel, from colour alone."""
    f = cv2.GaussianBlur(rgb, (0, 0), 1.0).astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    total = r+g+b+1
    green = (2*g-r-b)/total
    warm = (r-b)/total
    chroma = (f.max(-1)-f.min(-1))/total
    ok = np.clip((.045-green)/.03, 0, 1)*np.clip((warmest-warm)/min(.04, warmest/3), 0, 1)*np.clip((.10-chroma)/.04, 0, 1)
    # deep shade has no colour to judge by
    return ok*np.clip((total/3-52)/22, 0, 1)


def smooth(rgb):
    """Whether there is any smooth ground about: paving has it between the cars and the paint, a cleared wood does not."""
    grey = rgb.astype(np.float32).mean(-1)
    rough = np.sqrt(cv2.GaussianBlur((grey-cv2.GaussianBlur(grey, (0, 0), 2.5))**2, (0, 0), 4))/(grey+1)
    return cv2.blur((rough < .08).astype(np.float32), (41, 41)) > .12


def living(ir):
    """Plants, 0 .. 1, from a false-colour photograph (near infrared, red, green), those a dry summer has turned brown
    included: asphalt and concrete measure -0.30 to -0.14 on this index (the photograph is not calibrated), parched grass
    -0.10 to 0, green leaves far more."""
    f = cv2.GaussianBlur(ir, (0, 0), 1.0).astype(np.float32)
    return np.clip(((f[..., 0]-f[..., 1])/(f[..., 0]+f[..., 1]+1)+.13)/.04, 0, 1)


def build(region):
    names, sources, reach = REGION[region]
    path = np.concatenate([centre(n)[::3] for n in names])
    lo = np.floor((path.min(0)-reach)/CELL)*CELL
    nx, ny = (np.ceil((path.max(0)+reach-lo)/CELL)).astype(int)
    tree, inverse = cKDTree(path), transform(names[0])
    k = round(CELL/FINE)
    out = np.zeros((ny, nx), np.uint8)
    block = 160
    for j in range(0, ny, block):
        for i in range(0, nx, block):
            h, w = min(block, ny-j), min(block, nx-i)
            mid = lo+CELL*np.array([i+w/2, j+h/2])
            if tree.query(mid)[0] > reach+CELL*block*.75:
                continue
            pad = 24
            x = lo[0]+CELL*i+FINE*(np.arange(-pad, w*k+pad)+.5)
            y = lo[1]+CELL*j+FINE*(np.arange(-pad, h*k+pad)+.5)
            X, Y = np.meshgrid(x, y)
            e, n = inverse.transform(X, Y, direction='INVERSE')
            ps = []
            for s in sources:
                rgb = sample(s, np.stack((e, n), -1), missing=True)
                ps.append(np.where(rgb.sum(-1) > 0, paved(rgb, WARM.get(s, .085)), 0))
            p = np.minimum.reduce(ps) if len(ps) > 1 else ps[0]
            if region == 'spa':
                p = p*smooth(rgb)
            if region == 'sarthe':
                p = p*(1-living(sample('ignir', np.stack((e, n), -1), missing=True)))
            # no lone cars, roof tiles or pale stones; no gaps where a car, its shadow or a painted line covers paving
            m = p > .5
            m = ndi.binary_closing(m, iterations=3)
            m = ndi.binary_opening(m, iterations=3)
            m = m[pad:-pad, pad:-pad].reshape(h, k, w, k).mean((1, 3))
            cx = lo[0]+CELL*(i+np.arange(w)+.5)
            cy = lo[1]+CELL*(j+np.arange(h)+.5)
            d = tree.query(np.stack(np.meshgrid(cx, cy), -1))[0]
            for px, py, pr in NOT_PAVED.get(region, []):
                m = m*(np.hypot(cx-px, cy[:, None]-py) > pr)
            out[j:j+h, i:i+w] = np.rint(5*m*(d < reach))*3
    return lo, straight(out)


def straight(cover):
    """People lay paving with straight edges. Close the gaps that parked cars and wear leave in it, drop small islands and
    small holes, and redraw every outline as a polygon of few corners, each cell again the share inside."""
    up = 4
    m = (cv2.resize(cover, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR) >= 8).astype(np.uint8)
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
    # (0.625 m a pixel) gaps up to 5 m close, slivers under 2.5 m go
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, disc(4)), cv2.MORPH_OPEN, disc(2))
    contours, tree = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    area = (CELL/up)**2
    drawn = np.zeros_like(m)
    for want, least, value in ((True, 700, 1), (False, 450, 0)):
        for c, node in zip(contours, tree[0]):
            outer = node[3] < 0
            if outer != want or cv2.contourArea(c)*area < least:
                continue
            cv2.fillPoly(drawn, [cv2.approxPolyDP(c, 2.3/(CELL/up), True)], value)
    small = cv2.resize(drawn.astype(np.float32), cover.shape[::-1], interpolation=cv2.INTER_AREA)
    return (np.rint(small*5)*3).astype(np.uint8)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('regions', nargs='+', choices=REGION)
    parser.add_argument('--preview', type=Path)
    args = parser.parse_args()
    for region in args.regions:
        lo, mask = build(region)
        ny, nx = mask.shape
        # two cells to a byte, each row's difference from the one before
        even = np.pad(mask, ((0, 0), (0, nx % 2)))
        d = (even.astype(int)-np.vstack((np.zeros((1, even.shape[1]), int), even[:-1]))) & 15
        raw = (d[:, ::2] | d[:, 1::2] << 4).astype(np.uint8).tobytes()
        data = zlib.compress(raw, 9, wbits=-15)
        (ASSETS / f'{region}_paved.bin').write_bytes(data)
        print(region, json.dumps(dict(x0=float(lo[0]), y0=float(lo[1]), spacing=CELL, nx=int(nx), ny=int(ny))), len(data), 'bytes', flush=True)
        if args.preview:
            cv2.imwrite(str(args.preview / f'{region}_paved.png'), (mask[::-1]*17).astype(np.uint8))
