"""Surface classes beyond the road edge, from straightened orthophoto strips (see spa_strips.py).

Per pixel (rows along the track, columns = metres beyond the white-line centre):
  2024 RGB (sharp, September) carries colour and brightness; 2026 colour-infrared gives NDVI, which separates
  living vegetation from green paint; 2025 spring and 2026 RGB fill in where 2024 is in deep shadow.
Classes (game SURF codes where they exist): 2 grass/vegetation, 3 gravel, 4 paved (asphalt or concrete),
  plus paint colours on paved ground (PAINT_*), and 0 = unknown (objects, cars, deep shadow, no data).
"""
import numpy as np
from scipy.ndimage import uniform_filter

UNKNOWN, GRASS, GRAVEL, PAVED = 0, 2, 3, 4
PAINT_NONE, PAINT_WHITE, PAINT_RED, PAINT_YELLOW, PAINT_GREEN, PAINT_BLUE = 0, 1, 2, 3, 4, 5
PAINT_NAMES = {PAINT_NONE: 'none', PAINT_WHITE: 'white', PAINT_RED: 'red', PAINT_YELLOW: 'yellow',
               PAINT_GREEN: 'green', PAINT_BLUE: 'blue'}

NDVI_VEG = 0.28
# Gravel colour in the 2024 flight (per circuit: measured on known beds; Spa: Bruxelles and Bus Stop beds) and its
# smoothness: a bed is uniform at 0.25 m, painted stripes and kerbs are not.
GRAVEL_RGB = {'spa': ((0.80, 0.95), (0.74, 0.88), (0.62, 0.80))}
GRAVEL_STD = 0.02


def features(X, side):
    f = lambda k: X[k + side].astype(np.float32) / 255
    a, b, c, ir = f('2024'), f('2026'), f('2025p'), f('2026ir')
    ndvi = (ir[..., 0] - b[..., 0]) / np.maximum(ir[..., 0] + b[..., 0], 1e-3)
    return a, b, c, ndvi


def classify(a, b, c, ndvi, circuit='spa'):
    """Per-pixel (class, paint)."""
    r, g, bl = a[..., 0], a[..., 1], a[..., 2]
    lum = a.mean(-1); sat = a.max(-1) - a.min(-1)
    shadow = lum < 0.2
    # deep 2024 shadow: take colour from the spring flight instead
    r = np.where(shadow, c[..., 0], r); g = np.where(shadow, c[..., 1], g); bl = np.where(shadow, c[..., 2], bl)
    lum = (r + g + bl) / 3; sat = np.maximum(np.maximum(r, g), bl) - np.minimum(np.minimum(r, g), bl)
    cls = np.zeros(lum.shape, np.uint8); paint = np.zeros(lum.shape, np.uint8)
    nodata = (a.max(-1) == 0) & (b.max(-1) == 0)
    veg = (ndvi > NDVI_VEG) | ((ndvi > 0.18) & (g > r + 0.03) & (g > bl + 0.03) & (lum < 0.45))
    green = (g - r > 0.18) & (g > bl + 0.06) & (ndvi < 0.2)
    red = (r - np.maximum(g, bl) > 0.22)
    yellow = (r > 0.55) & (g > 0.5) & (bl < 0.75 * g) & (r - bl > 0.25)
    blue = (bl - np.maximum(r, g) > 0.08) & (lum < 0.8)
    white = (lum > 0.72) & (sat < 0.1)
    lum24 = a.mean(-1)
    m = uniform_filter(lum24, 3); std = np.sqrt(np.maximum(uniform_filter(lum24 ** 2, 3) - m ** 2, 0))
    (r0, r1), (g0, g1), (b0, b1) = GRAVEL_RGB[circuit]
    gravel = ((r >= r0) & (r <= r1) & (g >= g0) & (g <= g1) & (bl >= b0) & (bl <= b1) & (r - g > 0.03) & (g - bl > 0.05)
              & (std < GRAVEL_STD) & ~yellow)
    # faded paint: pale yellow (cream) and pink stripes
    yellow |= (lum > 0.72) & (bl < 0.88 * g) & (r - bl > 0.12) & ~gravel
    red |= (r - np.maximum(g, bl) > 0.15) & (lum > 0.55) & ~yellow
    asphalt = (lum < 0.6) & (sat < 0.13)
    cls[asphalt] = PAVED
    cls[white] = PAVED; paint[white] = PAINT_WHITE
    cls[gravel] = GRAVEL
    for m, p in ((yellow, PAINT_YELLOW), (red, PAINT_RED), (green, PAINT_GREEN), (blue, PAINT_BLUE)):
        cls[m] = PAVED; paint[m] = p
    cls[veg & ~green] = GRASS; paint[veg & ~green] = PAINT_NONE
    cls[nodata] = UNKNOWN
    return cls, paint


def mode_filter(cls, classes=(GRASS, GRAVEL, PAVED), along=9, across=3):
    """Majority over a window (rows x columns); unknown pixels take the local majority of the known ones."""
    votes = np.stack([uniform_filter((cls == k).astype(np.float32), (along, across), mode='nearest') for k in classes])
    best = np.asarray(classes, np.uint8)[votes.argmax(0)]
    return np.where(votes.max(0) > 0, best, UNKNOWN).astype(np.uint8)


def paint_filter(paint, cls, along=5, across=1):
    """Majority paint (none included) over a window, on paved cells only: specks and tyre marks drop out."""
    codes = (PAINT_NONE, PAINT_WHITE, PAINT_RED, PAINT_YELLOW, PAINT_GREEN, PAINT_BLUE)
    p = np.where(cls == PAVED, paint, PAINT_NONE)
    votes = np.stack([uniform_filter((p == k).astype(np.float32), (along, across), mode='nearest') for k in codes])
    return np.where(cls == PAVED, np.asarray(codes, np.uint8)[votes.argmax(0)], PAINT_NONE).astype(np.uint8)


PALETTE = {UNKNOWN: (255, 0, 255), GRASS: (40, 150, 40), GRAVEL: (225, 205, 150), PAVED: (90, 90, 90)}
PAINT_RGB = {PAINT_WHITE: (250, 250, 250), PAINT_RED: (220, 30, 30), PAINT_YELLOW: (250, 220, 0),
             PAINT_GREEN: (0, 200, 140), PAINT_BLUE: (40, 80, 230)}


def colourise(cls, paint=None):
    im = np.zeros(cls.shape + (3,), np.uint8)
    for k, col in PALETTE.items():
        im[cls == k] = col
    if paint is not None:
        for k, col in PAINT_RGB.items():
            im[(paint == k) & (cls == PAVED)] = col
    return im
