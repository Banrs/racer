"""Kerb measurement helpers for hand-annotated kerbs (kerb_measure.py, kerb_build.py).

Kerbs are not detected or segmented automatically: each one is read by eye on close-up orthophoto strips
(kerb_sheet.py) and checked against onboard footage, and only its hand-chosen full-width stretches are measured here.
Strips: rows along the track, columns e = m beyond the side's white-line centre.
"""
import numpy as np

E1 = 4.0                    # outer limit of the across-track profiles measured (m beyond the line centre)


def colour_masks(A):
    A = A.astype(np.float32) / 255
    r, g, b = A[..., 0], A[..., 1], A[..., 2]
    lum = A.mean(-1); sat = A.max(-1) - A.min(-1)
    red = (r - np.maximum(g, b)) > 0.2
    yellow = (r > 0.55) & (g > 0.5) & (b < 0.75 * g) & (r - b > 0.25) & ~red
    white = (lum > 0.7) & (sat < 0.14)
    return red, yellow, white


def signal(A):
    """Per cell: kerb-coloured (red or yellow), and the along-track alternation of red, yellow and white (kerb blocks
    alternate every metre or so; painted run-off, grass and lines do not)."""
    red, yellow, white = colour_masks(A)
    flip = np.zeros(red.shape, np.float32)
    for m in (red, yellow, white):
        flip[:-1] += np.abs(np.diff(m.astype(np.int8), axis=0))
    flip[-1] = flip[-2]
    return (red | yellow).astype(np.float32), flip


def band_edges(col, flip, eb, start_max=1.0):
    """The kerb band in mean across-track profiles of colour and alternation over columns eb (m beyond the line
    centre): g = sqrt(colour x alternation) is a blurred step at each edge, so its half-plateau crossings (linear
    between columns) are the edges to a fraction of a column. Returns (inner, outer, plateau) or None."""
    g = np.sqrt(np.clip(col, 0, None) * np.clip(flip, 0, None))
    if g.max() < 0.06:
        return None
    half = 0.5 * g.max()
    for _ in range(3):
        on = g >= half
        k = np.flatnonzero(on & (eb <= start_max))
        if not len(k):
            return None
        j0 = j1 = k[0]
        while j0 > 0 and on[j0 - 1]:
            j0 -= 1
        while j1 + 1 < len(eb) and on[j1 + 1]:
            j1 += 1
        plateau = float(np.median(g[j0:j1 + 1]))
        half = 0.5 * plateau
    on = g >= half
    while j0 > 0 and on[j0 - 1]:
        j0 -= 1
    while j0 < j1 and not on[j0]:
        j0 += 1
    while j1 + 1 < len(eb) and on[j1 + 1]:
        j1 += 1
    while j1 > j0 and not on[j1]:
        j1 -= 1

    def cross(ja, jb):                          # g[ja] >= half > g[jb]
        t = (g[ja] - half) / max(g[ja] - g[jb], 1e-6)
        return eb[ja] + (eb[jb] - eb[ja]) * t
    inner = cross(j0, j0 - 1) if j0 > 0 else eb[0]
    outer = cross(j1, j1 + 1) if j1 + 1 < len(eb) else eb[-1]
    return inner, outer, plateau
