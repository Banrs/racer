"""Game assets for a surveyed circuit (generic part). See spa_export.py for a driver.

Assets (all little-endian, deflate-raw; decoded by src/world/track/surveyedroad.js decodeSurvey):
  <id>_centerline.bin  float32 rows [x, y] (game map frame: metres east/north of the control line), each row stored
                       as the uint32 difference from the row before, byte planes shuffled.
  <id>_profile.bin     float32 rows of 45 columns (PROFILE_COLUMNS), same packing. Per station: centre height, then
                       per side (left, right; 22 columns): stripe, kerbStart, kerbWidth, wall (lateral offsets from the
                       centreline), crown x7 (heights at kerbStart*(j+1)/8), roadY, kerbH, kerbRamp, kerbDrop (the
                       kerb's cross-section, finish_survey.py), outerY, nearY, midY, farY, wallY, shelfY, lane (the
                       shelf's outer offset where a pit lane lies beyond the barrier, else 0: the shelf is wall + 3).
                       (A driver measures the 39-column form without the kerb triple; finish_survey.widen adds it.)
                       Heights are metres above the circuit datum.
  <id>_sections.bin    JSON rows [left run width, right run width, left bands, right bands, left paint, right paint]
                       (track.js runoffMap): run width = white line to barrier; bands = [end, SURF] pairs (paint:
                       [end, PAINT]) in cells of `step` m from the white-line centre. A cell takes the band its centre
                       is in; an end is the cell edge (integer) or, where the exact boundary is known (the run-off
                       inventory), that boundary to 0.01 cell (cell_end, with_fractions): the game draws it there.
"""
import json
import math
import zlib

import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d

SURF_KERB, SURF_GRASS, SURF_GRAVEL, SURF_RUNOFF = 1, 2, 3, 4


def pack_rows(F):
    """float32 (n, cols) -> deflate-raw bytes in decodeSurvey's layout."""
    F = np.ascontiguousarray(F, '<f4')
    n, cols = F.shape
    u = F.view('<u4').ravel().astype(np.uint64)
    d = u.copy()
    d[cols:] = (u[cols:] - u[:-cols]) % (1 << 32)
    planes = d.astype('<u4').view(np.uint8).reshape(-1, 4).T.ravel()
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    return co.compress(planes.tobytes()) + co.flush()


def unpack_rows(b, cols):
    raw = np.frombuffer(zlib.decompress(b, -15), np.uint8)
    n = len(raw) // 4
    u = raw.reshape(4, n).T.copy().view('<u4').ravel().astype(np.uint64)
    u = u.reshape(-1, cols)
    u = np.cumsum(u, axis=0) % (1 << 32)
    return u.astype('<u4').view('<f4')


def pack_json(obj):
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    return co.compress(json.dumps(obj, separators=(',', ':')).encode()) + co.flush()


class LaneSurface:
    """The fitted road surface (surface.fit_surface output on the lap): heights at any lateral offset per station,
    linear between lanes and extrapolated with the outermost lanes' slope beyond them."""

    def __init__(self, F, off):
        self.F, self.off = F, off

    def at(self, d):
        """d: (n, k) signed lateral offsets (left +) per lap station. Returns (n, k) heights."""
        d = np.asarray(d, float)
        out = np.empty(d.shape)
        for i in range(len(self.F)):
            o, z, x = self.off[i], self.F[i], d[i]
            y = np.interp(x, o, z)
            hi = x > o[-1]; lo = x < o[0]
            y[hi] = z[-1] + (z[-1] - z[-2]) / (o[-1] - o[-2]) * (x[hi] - o[-1])
            y[lo] = z[0] + (z[0] - z[1]) / (o[1] - o[0]) * (o[0] - x[lo])
            out[i] = y
        return out


class Terrain:
    """Smoothed terrain beside the road on a lap strip grid (rows every ds_row m of lap station, columns e beyond the
    side's white-line centre): median over 2 m x 0.75 m, then Gaussian sigma 1.5 m along the track."""

    def __init__(self, T, e, ds_row):
        T = np.asarray(T, float)
        fill = np.nanmedian(T, axis=1, keepdims=True)
        T = np.where(np.isfinite(T), T, fill)
        T = median_filter(T, size=(max(1, int(round(2.0 / ds_row)) | 1), 3), mode='wrap')
        self.T = gaussian_filter1d(T, 1.5 / ds_row, axis=0, mode='wrap')
        self.e, self.ds = e, ds_row

    def at_stations(self, e):
        """e: (n, k) offsets beyond the edge at lap stations 0..n-1 (1 per metre). Returns (n, k)."""
        e = np.asarray(e, float)
        rows = np.round(np.arange(len(e)) / self.ds).astype(int) % len(self.T)
        out = np.empty(e.shape)
        for i, r in enumerate(rows):
            out[i] = np.interp(e[i], self.e, self.T[r])
        return out


def cell_end(x):
    """The cell a band's end in sections.bin stops before: ends are in cells, an integer (a cell edge) or a fraction (to
    0.01 cell: the boundary between two cell centres, track.js runoffMap); a cell takes the band its centre is in."""
    return int(x) if float(x).is_integer() else int(math.ceil(x - 0.5))


def exact_end(x, c):
    """An exact boundary x (in cells) as the end of a run that stops before cell c: x to 0.01 cell where that lies
    between the centres of cells c - 1 and c, else the cell edge c."""
    v = round(float(x), 2)
    return v if cell_end(v) == c and not v.is_integer() else int(c)


def run_edges(runs):
    """The exact boundaries of [end, code, ...] runs: (position in cells, code before, code after) per fractional end."""
    return [(runs[j], runs[j + 1], runs[j + 3]) for j in range(0, len(runs) - 2, 2) if not float(runs[j]).is_integer()]


def with_fractions(runs, edges):
    """[end, code, ...] runs (integer cell ends) with each end replaced by the exact boundary it stands for: the one
    of `edges` (boundary positions in cells between the codes either side) that falls between the two cells' centres.
    An end with no such boundary, or two of them (a band thinner than a cell between), stays on the cell edge."""
    out = list(runs)
    for j in range(0, len(runs) - 2, 2):
        c, a, b = runs[j], runs[j + 1], runs[j + 3]
        x = [p for p, pa, pb in edges if pa == a and pb == b and cell_end(round(float(p), 2)) == c]
        if len(x) == 1:
            out[j] = exact_end(x[0], c)
    return out


def bands_rle(labels, step, run_cells):
    """labels: per-cell SURF codes from the white-line centre outward; truncated at run_cells; -> [end, code, ...]."""
    out = []
    lab = labels[:max(1, run_cells)]
    k = 0
    while k < len(lab):
        j = k
        while j + 1 < len(lab) and lab[j + 1] == lab[k]:
            j += 1
        out += [int(j + 1), int(lab[k])]
        k = j + 1
    return out
