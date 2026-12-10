"""Measure a hand-chosen stretch of one kerb: python kerb_measure.py <circuit> <side> <sA> <sB> [<side> <sA> <sB> ...]

Over the rows sA..sB, the mean across-track profiles of kerb colour and block alternation, and the kerb band's
inner and outer edges from their half-plateau crossings (kerbs.band_edges), per flight. The stretch is chosen by
eye on kerb_sheet.py images: only the full-width body of a kerb, never its tapers.
"""
import sys

import numpy as np

from common import DATA, strip_flights
import kerbs as K


def measure(X, side, sA, sB, flights=None):
    e, s = X['e'], X['s']
    band = (e >= -0.5) & (e <= K.E1)
    r = np.flatnonzero((s >= sA) & (s <= sB))
    out = {}
    for f in flights or strip_flights(X):
        c, fl = K.signal(X[f + side][r][:, band])
        out[f] = K.band_edges(c.mean(0), fl.mean(0), e[band])
    return out


if __name__ == '__main__':
    X = np.load(DATA / sys.argv[1] / 'strips_lap.npz')
    a = sys.argv[2:]
    for i in range(0, len(a), 3):
        side, sA, sB = a[i], float(a[i + 1]), float(a[i + 2])
        m = measure(X, side, sA, sB)
        print('%s %7.1f-%7.1f  ' % (side, sA, sB) + '  '.join('%s %s' % (f, ('%.2f..%.2f w %.2f pl %.2f' % (v[0], v[1], v[1] - v[0], v[2])) if v else '-') for f, v in m.items()))
