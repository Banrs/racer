"""Iterative centreline from tracked edges.

Pass k: track both edges across a reference line, take the mid-line, smooth the lateral offsets (not the positions,
which would cut corners), resample at uniform arc length, and use it as the next reference.
"""
import numpy as np

from common import tangents_closed, circular_smooth, resample_closed
from edges import cross_profiles, classify, boundary_scores, viterbi_edge


def edge_evidence(rgb_sampler, ref, nir_sampler=None, D=18.0):
    t, nr = tangents_closed(ref)
    offs, rgb = cross_profiles(rgb_sampler, ref, nr, D=D)
    nir = None
    if nir_sampler is not None:
        _, irp = cross_profiles(nir_sampler, ref, nr, D=D)
        nir = irp[..., 0]
    cls = classify(rgb[..., :3], nir, offs)
    return offs, cls, [boundary_scores(offs, cls, s) for s in (0, 1)]


def track_edges(rgb_sampler, ref, nir_sampler=None, D=18.0, dmin=0.5, dmax=17.0, smooth=8.0, jump=0.35,
                anchors=(None, None), extra=None):
    """extra: optional list of (weight, scores pair) from other images, added to this image's scores."""
    offs, cls, sc = edge_evidence(rgb_sampler, ref, nir_sampler, D)
    out = []
    for side in (0, 1):
        s = sc[side]
        if extra:
            s = s + sum(w * e[side] for w, e in extra)
        d, ev = viterbi_edge(offs, s, side, dmin=dmin, dmax=dmax, smooth=smooth, jump=jump, anchors=anchors[side])
        out.append((d, ev))
    return out[0][0], out[1][0], out[0][1], out[1][1], (offs, cls, sc)


def recentre(ref, dl, dr, sigma=1.5):
    t, nr = tangents_closed(ref)
    mid = circular_smooth((dl + dr) / 2, sigma)
    c = ref + nr * mid[:, None]
    c, L = resample_closed(c, 1.0)
    return c, L
