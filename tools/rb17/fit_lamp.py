"""Rebuild the headlamp's outline (FIT.lampOutline in fitdata.js) from its trace laid on the present skin.

usage: python tools/rb17/fit_lamp.py [--view 002] [--check 001,010] [--n 1600] [--m 400] [--no-write]

The trace of the lamp's opening in one photograph (tools/rb17/out/traces.json, made by photo.py) is laid on the
forebody's skin (deckray.mjs) and split at the head of the pod and at the tip of the strip into its two long sides.
The generator pairs the sides point by point (forebody.js _lamp: x along the lamp, a across it). Pairing them by
equal fractions of their own lengths, as fit_deck.py did, matched unequal sides: the line between the pairs bowed
and the head came out as a point, so the pod's floor, seal and cover followed a banana instead of the straight slot
of the photographs. Here a medial line is drawn between the sides and each side is cut square to it, so x is the
same distance along the lamp on both sides and the head stays round.

--check projects the result into other photographs and reports the distance to their traces of the lamp.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tri  # noqa: E402
from measure import resample  # noqa: E402

OUT = HERE / "out"
FITDATA = HERE.parents[1] / "src" / "world" / "cars" / "rb17" / "fitdata.js"


def arc(q):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]


def at_arc(q, u):
    a = arc(q)
    return np.column_stack([np.interp(u, a, q[:, k]) for k in range(q.shape[1])])


def fair(q, step, cutoff, pin=True):
    """Fair an evenly spaced open polyline: waves shorter than `cutoff` go; the end points stay where they are."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    n = len(q)
    lam = (cutoff / (2 * np.pi * step)) ** 4
    D = sp.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
    w = np.ones(n)
    if pin:
        w[0] = w[-1] = 1e9
    A = (sp.diags(w) + lam * D.T @ D).tocsc()
    return np.column_stack([spsolve(A, w * q[:, k]) for k in range(q.shape[1])])


def cut(c, n, side, sign):
    """Where the line c + t n, t of the given sign, first meets the polyline `side`."""
    a, d = side[:-1], np.diff(side, axis=0)
    det = -n[0] * d[:, 1] + n[1] * d[:, 0]
    r = a - c
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (-r[:, 0] * d[:, 1] + r[:, 1] * d[:, 0]) / det
        u = (n[0] * r[:, 1] - n[1] * r[:, 0]) / det
    ok = (np.abs(det) > 1e-14) & (u >= -1e-9) & (u <= 1 + 1e-9) & (sign * t >= -1e-6)
    if not ok.any():
        return None
    k = int(np.argmin(np.where(ok, np.abs(t), np.inf)))
    return c + t[k] * n


def normals(q):
    T = np.gradient(q, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    return np.column_stack([-T[:, 1], T[:, 0]])


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--view", default="002")
    cli.add_argument("--check", default="001,010")
    cli.add_argument("--n", type=int, default=1600, help="points laid on the skin round the whole outline")
    cli.add_argument("--m", type=int, default=400, help="pairs written to fitdata.js")
    cli.add_argument("--no-write", action="store_true")
    args = cli.parse_args()

    traces = json.loads((OUT / "traces.json").read_text())
    cam, px = tri.view_of(traces[f"lamp.{args.view}"])
    px = resample(px, np.linalg.norm(np.diff(px, axis=0), axis=1).sum() / args.n, closed=True)
    hits = tri.skin_hits(cam.C, cam.ray(px))
    keep = [h is not None for h in hits]
    P = np.array([h for h in hits if h is not None])
    print(f"lamp from {args.view}: {len(P)} of {len(hits)} points on the skin")

    # Head of the pod (its aftmost end, along the pod's own axis) and tip of the strip (its inboard end).
    plan = P[:, :2]
    tip = int(np.argmin(plan[:, 1]))
    pod = plan[plan[:, 0] > plan[:, 0].max() - 0.18]
    axis = np.linalg.svd(pod - pod.mean(0))[2][0]
    axis = axis if axis[0] > 0 else -axis
    apex = int(np.argmax((plan - pod.mean(0)) @ axis - 10.0 * (plan[:, 0] < plan[:, 0].max() - 0.18)))
    m = len(plan)
    one = plan[[(apex + k) % m for k in range((tip - apex) % m + 1)]]
    two = plan[[(apex - k) % m for k in range((apex - tip) % m + 1)]]
    K = 600
    A = at_arc(one, np.linspace(0, arc(one)[-1], K))
    B = at_arc(two, np.linspace(0, arc(two)[-1], K))
    aft, brow = (one, two) if A[K // 2, 0] > B[K // 2, 0] else (two, one)
    A, B = (A, B) if aft is one else (B, A)

    # Medial line: start from the midpoints of the arc-fraction pairs, then cut both sides square to the line,
    # take the midpoints of the cuts and fair the line again.
    mid = (A + B) / 2
    side_sign = np.sign(np.einsum("ij,ij->i", A - mid, normals(mid))[K // 4:3 * K // 4].mean())
    for _ in range(6):
        L = arc(mid)[-1]
        mid = fair(at_arc(mid, np.linspace(0, L, K)), L / (K - 1), 0.035)
        N = normals(mid)
        new = mid.copy()
        for k in range(1, K - 1):
            pa, pb = cut(mid[k], N[k], aft, side_sign), cut(mid[k], N[k], brow, -side_sign)
            if pa is not None and pb is not None:
                new[k] = (pa + pb) / 2
        mid = new
    L = arc(mid)[-1]
    mid = fair(at_arc(mid, np.linspace(0, L, K)), L / (K - 1), 0.035)

    # The pairs: the sides cut square to the medial line at even steps along it.
    M = args.m
    line = at_arc(mid, np.linspace(0, L, M))
    N = normals(line)
    pa, pb = [aft[0]], [brow[0]]
    for k in range(1, M - 1):
        a = cut(line[k], N[k], aft, side_sign)
        b = cut(line[k], N[k], brow, -side_sign)
        if a is None or b is None:      # past the end of a side: hold the last pair's shape
            a = pa[-1] if a is None else a
            b = pb[-1] if b is None else b
        pa.append(a)
        pb.append(b)
    pa.append(aft[-1])
    pb.append(brow[-1])
    pa, pb = np.array(pa), np.array(pb)
    width = np.linalg.norm(pa - pb, axis=1)
    step_a = np.linalg.norm(np.diff(pa, axis=0), axis=1)
    step_b = np.linalg.norm(np.diff(pb, axis=0), axis=1)
    print(f"  {M} pairs along {L * 1000:.0f} mm; widest {width.max() * 1000:.1f} mm; "
          f"largest step along a side {max(step_a.max(), step_b.max()) * 1000:.1f} mm")
    head = [f"{x * 1000:.1f}" for x in width[:12]]
    print(f"  width over the head (mm): {' '.join(head)}")

    for v in [c for c in args.check.split(",") if c]:
        other = traces[f"lamp.{v}"]
        cam_c, px_c = tri.view_of(other)
        outline = np.vstack([pa, pb[::-1]])
        h = np.interp(np.arange(len(outline)), np.arange(len(outline)), np.zeros(len(outline)))
        # heights: nearest laid point of the trace
        d2 = ((outline[:, None, :] - plan[None, :, :]) ** 2).sum(-1)
        pts = np.column_stack([outline, P[np.argmin(d2, axis=1), 2]])
        proj, depth = cam_c.project(pts)
        d = tri.distance_to_polyline(proj, np.vstack([px_c, px_c[0]])) * depth / cam_c.f * 1000
        print(f"  against the trace in {v}: mean {d.mean():.1f} mm, 90% within {np.percentile(d, 90):.1f} mm")

    if args.no_write:
        return
    num = lambda v: "[" + ",".join(f"{x:.4f}" for x in np.ravel(v)) + "]"
    line_js = f"  lampOutline: {{ aft: {num(pa)}, brow: {num(pb)} }},"
    text = FITDATA.read_text()
    text, count = re.subn(r"^  lampOutline: .*$", lambda _: line_js, text, flags=re.M)
    assert count == 1, count
    FITDATA.write_text(text, encoding="utf-8", newline="\n")
    print(f"  wrote lampOutline to {FITDATA.relative_to(HERE.parents[1])}")


if __name__ == "__main__":
    main()
