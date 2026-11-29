"""Refits the car's top skin as one fair height field.

    python tools/rb17/skin/solve.py [--config tools/rb17/skin/config.json] [--no-write] [--tag NAME]

Reads prior.json (tools/rb17/skin/export.mjs): the generator's present top skin on a grid, and the lines it must be
held along. Solves for the bicubic B-spline field h(s, w) that is as fair as a thin plate can be while

  - meeting the surfaces it shares an edge with (the canopy's sill, the first row of the nose skirt) in height, and
    the skirt in slope as well;
  - passing through the lines measured in the photographs;
  - passing through the present skin's own feature lines, each first faired along its length;
  - staying near the present skin elsewhere, weakly: only its long waves survive (config "cutoff").

Two walls are too steep for such a field: the front fender's flank and the wheel-side wall of the rear haunch
(src/world/cars/rb17/banks.js). Each is a rounded ramp of fixed section whose rise along its length is an unknown of
the same solve, so the skin under a bank is as fair as the skin beside it. banks.json (banks.mjs) holds the ramps.

Writes src/world/cars/rb17/skin.js, and TAG.json / TAG_base.json (the layout of prior.json) for view.py and
sections.py. Car frame [s aft, w right, h up] in metres. The field is even in w.
"""
import json, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
argv = sys.argv[1:]
def opt(flag, default=None):
    if flag in argv:
        i = argv.index(flag); v = argv[i + 1]; del argv[i:i + 2]; return v
    return default
CFG = json.loads(Path(opt("--config", HERE / "config.json")).read_text())
TAG = opt("--tag", "solved")
WRITE = "--no-write" not in argv
P = json.loads((HERE / "prior.json").read_text())
G = P["grid"]
RAILS = {r["name"]: r for r in P["rails"]}
BANKS = json.loads((HERE / "banks.json").read_text())["banks"]

S0, S1, W1, DS = CFG["s0"], CFG["s1"], CFG["w1"], CFG["knot"]
NS = int(round((S1 - S0) / DS)) + 3      # coefficient i sits at S0 + (i - 1) DS
NW = int(round(W1 / DS)) + 2             # stored column k sits at k DS; the column at -DS mirrors column 1
DB = CFG.get("bank_knot", 0.05)          # knots of a bank's rise along its length
NB = {k: int(round((b["s1"] - b["s0"]) / DB)) + 3 for k, b in BANKS.items()}
OFF = {}; NTOT = NS * NW
for k in BANKS: OFF[k] = NTOT; NTOT += NB[k]


def bas(t, order):
    u = 1 - t
    if order == 0: return np.stack([u ** 3 / 6, (3 * t ** 3 - 6 * t * t + 4) / 6, (-3 * t ** 3 + 3 * t * t + 3 * t + 1) / 6, t ** 3 / 6])
    if order == 1: return np.stack([-u * u / 2, (9 * t * t - 12 * t) / 6, (-9 * t * t + 6 * t + 3) / 6, t * t / 2])
    return np.stack([u, 3 * t - 2, -3 * t + 1, t])


def stencil(s, w, a=0, b=0):
    """Columns and values of d^(a+b) h / ds^a dw^b of the field at the points (s, w): two [n, 16] arrays."""
    s = np.asarray(s, float); w = np.abs(np.asarray(w, float))
    fx = np.clip((s - S0) / DS, 0, NS - 3 - 1e-9); fy = np.clip(w / DS, 0, NW - 2 - 1e-9)
    ix = np.floor(fx).astype(int); iy = np.floor(fy).astype(int)
    bx = bas(fx - ix, a) / DS ** a; by = bas(fy - iy, b) / DS ** b
    cols = (ix[None, None] + np.arange(4)[:, None, None]) * NW + np.abs(iy[None, None] + np.arange(4)[None, :, None] - 1)
    vals = bx[:, None] * by[None]
    return cols.reshape(16, -1).T, vals.reshape(16, -1).T


def bank_stencil(name, s, shape):
    """Columns and values of rise(s) * shape for one bank: [n, 4]."""
    b = BANKS[name]; f = np.clip((np.asarray(s, float) - b["s0"]) / DB, 0, NB[name] - 3 - 1e-9)
    i = np.floor(f).astype(int); v = bas(f - i, 0) * np.asarray(shape, float)[None]
    return (OFF[name] + i[None] + np.arange(4)[:, None]).T, v.T


def with_banks(s, w, shapes):
    """Stencil of the whole skin (field plus banks) at points whose bank shapes are given per bank."""
    c, v = stencil(s, w)
    for name in BANKS:
        cb, vb = bank_stencil(name, s, shapes[name]); c = np.hstack([c, cb]); v = np.hstack([v, vb])
    return c, v


class System:
    def __init__(self): self.r, self.c, self.v, self.b, self.n = [], [], [], [], 0
    def add(self, cols, vals, target, weight):
        n = len(target); weight = np.broadcast_to(np.asarray(weight, float), (n,))
        self.r.append(np.repeat(np.arange(self.n, self.n + n), cols.shape[1])); self.c.append(cols.ravel())
        self.v.append((vals * weight[:, None]).ravel()); self.b.append(np.asarray(target, float) * weight); self.n += n
    def solve(self):
        A = sp.coo_matrix((np.concatenate(self.v), (np.concatenate(self.r), np.concatenate(self.c))), shape=(self.n, NTOT)).tocsr()
        b = np.concatenate(self.b)
        N = (A.T @ A + 1e-9 * sp.identity(NTOT)).tocsc()
        return splu(N).solve(A.T @ b)


def whittaker(y, step, cutoff, closed=False):
    """Fair y along a line sampled every `step` metres: waves shorter than `cutoff` go."""
    n = len(y)
    if not cutoff or n < 5: return np.asarray(y, float)
    lam = (cutoff / (2 * np.pi * step)) ** 4
    if closed:
        idx = np.arange(n)
        D = sp.coo_matrix((np.tile([1.0, -2.0, 1.0], n), (np.repeat(idx, 3), np.stack([idx, (idx + 1) % n, (idx + 2) % n], 1).ravel())), shape=(n, n)).tocsr()
    else:
        D = sp.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)).tocsr()
    return splu((sp.identity(n) + lam * D.T @ D).tocsc()).solve(np.asarray(y, float))


def seg_dist(ps, pw, line, closed=False):
    """Distance in plan from points to a polyline."""
    a = np.asarray(line, float)[:, :2]
    b = np.roll(a, -1, 0) if closed else a[1:]
    if not closed: a = a[:-1]
    best = np.full(ps.shape, np.inf)
    for (x0, y0), (x1, y1) in zip(a, b):
        dx, dy = x1 - x0, y1 - y0; L = dx * dx + dy * dy or 1e-12
        t = np.clip(((ps - x0) * dx + (pw - y0) * dy) / L, 0, 1)
        best = np.minimum(best, np.hypot(ps - x0 - t * dx, pw - y0 - t * dy))
    return best


# ---- the present skin ---------------------------------------------------------------------------------------
gs0, gd, gns, gnw = G["s0"], G["d"], G["ns"], G["nw"]
prior_h = np.asarray(G["h"], float).reshape(gns, gnw) * G["unit"]
mask = np.asarray(G["mask"]).reshape(gns, gnw)
gs = gs0 + gd * np.arange(gns); gw = gd * np.arange(gnw)
GS, GW = np.meshgrid(gs, gw, indexing="ij")
bank_grid = {k: np.asarray(b["grid"], float).reshape(gns, gnw) for k, b in BANKS.items()}

def mask_at(s, w):
    i = np.clip(np.rint((s - gs0) / gd).astype(int), 0, gns - 1); j = np.clip(np.rint(np.abs(w) / gd).astype(int), 0, gnw - 1)
    return mask[i, j]


sysm = System()

# ---- fairness: the thin-plate energy of the field, sampled at the middle of every half-knot cell ---------------
FD = DS / 2
fs = S0 + FD * (np.arange(int(round((S1 - S0) / FD))) + .5); fw = FD * (np.arange(int(round(W1 / FD))) + .5)
FS, FW = [x.ravel() for x in np.meshgrid(fs, fw, indexing="ij")]
omega = np.where(mask_at(FS, FW) > 0, 1.0, CFG["outside"])
for name, (width, factor) in CFG.get("creases", {}).items():
    r = RAILS[name]; d = seg_dist(FS, FW, r["pts"], r.get("closed", False))
    omega = np.where(d < width, np.minimum(omega, factor), omega)
for (a, b, k) in ((2, 0, 1.0), (1, 1, np.sqrt(2.0)), (0, 2, 1.0)):
    c, v = stencil(FS, FW, a, b)
    sysm.add(c, v, np.zeros(len(FS)), k * FD * np.sqrt(omega))

# ---- the present skin, weakly ----------------------------------------------------------------------------------
LAM = (2 * np.pi / CFG["cutoff"]) ** 4
region = np.ones_like(prior_h)
for item in CFG.get("regions", []):
    inside = (GS > item["s"][0]) & (GS < item["s"][1]) & (GW > item["w"][0]) & (GW < item["w"][1])
    if "mask" in item: inside &= np.isin(mask, item["mask"])
    region = np.where(inside, region * item["factor"], region)
for m, factor in CFG["trust"].items():
    region = np.where(mask == int(m), region * factor, region)
use = (mask > 0) & (region > 0)
c, v = with_banks(GS[use], GW[use], {k: bank_grid[k][use] for k in BANKS})
sysm.add(c, v, prior_h[use], gd * np.sqrt(LAM * region[use]))

# ---- rails -----------------------------------------------------------------------------------------------------
report = []
fair = {}
for name, rc in CFG["rails"].items():
    r = RAILS[name]; pts = np.asarray(r["pts"], float); closed = r.get("closed", False)
    s, w, h = pts[:, 0], pts[:, 1], pts[:, 2].copy()
    if rc.get("measured") and "measured" in r: h = np.asarray(r["measured"], float)
    seg = np.hypot(np.diff(s, append=s[0] if closed else s[-1]), np.diff(w, append=w[0] if closed else w[-1]))
    step = float(np.median(seg[seg > 0]))
    keep = np.ones(len(s), bool)
    if "range" in rc: keep &= (s >= rc["range"][0]) & (s <= rc["range"][1])
    if "min_w" in rc: keep &= w >= rc["min_w"]
    shapes = {k: np.asarray(b["rails"][name], float) for k, b in BANKS.items()}
    target = h.copy()
    if rc.get("smooth"):
        sm = whittaker(h, step, rc["smooth"], closed)
        if "exact_from" in rc:      # held exactly aft of this station, faired forward of it
            k = np.clip((s - rc["exact_from"] + .12) / .12, 0, 1); k = k * k * (3 - 2 * k)
            sm = sm * (1 - k) + h * k
        target = sm
    weight = np.full(len(s), np.sqrt(rc["mu"] * step))
    if name == "skirt": weight = weight * np.sqrt(pts[:, 6])
    fair[name] = dict(s=s, w=w, h=h, target=target, keep=keep, shapes=shapes, weight=weight)
    c, v = with_banks(s[keep], w[keep], {k: shapes[k][keep] for k in BANKS}); sysm.add(c, v, target[keep], weight[keep])
    if rc.get("slope") and r.get("slope"):
        nx, ny, gn = pts[:, 3], pts[:, 4], np.clip(pts[:, 5], -rc.get("slope_cap", 3), rc.get("slope_cap", 3))
        c1, v1 = stencil(s[keep], w[keep], 1, 0); c2, v2 = stencil(s[keep], w[keep], 0, 1)
        sysm.add(np.hstack([c1, c2]), np.hstack([v1 * nx[keep, None], v2 * ny[keep, None]]), gn[keep], weight[keep] * rc["slope"])
    report.append((name, step, np.abs(target - h)[keep].max() * 1000))

# ---- banks: no rise at either end of a bank's run, and a fair rise between ----------------------------------
for name in BANKS:
    n = NB[name]; ends = np.r_[0:3, n - 3:n]
    sysm.add(OFF[name] + ends[:, None], np.ones((6, 1)), np.zeros(6), 1e3)
    k = np.arange(1, n - 1)
    sysm.add(OFF[name] + np.stack([k - 1, k, k + 1], 1), np.tile([1.0, -2.0, 1.0], (len(k), 1)) / DB ** 2, np.zeros(len(k)),
             np.sqrt(DB * CFG.get("bank_breadth", 0.1)) * CFG.get("bank_fair", 1.0))

sol = sysm.solve()
coef = sol[:NS * NW]
rise_c = {k: sol[OFF[k]:OFF[k] + NB[k]] for k in BANKS}


def base(s, w):
    c, v = stencil(np.ravel(s), np.ravel(w)); return (coef[c] * v).sum(1).reshape(np.shape(s))


def rise(name, s):
    b = BANKS[name]; shape = np.shape(s); s = np.ravel(np.asarray(s, float))
    inside = (s > b["s0"]) & (s < b["s1"]); f = np.clip((s - b["s0"]) / DB, 0, NB[name] - 3 - 1e-9)
    i = np.floor(f).astype(int)
    return np.where(inside, (rise_c[name][i[None] + np.arange(4)[:, None]] * bas(f - i, 0)).sum(0), 0).reshape(shape)


def field(s, w, shapes):
    return base(s, w) + sum(rise(k, s) * np.asarray(shapes[k], float) for k in BANKS)


# ---- report ----------------------------------------------------------------------------------------------------
print(f"{NS} x {NW} coefficients at {DS * 1000:.0f} mm; prior cutoff {CFG['cutoff'] * 1000:.0f} mm")
print("rail               pts  faired by (mm)   held to rms / worst (mm)")
for name, step, moved in report:
    f = fair[name]; res = (field(f["s"], f["w"], f["shapes"]) - f["target"]) * 1000
    wt = f["weight"] / f["weight"].max(); k = f["keep"] & (wt > .7)
    print(f"  {name:15s} {k.sum():4d}   {moved:8.2f}      {np.sqrt((res[k] ** 2).mean()):6.2f} / {np.abs(res[k]).max():6.2f}")
flat = base(GS, GW)
new = flat + sum(rise(k, GS) * bank_grid[k] for k in BANKS)
for name in BANKS:
    b = BANKS[name]; ss = np.arange(b["s0"], b["s1"] + 1e-9, .1)
    print(f"  bank {name}: rise (mm) " + " ".join(f"{s:+.1f}:{r * 1000:.0f}" for s, r in zip(ss, rise(name, ss))))
for m, label in ((1, "forebody deck"), (2, "shoulder and haunch"), (3, "openings"), (4, "gilled waist"), (5, "cap beyond lip")):
    d = (new - prior_h)[mask == m] * 1000
    if len(d): print(f"  moved, {label:20s} rms {np.sqrt((d ** 2).mean()):6.2f}  worst {np.abs(d).max():6.2f} mm")

def as_grid(values):
    return dict(G, h=np.rint(np.where(mask > 0, values, 0) / G["unit"]).astype(int).ravel().tolist())
rails_out = [dict(RAILS[n], pts=np.column_stack([f["s"], f["w"], f["target"]]).round(5).tolist()) for n, f in fair.items()]
(HERE / f"{TAG}.json").write_text(json.dumps(dict(frame=P["frame"], grid=as_grid(new), rails=rails_out)))
(HERE / f"{TAG}_base.json").write_text(json.dumps(dict(frame=P["frame"], grid=as_grid(flat), rails=rails_out)))
np.save(HERE / f"{TAG}.npy", coef.reshape(NS, NW))

if WRITE:
    unit = 1e-5
    ints = np.rint(coef / unit).astype(int).reshape(NS, NW)
    rows = ",\n".join("  " + ",".join(str(v) for v in row) for row in ints)
    rises = ",\n".join("  %s: { s0: %s, ds: %s, c: [%s] }" % (k, BANKS[k]["s0"], DB, ",".join(str(int(v)) for v in np.rint(rise_c[k] / unit))) for k in BANKS)
    head = "\n".join([
        "// Generated by tools/rb17/skin/solve.py from tools/rb17/skin/prior.json and config.json. Do not edit by hand.",
        "// The car's top skin: bonnet, front fender caps, shoulders and rear haunches as ONE height field h(s, w), so that",
        "// no joint between two constructions crosses the paint. A fair bicubic uniform B-spline on %.0f mm knots, even in" % (DS * 1000),
        "// w, plus the two steep banks of banks.js, each with its rise along its length (uniform cubic B-spline in s).",
        "// Coefficients in units of %g m. Car frame [s aft, w right, h up], metres." % unit,
        "import { UniformField } from './cad.js';",
        "import { BANKS, bankShape } from './banks.js';",
        "",
        "const SKIN = { s0: %s, ds: %s, ns: %d, w0: 0, dw: %s, nw: %d, unit: %g, c: [" % (S0, DS, NS, DS, NW, unit),
    ])
    tail = "\n".join([
        "] };",
        "const RISE = {",
        rises + ",",
        "};",
        "const _field = new UniformField({ ...SKIN, c: SKIN.c.map(v => v * SKIN.unit) }, true);",
        "function bankRise(name, s) {",
        "  const r = RISE[name], f = (s - r.s0) / r.ds;",
        "  if (f <= 0 || f >= r.c.length - 3) return 0;",
        "  const i = Math.floor(f), t = f - i, u = 1 - t, c = r.c;",
        "  return SKIN.unit * (c[i] * u * u * u + c[i + 1] * (3 * t * t * t - 6 * t * t + 4)",
        "    + c[i + 2] * (-3 * t * t * t + 3 * t * t + 3 * t + 1) + c[i + 3] * t * t * t) / 6;",
        "}",
        "// The fair skin without its banks, and the whole skin.",
        "const skinBase = (s, w) => _field.eval(s, w);",
        "function skinHeight(s, w) {",
        "  let h = _field.eval(s, w);",
        "  for (const name in RISE) {",
        "    const bank = BANKS[name];",
        "    if (s > bank.s0 && s < bank.s1) h += bankRise(name, s) * bankShape(bank, s, w);",
        "  }",
        "  return h;",
        "}",
        "",
        "export { skinHeight, skinBase, bankRise };",
        "",
    ])
    out = ROOT / "src" / "world" / "cars" / "rb17" / "skin.js"
    out.write_text(head + "\n" + rows + tail, encoding="utf-8", newline="\n"); print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1024:.0f} KB)")
