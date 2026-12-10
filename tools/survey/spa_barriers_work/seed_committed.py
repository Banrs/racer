"""seed_committed.py side s0 s1 out.py [type ranges...]: freeze the committed game's barrier run widths over planform
stations s0..s1 into a runs/<side><n>.py draft, split where the barrier steps by more than 2.5 m in 1 m (a barrier
ending and another starting behind it) and simplified to breakpoints within 0.1 m. Type ranges are a:b:type
(planform s); unlisted stretches are armco. Every draft must still be read against the strips (obj, lum) and edited
by hand: this only saves typing the committed geometry, which matched the hand annotations within ~1 m on R 920-1155."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import spa_export as S


def dp(x, y, tol):
    keep = [0, len(x) - 1]
    def rec(a, b):
        if b <= a + 1: return
        t = np.interp(x[a + 1:b], [x[a], x[b]], [y[a], y[b]])
        d = np.abs(y[a + 1:b] - t); k = int(d.argmax())
        if d[k] > tol:
            keep.append(a + 1 + k); rec(a, a + 1 + k); rec(a + 1 + k, b)
    rec(0, len(x) - 1)
    return sorted(set(keep))


lapd = dict(np.load(os.path.join(S.DATA, 'spa', 'lap.npz')))
n = len(lapd['centre']); s0i = int(lapd['s0_index'])
C = S.committed_runs(n)
side, a, b, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
types = [(float(p.split(':')[0]), float(p.split(':')[1]), p.split(':')[2]) for p in sys.argv[5:]]
s = np.arange(a, b + 1); w = np.array([C[(si - s0i) % n, 'LR'.index(side)] for si in s])
w = np.round(w, 2)
def typ(x):
    for p, q, t in types:
        if p <= x < q: return t
    return 'armco'
cuts = [0] + [i + 1 for i in range(len(s) - 1) if abs(w[i + 1] - w[i]) > 2.5 or typ(s[i + 1]) != typ(s[i])] + [len(s)]
# a run under 5 m is a ramp of the committed interpolation between two barriers: give it to its neighbour
cuts = [c for k, c in enumerate(cuts) if k in (0, len(cuts) - 1) or (c - cuts[k - 1] >= 5 and typ(s[c]) == typ(s[c - 1])) or typ(s[c]) != typ(s[c - 1])]
runs = []
for i, j in zip(cuts, cuts[1:]):
    seg_s, seg_w = s[i:j], w[i:j]
    if len(seg_s) == 1:
        seg_s = np.r_[seg_s, seg_s + 1]; seg_w = np.r_[seg_w, seg_w]
    k = dp(seg_s.astype(float), seg_w, 0.1)
    runs.append((typ(seg_s[0]), [(int(seg_s[m]), float(seg_w[m])) for m in k]))
with open(out, 'w', newline='\n') as f:
    f.write(f'# {side} {a}-{b}: drafted by seed_committed.py from the committed widths, then read against obj/lum strips.\n')
    f.write('RUNS = [\n')
    for t, p in runs:
        f.write(f" ('{t}', {p}),\n")
    f.write(']\nGAPS = []\nFENCE = []\n')
print(len(runs), 'runs ->', out)
