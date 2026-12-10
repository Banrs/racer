"""Lambert-93 coordinates of stations: python sarthe_st.py <npz> s1 s2 ...  (ref/centre, EL, ER at each station)."""
import sys
import numpy as np
from sarthe_sources import frame, SDATA, EPSG
fr = frame(); f = np.load(SDATA / sys.argv[1])
c = f['centre'] if 'centre' in f else f['ref']
for s in map(int, sys.argv[2:]):
    out = [f's {s}:']
    for k, P in (('c', c), ('L', f['EL']), ('R', f['ER'])):
        i = s % len(P) if k == 'c' else int(np.argmin(np.hypot(*(P - c[s % len(c)]).T)))
        E, N = fr.native(EPSG, *P[i])
        out.append(f'{k} [{E:.2f}, {N:.2f}]')
    print(' '.join(out))
