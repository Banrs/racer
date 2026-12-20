"""Fit tangent runs in the survey plane using bounded residuals."""
import numpy as np
from alignment import unit
from landmarks import STRAIGHTS


def spans(name):
    yield from STRAIGHTS.get(name,[])
    if name=='nurburgring24h':
        for a,b,style in STRAIGHTS['nordschleife']:
            yield a+4258.5,b+4258.5,style


def ease(t):
    u = np.clip(t,0.,1.)
    return u*u*u*(10-15*u+6*u**2)


def straighten(name, a, b, s, period):
    a,b = a.copy(),b.copy()
    for start,stop,style in spans(name):
        dist = (s-start+80)%period-80
        limit = stop-start
        i = np.flatnonzero((dist>=0)&(dist<=limit))
        i = i[np.argsort(dist[i])]
        origin = (a[i[0]]+b[i[0]])*.5
        axis = unit((a[i[-1]]+b[i[-1]])*.5-origin)
        norm = np.array([-axis[1],axis[0]])
        p = np.vstack((a[i],b[i]))-origin
        z = p@norm
        side = np.repeat([1.,-1.],len(i))
        x = p@axis/limit
        M = np.array([np.ones_like(x),x,side]+([x*side] if style=='taper' else [])).T
        weights = np.ones_like(z)
        for _ in range(6):
            coef = np.linalg.lstsq(M*weights[:,None],z*weights,rcond=None)[0]
            error = z-M@coef
            weights = 1/np.hypot(1.,error/.09)
        if np.percentile(np.abs(error),90)>.22 or abs(error).max()>1.1:
            raise ValueError(f'{name} {start}: tangent differs from controls by {abs(error).max():.2f} m')
        taper = coef[3] if len(coef)==4 else 0.
        blend = ease((dist+12)/12)*ease((limit+12-dist)/12)
        k = np.nonzero(blend>0)[0]
        for sign,line in [(1,a),(-1,b)]:
            delta = line[k]-origin
            offset = coef[0]+sign*coef[2]+(coef[1]+sign*taper)*(delta@axis)/limit
            line[k] += norm*((offset-delta@norm)*blend[k])[:,None]
    return a,b
