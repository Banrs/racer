"""Centre of each paint stroke in the horizontal plane, metres.

Open sides of junctions have no chord across them. Fit short, tangent
continuous cubics in each stroke's local coordinates. These are also used
under close-up cameras, where a centimetre chord error is visible.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from ground_cover import world
from alignment import speed
from junctions import strip_rows
from bands import white_sweeps


def connected(junction,stations):
    """Weld the separately measured paint at the tips of a junction.

    Keep the surveyed road limit fixed. A branch can meet it at a tip
    or part way along a stroke (T1 and the pit exit at Spa). Insert a
    knot at the meeting point and ease the small displacement along the
    branch. No connecting chord is drawn across the open pavement.
    """
    white = [p.copy() for p in junction.white]
    broken = [p.copy() for p,_,_ in junction.dashes]
    def ease_tip(path,end,delta):
        d = np.r_[0,np.cumsum(speed(np.diff(path,axis=0)))]
        t = np.minimum(1,abs(d-d[end])/max(5.,18*np.linalg.norm(delta)))
        path += ((1-t)**2*(1+2*t))[:,None]*delta

    for side in 'LR':
        for i in (i for interval in junction.open[side] for i in interval):
            tip = stations[side][i]
            def distance(q):
                a = q[:-1]
                v = q[1:]-a
                t = (((tip-a)*v).sum(1)/(v*v).sum(1)).clip(0.,1.)
                d = speed(a+t[:,None]*v-tip)
                k = np.argmin(d)
                return d[k],k,t[k]
            joins = [distance(p) for p in white]
            idx = min(range(len(joins)),key=lambda k:joins[k][0])
            miss,k,u = joins[idx]
            if miss > .8:
                raise ValueError(f'Recheck {side}{i}: nearest paint is {miss:.2f} m away')
            q = white[idx]
            if u > .84:
                k += 1
            elif u > .16:
                # Interpolate on the existing curve so the correction
                # does not introduce a flat on a tight radius.
                v = CubicSpline(np.arange(len(q)),q)(k+u)
                k += 1
                q = white[idx] = np.insert(q,k,v,axis=0)
            shift = tip-q[k]
            # At Ford the apron stripe shares the broken line's end,
            # but the race boundary meets the apron a metre inboard.
            # Propagate the actual displacement of each shared knot.
            keys = list({0,k,len(q)-1})
            original = q[keys].copy()
            ease_tip(q,k,shift)
            for path in white+broken:
                if path is q:
                    continue
                for end in (0,-1):
                    dist = speed(original-path[end])
                    match = np.argmin(dist)
                    if dist[match] < .001:
                        ease_tip(path,end,q[keys[match]]-path[end])
            # A separately measured broken continuation of the race
            # edge may end within a stripe width of the surveyed tip.
            for path in broken:
                for end in (0,-1):
                    if np.linalg.norm(path[end]-tip)<.16:
                        ease_tip(path,end,tip-path[end])
    return white,broken


def strokes(site):
    j = site.join
    for side in 'LR':
        q = site.t[side]
        i = 0
        for a,b in sorted(j.open[side]):
            if i<a:
                yield q[i:a+1],.155,1,0.,0.
            i = b
        yield np.vstack((q[i:],q[:1])),.155,1,0.,0.
    white,broken = connected(j,site.t)
    for p in white:
        yield p,.16,1,0.,0.
    for p,(_,on,off) in zip(broken,j.dashes):
        yield p,.16,1,on,off
    for p,w,tone in j.stripes:
        yield p,w,tone,0.,0.
    if site.name=='spa':
        for pair in white_sweeps():
            left,right = strip_rows(pair)
            mid = (left+right)*.5
            tangent = np.gradient(mid,axis=0)
            normal = np.column_stack((-tangent[:,1],tangent[:,0]))/speed(tangent)[:,None]
            width = abs(((left-right)*normal).sum(1))
            yield mid,width,3,0.,0.
    if site.name in ('nordschleife','nurburgring24h'):
        # Pale apron adjoining the raised blocks at Brünnchen II.
        from mesh import load
        t = load('nordschleife','stations')
        yield (t['L']+.648*t['N'])[14499:14601],1.12,9,0.,0.
    if site.name=='sarthe':
        from public_roads import road_marks
        yield from road_marks(site.t)
        # The yellow bars lie perpendicular to the narrow kerb in the
        # Porsche curves, and on the right shoulder of the short straight
        # between the Ford chicanes. Distances from the first white line.
        for a,b,count,inner,outer in [(12486.61,12532.65,34,.9,4.78),
                                     (13366.26,13387.24,15,.3,4.)]:
            q = site.t['R']
            for s in np.linspace(a,b,count):
                i = int(s)
                root = q[i]+(s-i)*(q[i+1]-q[i])
                yield root-np.array([[inner],[outer]])*site.t['N'][i],.46,5,0.,0.


def cubics(q,width):
    keep = np.r_[True,speed(np.diff(q,axis=0))>.001]
    w = np.broadcast_to(width,len(q))[keep]
    q = q[keep]
    if len(q)<2:
        return
    s = np.r_[0,np.cumsum(speed(np.diff(q,axis=0)))]
    closed = np.linalg.norm(q[-1]-q[0])<1e-6
    curve = CubicSpline(s,q,bc_type='periodic' if closed else 'natural')
    # Bound the sag and solve for a cubic graph (x, h(x)) on each
    # chord. h(0)=h(length)=0 so only the two slopes need storing.
    ticks = np.linspace(0,s[-1],int(np.ceil(s[-1]/14))+1)
    lo,hi = ticks[:-1],ticks[1:]
    while len(lo):
        a,b = curve(lo),curve(hi)
        size = speed(b-a)
        axis = (b-a)/np.maximum(size,1e-8)[:,None]
        normal = np.column_stack((-axis[:,1],axis[:,0]))
        def slope(t):
            v = curve(t,1)
            return (v*normal).sum(1)/np.maximum((v*axis).sum(1),.001)
        m,n = slope(lo),slope(hi)
        v = curve(lo[:,None]+(hi-lo)[:,None]*np.arange(1,9)/9)-a[:,None]
        x = (v*axis[:,None]).sum(2)
        t = x/np.maximum(size,1e-8)[:,None]
        h = x*(1-t)*(m[:,None]*(1-t)-n[:,None]*t)
        residual = np.abs(h-(v*normal[:,None]).sum(2))
        split = ((np.maximum(abs(m),abs(n))>.21)|(residual.max(1)>.00038)|
                 (np.abs(h).max(1)>.29)|(size<.94*(hi-lo)))
        w0,w1 = np.interp(lo,s,w),np.interp(hi,s,w)
        if np.ndim(width):
            # Keep linear interpolation of the two end widths within
            # 5 mm on each side even where a stripe narrows to a tip.
            for f in (.25,.5,.75):
                split |= abs(np.interp(lo+(hi-lo)*f,s,w) - (w0+(w1-w0)*f)) > .01
        if (split & (hi-lo<.035)).any():
            raise ValueError('Discontinuous paint stroke')
        good = ~split
        yield np.column_stack((a[good],b[good],lo[good],m[good],n[good],w0[good],w1[good]))
        lo,hi = lo[split],hi[split]
        mid = (lo+hi)*.5
        lo,hi = np.r_[lo,mid],np.r_[mid,hi]


def segments(site):
    result = []
    for p,w,kind,on,off in strokes(site):
        for rows in cubics(world(site,p),w):
            if len(rows):
                result.append(np.column_stack((rows[:,:4],
                    rows[:,7],np.full(len(rows),kind),rows[:,4],
                    np.broadcast_to([on,off],(len(rows),2)),rows[:,5:7],rows[:,8])))
    return np.vstack(result)
