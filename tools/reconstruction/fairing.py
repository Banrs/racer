"""Fair the physical boundaries after matching road widths.

A width constraint alone leaves a common-mode wobble on both sides of a
road. Work in metres of arc on *each* of the two curves. Penalise variation
of curvature, not variation of the map axes. Straight lines, circular arcs
and constant-rate transitions are then inexpensive to fit.
"""
import numpy as np
from scipy import sparse
from scipy.interpolate import BPoly, CubicSpline
from scipy.ndimage import maximum_filter1d
from scipy.sparse.linalg import spsolve
from alignment import Curve, periodic, smooth, speed
from route import left
from pit_controls import bus
from straights import ease


def curvature(p):
    v = np.roll(p,-1,axis=0)-p
    u = np.roll(v,1,axis=0)
    angle = np.arctan2(u[:,0]*v[:,1]-u[:,1]*v[:,0], (u*v).sum(1))
    return 2*angle/(speed(u)+speed(v))


def fair(edge):
    c = Curve(edge)
    n = round(c.total/.83)
    h = c.total/n
    s = np.arange(n)*h
    p = c.f(s)
    k = curvature(p)
    # Variation of curvature under normal displacement y is
    # y'' + k² y. The stations are periodic, including derivatives.
    eye = sparse.eye(n,format='csr')
    first = (eye[np.roll(np.arange(n),-1)]-eye)/h
    second = -first.T@first
    change = second+sparse.diags(k*k)
    # Use a long baseline on the straights. Keep tight returns, e.g.
    # at La Source, separate from the long tangent on either side.
    hot = maximum_filter1d(np.abs(smooth(k,2.7/h)),round(18/h),mode='wrap')
    radius = np.clip(.49/np.sqrt(smooth(hot,3.1/h).clip(1e-7)),1.35,11.)
    terms = []
    # Robust trend penalty plus short-wave damping. Weighting by the
    # order of the derivative makes the residual a distance in metres.
    for order,(op,weight,epsilon,damping) in enumerate([
            (eye,.005,.0036,0.), (first,.074,.003,.11), (second,.04,.002,.05)]):
        scale = radius**(2+order)
        terms.append((op@change,op@k,weight*scale,epsilon/scale,damping*scale**2))
    y = np.zeros(n)
    for _ in range(11):
        M = sparse.diags(1.+(y/.082)**4)
        rhs = np.zeros(n)
        for C,B,w,eps,Q in terms:
            Z = C.T@sparse.diags(w/np.hypot(eps,C@y+B)+Q)
            M += Z@C
            rhs -= Z@B
        y = .22*y+.78*spsolve(M.tocsc(),rhs)
    if abs(y).max()>.18:
        raise ValueError('Check abrupt changes of heading against the survey')
    return periodic(s,p+left(p)*y[:,None],c.total)(c.s[:-1])


def width_controls(name,a,b,s):
    """Local corrections in guide metres, before the final edge pairing.

    Only use a tangent where both stripes are straight. Elsewhere
    constrain the distance between the stripes, retaining the bend.
    """
    if name == 'nordschleife':
        # On the road bridge the bright parapet and apron are visible
        # over the edge paint. Interpolate between the exposed tangents.
        for edge in (a,b):
            i = np.flatnonzero((s>1845)&(s<1970))
            u = s[i]
            ends = np.array([1864.,1959.])
            p,q = np.array([np.interp(ends,u,c) for c in edge[i].T]).T
            n = np.array([p[1]-q[1],q[0]-p[0]])/np.linalg.norm(q-p)
            shift = ((p-edge[i])@n)*ease((u-1845)/40)*ease((1970-u)/32)
            if abs(shift).max()>1.05:
                raise ValueError('Recheck bridge paint')
            edge[i] += shift[:,None]*n
        # Shaded right verge after Aremberg. The continuous left
        # stripe is the reliable datum through the small left bend.
        start,stop,w0,w1,blend,share = 4361,4440,7.79,7.76,23,0.
    elif name == 'sarthe':
        # Across the side road, the outer white of the
        # junction must not add a short pocket to the carriageway.
        start,stop,w0,w1,blend,share = 11013,11153,14.91,14.85,37,.5
    else:
        return
    i = (s>start)&(s<stop)
    u = s[i]-start
    normal = a[i]-b[i]
    w = speed(normal)
    width = w0+(w1-w0)*u/(stop-start)
    delta = (width-w)*ease(u/blend)*ease((stop-start-u)/blend)
    if abs(delta).max()>.72:
        raise ValueError(f'Recheck {name} edge controls')
    move = normal*(delta/w)[:,None]
    a[i] += share*move
    b[i] -= (1-share)*move


def spa_exit(a,b):
    # Bus Stop to grid, SPW 2024 and 2026. The flare is on the LEFT.
    # On the right a single tangent runs down the red/yellow blocks.
    # Break the dependency between the two sides here: splitting the
    # change in width between them puts two false kinks in the kerb.
    origin,unit = np.array(bus((0,0,0,0),(1,0,0,0)))[:,:2]
    u,v = unit-origin
    axes = np.array([[u,v],[-v,u]])
    for sign,edge in ((1,a),(-1,b)):
        px,py = ((edge-origin)@axes.T).T
        inside = (px>0)&(px<300)&(abs(py-7.34*sign)<.5)
        home = np.poly1d(np.polyfit(px[inside],py[inside],1))
        nearby = np.flatnonzero((px>-189)&(px<320)&(abs(py-7.34*sign)<6.8))
        nearby = nearby[np.argsort(px[nearby])]
        x,y = px[nearby],py[nearby]
        if np.diff(x).min()<=0:
            raise ValueError('Check ordering through Bus Stop')
        if sign<0:
            # Fit a curvature-continuous transition to the bearing of
            # the exit, then a gradual change to the grid's bearing.
            incoming = CubicSpline(x,y)
            exit_line = np.poly1d([.0041,-6.723])
            def match(f,at):
                return [f(at),f.deriv()(at),0.]
            entry = BPoly.from_derivatives([-182,-170],[
                [incoming(-182,j) for j in range(3)],match(exit_line,-170)])
            blend = BPoly.from_derivatives([-144,-89],[
                match(exit_line,-144),match(home,-89)])
            target = np.select([x<-182,x<-170,x<-144,x<-89],
                               [y,entry(x),exit_line(x),blend(x)],home(x))
        else:
            target = y+ease((x+150)/21)*(home(x)-y)
        delta = (target-y)*ease((320-x)/28)
        if abs(delta).max()>.18:
            raise ValueError('Recheck Bus Stop controls')
        edge[nearby] += delta[:,None]*axes[1]
