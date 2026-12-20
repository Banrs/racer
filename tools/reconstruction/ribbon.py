"""Pair independently fitted boundary curves. Derive lap coordinates last.

A single sweep of normals from any presumed axis fails on tight corners. Work in
the product of the two edge arc lengths. Bound relative progress on that path
to prevent folding, then minimise skew against the tangents on BOTH boundaries.
"""
import sys
import numpy as np
import shapely as sh
from scipy import sparse
from scipy.optimize import isotonic_regression
from scipy.ndimage import maximum_filter1d
from scipy.sparse.linalg import spsolve
from alignment import Curve, smooth, SURVEY, unit, speed
from route import length, guide
from straights import straighten
from fairing import fair, spa_exit, width_controls


def chain(a, b, count=None):
    start = b.nearest(a.xy[:1])[0][0]
    n = count or round(a.total+b.total)
    t = np.arange(n)/n
    h = (a.total+b.total)/(2*n)
    ta = a.s[:-1]/a.total
    tb = (b.s[:-1]-start)/b.total % 1
    ax = (b.nearest(a.xy)[0]-start)/b.total
    bx = a.nearest(b.xy)[0]/a.total
    da = (ta-ax+.5)%1-.5
    db = (bx-tb+.5)%1-.5
    shift = np.interp(t,np.r_[ta-.5*da,tb+.5*db],np.r_[da,db]*.5,period=1)

    def project(x):
        # Local least squares projection onto a bounded rate of progress.
        # Rebalancing every step after clipping one apex introduces skew on
        # unrelated straights. Pad across the lap seam for local pooling.
        pad = round(140/h)
        y = np.pad(x,pad,mode='wrap')
        tilt = np.arange(len(y))*(.78/n)
        y = isotonic_regression(y+tilt).x-tilt
        y = isotonic_regression(y-tilt,increasing=False).x+tilt
        return y[pad:-pad]

    shift = project(smooth(shift,7/h))
    for _ in range(14):
        u = (t+shift)*a.total
        v = (t-shift)*b.total+start
        p,q = a.f(u),b.f(v)
        tangent = unit(a.f(u,1)+b.f(v,1))
        skew = np.sum((p-q)*tangent,axis=1)
        trial = shift-.82*skew/(a.total+b.total)
        # Penalise bends in the correspondence, leaving steady relative
        # speed and the constant acceleration into a turn undisturbed.
        low = smooth(trial,2.9/h)
        shift = project(low+smooth(trial-low,2.9/h))
    return p,q


def design_width(measured):
    """Robust trend filtering in metres. Prefer constant width, then steady
    tapers. Reduce the penalty in sustained flares, such as La Source.
    """
    n = len(measured)
    eye = sparse.eye(n,format='csr')
    first = eye-eye[np.roll(np.arange(n),1)]
    second = first@first
    y = smooth(measured,2)
    integrated = smooth(measured,6)
    slope = smooth(np.abs(integrated-np.roll(integrated,2)),8)
    strength = 1/(1+(slope/.08)**2)
    for _ in range(16):
        w1 = 1.24*strength/np.hypot(first@y,.00005)
        w2 = 12.*strength/np.hypot(second@y,.000025)
        fidelity = .2/np.hypot(y-measured,.2)
        M = sparse.diags(fidelity)+first.T@sparse.diags(w1)@first+second.T@sparse.diags(w2)@second
        y = spsolve(M.tocsc(),fidelity*measured)
    return smooth(y,2.)


def lap(a,b):
    m = (a+b)*.5
    normal = unit(a-b)
    # Remove the short-wavelength lateral motion of the midpoint when a taper
    # is asymmetric. The running reference can be off-centre. Physical lines
    # remain at the paired observations and never depend on this correction.
    increment = ((np.roll(m,-1,0)-m)*(normal+np.roll(normal,-1,0))*.5).sum(1)
    flow = increment-increment.mean()
    offset = np.cumsum(flow)-flow
    shift = offset-smooth(offset,22)
    return m-normal*shift[:,None],normal,shift


def signed_steps(p,N):
    tangent = np.column_stack((N[:,1],-N[:,0]))
    delta = np.roll(p,-1,axis=0)-p
    return np.minimum((delta*tangent).sum(1),(delta*np.roll(tangent,-1,0)).sum(1))


def ribbon(name):
    raw = np.load(SURVEY/f'{name}-curves.npz')
    a,b = chain(Curve(raw['L']),Curve(raw['R']))
    ref,N,shift = lap(a,b)
    search = Curve(guide(name))
    s = search.nearest(ref)[0]
    a,b = straighten(name,a,b,s,search.total)
    a,b = chain(Curve(a),Curve(b))
    ref,N,shift = lap(a,b)
    s = search.nearest(ref)[0]
    width = speed(a-b)
    w = design_width(width)
    A = ref+N*(.5*w+shift)[:,None]
    B = ref+N*(-.5*w+shift)[:,None]
    A,B = fair(A),fair(B)
    width_controls(name,A,B,s)
    if name=='spa':
        spa_exit(A,B)
    A,B = chain(Curve(A),Curve(B),len(a))
    ref,N,shift = lap(A,B)
    w = speed(A-B)
    print(name, 'plan',length(ref).sum().round(2), 'simple', sh.LineString(ref).is_simple,
          'width',np.percentile(w,[0,1,10,50,90,99,100]).round(2),
          'width correction cm',np.percentile(np.abs(width-w)*100,[50,95,99,100]).round(2))
    for k,x in zip('LR',[A,B]):
        step = signed_steps(x,N)
        print(k,'reversed',sum(step<=0), 'min step',step.min().round(3),'at',s[step.argmin()].round(1))
    for tag,values in [('wide',w),('narrow',-w),('change',abs(w-np.roll(w,2))),
                       ('correction',abs(w-width)),('curvature',speed(N-np.roll(N,2,0)))]:
        peak = np.flatnonzero(values==maximum_filter1d(values,90,mode='wrap'))
        order = peak[np.argsort(-values[peak])[:12]]
        print(tag,' '.join(f'{s[j]:.0f}:{values[j]:.3f}' for j in order))
    if not 5 < w.min() <= w.max() < 32 or not sh.Polygon(A,[B]).is_valid:
        raise ValueError(f'{name}: invalid racing pavement')
    if min(signed_steps(A,N).min(),signed_steps(B,N).min()) <= 0:
        raise ValueError(f'{name}: fold within racing pavement')
    np.savez(SURVEY/f'{name}-pair.npz',ref=ref,L=A,R=B,s=s,w=w,shift=shift,N=N,
             rawL=a,rawR=b)


if __name__=='__main__':
    for name in sys.argv[1:]:
        ribbon(name)
