"""Robust surface fitting to airborne observations in the road frame.

Weights on third longitudinal and second transverse differences keep the
grade continuous without flattening the crown or forcing a constant camber.
Fit all returns together, including deck returns classified as non-ground.
The median ground trace is used only for rejecting overpasses and underpasses.
"""
import sys
import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d, median_filter
from sources import SURVEY
from straights import ease

COLUMNS = 13


def median_by_index(i,z,n):
    count = np.bincount(i,minlength=n)
    k = count.cumsum()-1-(count-1)//2
    kept = np.flatnonzero(count)
    order = np.lexsort((z,i))
    out = z[order[k[kept]]]
    return np.interp(np.arange(n),kept,out,period=n),count


def sample(a, station):
    # Near the seam a stored float32 arc distance can round to an exact lap.
    i = np.floor(station).astype(int)
    u = station-i
    i %= len(a)
    return a[i]+u*(a[(i+1)%len(a)]-a[i])


def ground(h,n):
    central = h[(abs(h[:,1])<1.35)&(h[:,5]==0)&(h[:,3]==2)]
    z,count = median_by_index(np.rint(central[:,0]).astype(int)%n,central[:,2],n)
    # Remove isolated returns on catwalks from the seed. A road under a
    # bridge will be missing in the ground class, so interpolate for now.
    nz = np.arange(n)
    for _ in range(4):
        median = median_filter(z,13,mode='wrap')
        model = gaussian_filter1d(median,7,mode='wrap')
        mask = (abs(model-z)<.49)&(count>0)
        z = np.interp(nz,nz[mask],z[mask],period=n)
    return z,mask


def targets(h,edges,zbase,holdout=False):
    n = len(edges)
    use = (h[:,5]==float(holdout)) & (np.abs(h[:,1])<np.max(edges)+.2)
    a = h[use]
    u,d,z = a[:,0].astype(float)%n,a[:,1],a[:,2]
    left = sample(edges[:,0],u)
    right = sample(edges[:,1],u)
    transverse = (d+right)/(left+right)
    miss = abs(z-sample(zbase,u))
    # On the banked concrete return, the inner edge can be over a metre
    # below the middle. Only remove things that cannot be part of the road.
    keep = (transverse>=0)&(transverse<1)&(miss<.65+.24*abs(d))
    return u[keep],transverse[keep],z[keep].astype(float)


def stencil(M, index, offsets, coeff, weight):
    for j,b in enumerate(offsets):
        for i in range(j+1):
            M[b-offsets[i],index+offsets[i]] += weight*coeff[i]*coeff[j]


def block(points,base,cols,regularisation):
    """Normal equations with a 3-row half-bandwidth, in lower storage."""
    s,t,y = points.T
    ny = len(base)
    size = ny*cols
    expected = len(y)/size
    M = np.zeros((3*cols+1,size))
    x = t*(cols-1)
    i = s.astype(int)
    j = x.astype(int).clip(0,cols-2)
    f,g = s-i,x-j
    index = i*cols+j
    B = [(1-f)*(1-g),(1-f)*g,f*(1-g),f*g]
    offsets = [0,1,cols,cols+1]
    # Height in metres relative to a local reference. The small prior just
    # conditions the system in the absence of observations.
    ref = base.mean()
    y = y-ref
    M[0] = 1e-6
    prior = np.repeat(base-ref,cols)*1e-6
    along,across = regularisation.T
    stencil(M,np.arange(size-3*cols),np.arange(4)*cols,[1,-3,3,-1],np.repeat(along[1:-2]**6,cols))
    stencil(M,np.arange(size-2*cols),np.arange(3)*cols,[1,-2,1],2.0**4)
    p = (np.arange(ny)[:,None]*cols+np.arange(cols-2)).ravel()
    stencil(M,p,[0,1,2],[1,-2,1],np.repeat(across**4,cols-2))
    p = (np.arange(ny-1)[:,None]*cols+np.arange(cols-1)).ravel()
    stencil(M,p,[0,1,cols,cols+1],[1,-1,-1,1],np.repeat(across[:-1]**2*17,cols-1))
    weight = np.full(len(y),1/max(expected,.5))
    for tolerance in [.13,.055,.045,None]:
        A = M.copy()
        rhs = prior.copy()
        for k,off in enumerate(offsets):
            r = weight*B[k]
            rhs[off:] += np.bincount(index,weights=r*y,minlength=size-off)
            for l in range(k+1):
                a = offsets[l]
                A[off-a,a:] += np.bincount(index,weights=r*B[l],minlength=size-a)
        value = solveh_banded(A,rhs,lower=True,check_finite=False,overwrite_ab=True)
        if tolerance:
            actual = sum(b*value[index+off] for b,off in zip(B,offsets))
            weight = 1/np.sqrt(1+((actual-y)/tolerance)**4)/max(expected,.5)
    return (value+ref).reshape(ny,cols)


def fit(name, n, pts, base, width):
    # Overlap windows and blend only their interiors. Each block is padded
    # at both ends, including the control line.
    u,t,z = pts
    m = COLUMNS
    guard,blend = 40,16
    a = np.column_stack((u,t,z))
    du = np.zeros((n,m))
    weight = np.zeros(n)
    relax = np.zeros(n)
    if name in ('nordschleife','nurburgring24h'):
        s = np.arange(n) - (4261 if name=='nurburgring24h' else 0)
        for l,r in [(12005,12174),(16955,17051)]:
            relax += ease((s-l+12)/12)*ease((r+12-s)/12)
    across = (1.13-.77*relax)*(m-1)/width
    reg = np.column_stack((3.95-1.1*relax,across))
    for first in range(0,n,440):
        last = min(first+440,n)
        l,r = first-guard,last+guard
        ids = np.arange(l,r+1)%n
        chunks = []
        for start in ([0,n] if l<0 else [0,-n] if r>n else [0]):
            i,j = np.searchsorted(u,[l+start,r+start])
            if j>i:
                chunks.append(a[i:j]-[l+start,0,0])
        h = block(np.vstack(chunks),base[ids],m,reg[ids])
        b = np.arange(l,r+1)
        fade = ease((b-first+blend)/(2*blend))*ease((last+blend-b)/(2*blend))
        du[ids] += h*fade[:,None]
        weight[ids] += fade
    return du/weight[:,None]


def evaluate(H,pts):
    u,t,z = pts
    x = t*(H.shape[1]-1)
    i,j = u.astype(int),x.astype(int)
    k = (i+1)%len(H)
    a = H[i,j]+(H[k,j]-H[i,j])*(u-i)
    b = H[i,j+1]+(H[k,j+1]-H[i,j+1])*(u-i)
    return (a+(b-a)*(x-j))-z


def solve(name):
    v = np.load(SURVEY/f'{name}-stations.npz')
    edges = v['edges']
    n = len(edges)
    hits = np.load(SURVEY/f'{name}-hits.npy',mmap_mode='r')
    seed,mask = ground(hits,n)
    points = targets(hits,edges,seed)
    H = fit(name,n,points,seed,edges.sum(axis=1))
    holdout = targets(hits,edges,seed,True)
    err = evaluate(H,holdout)
    dx = np.roll(H,-1,axis=0)-H
    d2 = dx-np.roll(dx,1,axis=0)
    dy = np.diff(H,axis=1)*(COLUMNS-1)/edges.sum(axis=1)[:,None]
    rise = dx[:,COLUMNS//2]
    step = float(v['length'])/n
    length = np.hypot(step,rise).sum()
    print(name,'3D length', round(length,3),'relief',np.round([H.min(),H.max()],2),'points',len(points[0]),
          'held out',len(err),'error cm',np.percentile(abs(err)*100,[50,90,95,99,99.9,100]).round(2),flush=True)
    for tag,value in [('grade',abs(rise)),('crossfall',abs(dy).max(1)),('2nd',abs(d2).max(1))]:
        print(tag,np.percentile(value,[50,95,99,99.95,100]).round(4),'at',value.argmax(),flush=True)
    np.savez(SURVEY/f'{name}-heights.npz',H=H,seed=seed,missing=~mask)
    np.savez(SURVEY/f'{name}-check.npz',station=holdout[0],across=holdout[1],z=holdout[2],residual=err)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        solve(arg)
