"""Continuous barrier elevations on the road-facing side of each run."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from relief_map import sample, Z, GAP
from straights import ease
from triangles import TriangleField


def profile(wall,observations):
    """Fit height vs. physical distance with a penalty on grade changes.

    Use a single unknown at a shared end, including through changes of
    construction. Do not join across an access or between parallel walls.
    Weight by distance so denser sampling at a bend adds no stiffness.
    """
    xy = wall['xy']
    _,nodes = np.unique(np.rint(xy*1000).astype('i8'),axis=0,return_inverse=True)
    nodes = nodes.ravel()
    n = int(nodes.max())+1
    i = np.delete(np.arange(len(xy)),np.cumsum(wall['size'])-1)
    length = np.linalg.norm(xy[i+1]-xy[i],axis=1)
    ends = np.column_stack((nodes[i],nodes[i+1]))
    # Opposite incident slopes sum to zero on a constant grade.
    a,b = ends.T
    count = np.bincount(ends.ravel())
    u,v = np.r_[a,b],np.r_[b,a]
    valid = count[u]==2
    pair = np.flatnonzero(valid)[np.argsort(u[valid])].reshape(-1,2)
    l,r = pair.T
    step = np.r_[length,length]
    avg = .5*(step[l]+step[r])
    cols = np.column_stack((v[l],u[l],v[r]))
    coeff = np.column_stack((1/step[l],-1/step[l]-1/step[r],1/step[r]))
    D = sparse.csr_matrix(((coeff/np.sqrt(avg[:,None])).ravel(),cols.ravel(),
                           np.arange(len(l)+1)*3),shape=(len(pair),n))
    # A broad change of grade (e.g. the climb through Eau Rouge) is
    # cheap. An isolated high return or a steep sawtooth is expensive.
    penalty = (D.T@D)*5.25**4
    masses = np.bincount(ends.ravel(),np.repeat(.5*length,2))
    # At the end of a run there is no second neighbour to check the
    # extrapolated grade. Keep the post anchored at the mouth of a gate.
    masses[count==1] *= 3
    centre = np.bincount(nodes,observations)/np.bincount(nodes)
    height = centre
    for _ in range(4):
        w = masses/np.hypot(1,(height-centre)/.085)
        height = spsolve(penalty+sparse.diags(w),w*centre)
    return height[nodes]


def estimate(samples):
    # In front of the collision plane the verge is normally exposed.
    # Extrapolate its grade to the foot using several baselines. Behind
    # it a grandstand, embankment or lower road can bias the ground fit.
    rear,base,p,q,r,t = samples.T
    slope = np.median([(q-p)/.6,(r-q)/1.,(t-r)/1.2],axis=0).clip(-.14,.14)
    level = np.median([p-.6*slope,q-1.2*slope,r-2.2*slope],axis=0)
    split = ease((abs(rear-base+.5*slope)-.025)/.12)
    return base+(.45+.45*split)*np.clip(level-base,-.22,.22)


def foreground(z,gap):
    """Recover the plane in front of a steep retaining bank. The
    terrain relaxation can otherwise spread steps several metres from
    the rear right across the wall, even along a very smooth run."""
    # First strip is behind the wall. Fit only the five exposed strips.
    front = z[:,1:]
    distance = np.arange(1.5,5.,.75)
    slope = np.median(np.diff(front,axis=1),axis=1)/.75
    slope = slope.clip(-.125,.125)
    intercept = front-slope[:,None]*distance
    level = np.median(intercept,axis=1)
    error = np.median(abs(intercept-level[:,None]),axis=1)
    # Require a coherent foreground and nearby ground observations.
    # Avoid relying on a grid extrapolated through a building or bridge.
    gap = np.median(gap[:,1:],axis=1)
    bank = abs(z[:,0]+3*slope-level)
    confidence = ease((bank-.35)/.65)*ease((1.65-gap)/.85)*ease((.15-error)/.1)
    return level,slope,confidence


def fit(wall,points,heights,faces,exposed):
    """Check the ground at the face, behind the barrier and on four
    strips on the road side. Sample the actual triangulation so that a
    pit wall uses the pit plane even with a higher road beside it."""
    xy = wall['xy']
    runs = np.split(xy,np.cumsum(wall['size'])[:-1])
    tangent = np.vstack([np.gradient(p,axis=0) for p in runs])
    tangent /= np.linalg.norm(tangent,axis=1)[:,None]
    side = np.repeat(wall['side'],wall['size']).astype(float)
    normal = np.column_stack((-tangent[:,1],tangent[:,0]))*(2*side-1)[:,None]
    q = xy[:,None]+normal[:,None]*np.array([-.5,0,.6,1.2,2.2,3.4])[None,:,None]
    field = TriangleField(points,heights,faces)
    levels,_ = field.cast(q.reshape(-1,2))
    samples = levels.reshape(q.shape[:2])
    observation = estimate(samples)
    offsets = np.r_[-3.,np.arange(1.5,5.,.75),5.5]
    raw = sample(xy[:,None]+normal[:,None]*offsets[None,:,None],(Z,GAP))
    level,camber,confidence = foreground(raw[:,:-1,0],raw[:,:-1,1])
    weight = exposed*np.nan_to_num(confidence)
    base = profile(wall,observation+weight*np.nan_to_num(level-observation))
    # Slope of the narrow bench supporting the barrier. Keep the
    # measured camber, but do not project a steep bank under the rail.
    slope = ((samples[:,4]-base)/2.2).clip(-.125,.125)
    # Where the fit cuts through a high bank, meet the undisturbed
    # apron farther in. A short local slope projected several metres
    # can leave a row of humps in front of an otherwise level wall.
    cut = exposed*ease((abs(base-samples[:,1])-.05)/.25)
    weight = np.maximum(weight,cut)
    anchor = np.where(raw[:,-1,1]<1.65,(raw[:,-1,0]-base)/5.5,camber)
    slope += weight*np.nan_to_num(anchor.clip(-.125,.125)-slope)
    return base,slope,weight


def bench(wall,base,slope,weight,extra,high,free):
    """Ease the adjacent verge into the fitted barrier foot. Never
    change the road deck, kerb heights, or the occupied pit lanes."""
    p = wall['xy']
    start = np.delete(np.arange(len(p)),np.cumsum(wall['size'])-1)
    v = p[start+1]-p[start]
    mid = p[start]+.5*v
    limit = 7.
    tree = cKDTree(mid)
    sel = np.flatnonzero((free>0)&(tree.query(extra)[0]<limit+1.6))
    for batch in np.array_split(sel,1+len(sel)//20000):
        q = extra[batch]
        ii = tree.query(q,6)[1]
        chord = v[ii]
        w = q[:,None]-p[start[ii]]
        u = ((w*chord).sum(2)/(chord**2).sum(2)).clip(0,1)
        delta = w-u[:,:,None]*chord
        dist = np.linalg.norm(delta,axis=2)
        at = np.arange(len(q)),dist.argmin(1)
        i = start[ii[at]]
        offset = delta[at]
        tangent = chord[at]
        cross = tangent[:,0]*offset[:,1]-tangent[:,1]*offset[:,0]
        side = np.repeat(wall['side'],wall['size'])[i]
        across = cross*(2.*side-1)/np.linalg.norm(tangent,axis=1)
        def along(a):
            return a[i]+u[at]*(a[i+1]-a[i])
        target = along(base)+across*along(slope)
        # On an exposed bank connect all the way to undisturbed ground.
        # Only the narrow foundation extends behind the face.
        narrow = ease((3.75-dist[at])/2.15)
        broad = along(weight)*ease((limit-dist[at])/4)*ease(across)
        amount = np.maximum(narrow,broad)*free[batch]
        high[batch] += amount*(target-high[batch])
