"""Survey observations -> two independent, closed horizontal alignments.

Cubic B-splines with adaptive spans and a penalty on the derivative of the
curvature. Outliers such as grid paint, joins between photographs, shadows and
fence returns have bounded influence. The control points are fitted in the
national survey grid. No width, heading or centreline is required.
"""
import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline, CubicSpline
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from route import length, left, unit
from sources import SURVEY
from landmarks import PICKS


def smooth(a, sigma):
    return gaussian_filter1d(a,sigma,axis=0,mode='wrap')


def periodic(s, points, period):
    return CubicSpline(np.r_[s,period],np.vstack((points,points[0])),bc_type='periodic')


def speed(xy):
    return np.linalg.norm(xy, axis=1)


def knots_for_span(span, step):
    # Integrate the desired control density along the edge's own arc length.
    u = np.arange(len(span)+1)*step
    integral = np.r_[0,np.cumsum(step/span)]
    return np.interp(np.linspace(0,integral[-1],round(integral[-1])+1),integral,u)


def basis(s, grid, derivative=0):
    """Periodic cubic basis and its derivatives with shared seam coefficients."""
    extend = np.r_[grid[-4:-1]-grid[-1],grid,grid[1:4]+grid[-1]]
    count = len(grid)-1
    matrix = sparse.eye(count,format='csr')
    matrix = sparse.vstack((matrix,matrix[:3]),format='csr')
    degree = 3
    for _ in range(derivative):
        delta = degree / (extend[degree+1:-1]-extend[1:-degree-1])
        matrix = sparse.diags(delta) @ (matrix[1:]-matrix[:-1])
        extend = extend[1:-1]
        degree -= 1
    return BSpline.design_matrix(s,extend,degree) @ matrix


def regression(data, weights, step, radius, tolerance, iterations=4):
    """Robust periodic regression. radius sets the shortest retained length scale."""
    s = np.arange(len(data))*step
    grid = knots_for_span(2.35*radius, step)
    B = basis(s,grid)
    D = basis(s,grid,3)
    Q = D.T @ sparse.diags(radius**6) @ D
    mean = data.mean(axis=0)
    y = data-mean
    w = weights
    for _ in range(iterations):
        M = B.T @ sparse.diags(w)
        controls = spsolve((M @ B + Q).tocsc(), M @ y)
        estimate = (B @ controls).reshape(data.shape)
        residual = speed(estimate-y)
        w = weights/np.sqrt(1+(residual/tolerance)**4)
    return estimate+mean, grid, np.asarray(controls).reshape(-1,data.shape[1])+mean


def design_radius(xy, step):
    # Long controls on straights. A short hairpin needs more freedom in each
    # transition than a high-speed sweep. Estimate density on a broad baseline.
    a = smooth(xy-xy.mean(0), 5/step)
    b = unit(np.roll(a,-1,0)-np.roll(a,1,0))
    rate = speed(np.roll(b,-1,0)-np.roll(b,1,0))/(2*step)
    k = maximum_filter1d(rate,round(18/step),mode='wrap')
    k = smooth(k,3/step)
    return np.clip(.33/np.sqrt(k.clip(1e-6)),1.05,10)


def arc_samples(obs, quality, count=None):
    # Seed parameters from the smoothed polygon to avoid adding the length of
    # every measurement error. Values given to the solver are the observations.
    increments = length(smooth(obs, 2))
    indices, = np.nonzero(increments>.001)
    s = np.r_[0,np.cumsum(increments[indices])]
    n = count or round(s[-1]*2)
    u = np.arange(n)*s[-1]/n
    def resample(x):
        return np.interp(u, s[:-1], x[indices], period=s[-1])
    return np.column_stack([resample(c) for c in obs.T]),resample(quality),s[-1]/n


def make_curve(observations, confidence, passes=2):
    xy,quality,step = arc_samples(observations,confidence)
    weight = np.clip(quality,.12,1)
    for _ in range(passes):
        radius = design_radius(xy, step)
        fit, grid, controls = regression(xy,weight,step,radius,.15)
        # Replace provisional chord parameters by arc distances on the fitted
        # curve. Retain each original observation and discard tangential noise.
        normal = left(fit)
        signed = ((xy-fit)*normal).sum(1)
        xy = fit+signed[:,None]*normal
        increments = length(fit)
        s = np.r_[0,np.cumsum(increments)]
        u = np.arange(len(xy))*s[-1]/len(xy)
        xy = np.column_stack([np.interp(u,s[:-1],c,period=s[-1]) for c in xy.T])
        weight = np.interp(u,s[:-1],weight,period=s[-1])
        step = s[-1]/len(xy)
    return fit,grid,controls


def observed(name, side):
    src = np.load(SURVEY/f'{name}-observed.npz')
    xy, quality = src[side], src['q'+side]
    if name=='sarthe':
        from carriageway import tangent_observations
        xy,quality = tangent_observations(xy,quality,side)
    for a,b,points in sorted(PICKS.get((name,side),[]),reverse=True):
        i,j = round(2*a),round(2*b)
        anchors = np.vstack((xy[i],points,xy[j]))
        t = np.r_[0,np.cumsum(speed(np.diff(anchors,axis=0)))]
        if t[-1] > 2.2*(b-a) or t[-1] < .1*(b-a):
            raise ValueError(f'Check CRS and order of {name} {side} controls at {a}')
        spline = CubicSpline(t,anchors,bc_type='natural')
        extra = spline(np.arange(.5,t[-1]-.1,.5))
        xy = np.vstack((xy[:i+1],extra,xy[j:]))
        quality = np.r_[quality[:i+1],np.ones(len(extra)),quality[j:]]
    return xy,quality


class Curve:
    """Independent arc-length query on a closed line."""
    def __init__(self, points):
        self.xy = points
        self.s = np.r_[0,np.cumsum(length(points))]
        self.total = self.s[-1]
        self.f = periodic(self.s[:-1],points,self.total)
        self.tree = cKDTree(points)

    def nearest(self, xy, tangent=None):
        # Solve for a point on the curve. With a tangent given this is the
        # intersection with a crosscut, otherwise it is an orthogonal projection.
        t = self.s[self.tree.query(xy)[1]]
        for _ in range(4):
            p = self.f(t)
            v = self.f(t,1)
            direction = v if tangent is None else tangent
            scale = np.maximum((v*direction).sum(1), .3)
            t -= np.clip(((p-xy)*direction).sum(1)/scale,-3,3)
        return t%self.total, self.f(t)


def edges(name):
    both = {}
    for side in 'LR':
        points,q = observed(name,side)
        fit,grid,controls = make_curve(points,q)
        s,match = Curve(fit).nearest(points)
        res = speed(points-match)
        u = unit(np.roll(fit,-1,0)-fit)
        print(name,side, 'length',round(sum(length(fit)),2), 'spans',len(grid)-1,
              'error cm',np.round(np.percentile(res,[50,90,99,100])*100,1), 'peak k',
              round(max(speed(np.roll(u,-1,0)-u)/length(fit)),4),flush=True)
        both[side] = fit
        both[side+'Grid'] = grid
        both[side+'Control'] = controls
    np.savez(SURVEY/f'{name}-curves.npz',**both)


if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        edges(name)
