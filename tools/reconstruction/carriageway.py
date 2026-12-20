"""Measurements at the public-road parts of the 24 Hours.

Interior lane markings, junction arrows and central hatching can give a
stronger return than the edge. Look for a sustained change in the *surface*
on opposite sides of each candidate. Measure the width available behind
those markings. An open intersection supplies no usable shoulder observation.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d


# Rough search windows to either side of the national road. The windows
# widen at the split to the chicanes. Each side sees different crossroads.
WINDOWS = [
    # Guide chainage, L search, R search
    [(2147,5.3,5.7),(2200,6.5,5.6),(2250,7.4,6),(2315,6,7.4),
     (2380,5.6,7.7),(2480,6.5,6.7),(2680,6.6,7),(2880,6.4,7.4),
     (3140,7.2,7.5),(3450,7,7.4),(3630,7.7,7.4),(3750,8.1,6.7),
     (3820,8.4,6.2),(3895,5,8.9),(3930,4,9),(3960,5.1,8.0),
     (4000,7.3,6.6),(4025,7.1,6.8)],
    [(4226,6.6,6.3),(4260,7.7,7.7),(4300,7.7,7.4),(4360,8.6,6.4),
     (4410,9.5,6.7),(4480,9.3,6.6),(4540,9.3,6.5),(4680,6.6,7.8),
     (4780,7.1,6.7),(4880,7.1,7),(5230,7.1,7),(5380,7.3,6.7),
     (5570,8.1,6.3),(5730,8.3,6.1),(5840,7.7,6.0),(5940,7.2,7.2),
     (5975,7.3,6.7)],
    [(6245,8.4,8.6),(6280,7.9,9.1),(6330,7.4,8.4),(6470,7.3,7.4),
     (6700,7.0,7.3),(6850,7.9,6.6),(7000,8.0,5.9),(7100,7.8,6.3),
     (7200,7.3,7),(7270,6.3,7.3),(7370,5.6,8.7),(7460,5.4,8.4),
     (7520,6.0,7.6),(7555,6.0,6.9)],
    [(7834,6.3,4.4),(7870,7.2,6.2),(8040,6.7,6.4),(8230,6.3,6.2),
     (8500,6.2,6.2),(8710,6.8,6.6),(8880,6.8,6.6),(9020,6.2,7.3),
     (9160,6.6,7.3),(9450,6.8,7.0),(9520,6.4,6.8),(9570,5.8,6.2),
     (9610,4.4,4.9)],
    [(10202,4.8,5.1),(10265,5.9,7.8),(10380,6.3,8.4),(10550,8.1,6.6),
     (10700,7.5,7.7),(10980,8.1,7.1),(11130,8.5,6.9),(11230,8.6,6.4),
     (11340,7.3,8.6),(11408,7.3,7.5),(11448,6.9,6.5)],
]


def approach(photo, laser, count, likelihood, d, sign):
    def sm(p, amount):
        return gaussian_filter1d(p,amount,axis=0,mode='nearest')
    power = 1/(1+np.exp((laser-.31)*16.))
    # Asphalt is markedly cooler than exposed soil on the IGN flight.
    chroma = photo[:,:,2].astype('f') - photo[:,:,0].astype('f')
    asphalt = 1/(1+np.exp((5.-chroma)*.27))
    valid = np.clip(count*3,0,1)
    material = (.80*valid*power+.70*asphalt)/(.80*valid+.70)
    smooth = sm(material,3.)
    def jump(length):
        w = uniform_filter1d(smooth,length,axis=1,mode='nearest')
        ind = np.arange(len(d))
        return np.take(w,ind-length//2,axis=1,mode='clip')-np.take(w,ind+length//2,axis=1,mode='clip')
    contrast = .75*jump(9)+.57*jump(18)
    score = .8*contrast+.33*likelihood
    cost = np.zeros_like(likelihood)
    strength = np.zeros((len(cost),1),'f')
    for obs in WINDOWS:
        s,l,r = np.array(obs).T
        k = np.arange(int(s[0]*2),int(s[-1]*2)+1)
        target = np.interp(k*.5,s,l if sign==1 else r)
        err = abs(d[None,:]-target[:,None])
        cost[k] = .065*err + .24*np.maximum(0,err-.89)**2
        strength[k,0] = np.minimum(1.,np.minimum(k*.5-s[0],s[-1]-k*.5)/4.)
    return strength,score,cost


# Long-baseline surveys in Lambert 93. Each record gives a search station,
# an origin and bearing in the national grid, then x, left and right in m.
# The search station distinguishes nearby roads and has no geometric role.
# Measurements on the two sides of a side road determine the continuation.
# Local increases in hard shoulder stay in the apron. Neither parking bays
# nor the bypass around a chicane should displace the alignment.
TANGENTS = [
    # Tertre Rouge, beyond the public-road merge
    (2180,(492880.344,6765874.307),(.5161855,-.8564768), [
        (-2,6.24,-6.42),(23,7.86,-3.87),(44,8.11,-3.39),(79,7.94,-3.44),
        (117,7.71,-5.04),(165,7.54,-5.62),(252,7.41,-5.74),(306,7.32,-5.94)]),
    # The first pair of bus lay-bys and the braking apron before Daytona
    (2700,(493121.201,6765416.101),(.2730708,-.961994), [
        (-30,7.35,-5.73),(265,7.26,-5.88),(423,7.59,-6.56),
        (757,7.62,-6.43),(1180,7.91,-6.13),(1315,8.02,-6.01)]),
    # Carrefour de la route de Tours. Take the outer edges, not the
    # narrow channel between the arrows for public traffic.
    (4260,(493540.434,6763946.259),(.2735566,-.9618559), [
        (19,7.54,-6.59),(124,7.62,-6.53),(430,7.64,-6.40),
        (1150,7.47,-6.51),(1680,7.15,-6.68),(1711,7.19,-6.61)]),
    # Third stretch towards the kink, slight taper on the left.
    (6480,(494134.344,6761842.463),(.0299338,-.9995519), [
        (66,9.48,-4.76),(301,8.37,-5.58),(604,6.64,-6.50),
        (681,6.21,-6.89)]),
    (7190,(494154.882,6761132.861),(.018292,-.9998327), [
        (-22,6.98,-6.82),(260,7.11,-6.58),(343,7.02,-6.57)]),
    # Road to Indianapolis, interrupted by two fast right-hand kinks
    (7820,(494026.804,6760619.131),(-.9543762,.2986069), [
        (37,4.94,-8.53),(585,6.98,-6.50)]),
    (8600,(493291.501,6760874.498),(-.8732162,.4873331), [
        (-45,6.86,-6.63),(400,6.93,-6.40)]),
    (9140,(492828.961,6761151.223),(-.7827036,.6223946), [
        (-17,6.82,-6.58),(254,7.24,-6.16)]),
    # Arnage to the start of the permanent section.
    (10280,(492044.554,6761687.219),(-.1963369,.9805365), [
        (-41,7.41,-7.26),(383,7.26,-7.41)]),
    (10790,(491931.654,6762183.697),(-.4219516,.9066184), [
        (-3,7.23,-7.68),(221,7.61,-7.30)]),
]


def tangent_observations(xy, quality, side):
    from scipy.interpolate import PchipInterpolator
    xy, quality = xy.copy(), quality.copy()
    for station,origin,axis,observations in TANGENTS:
        x,y,z = np.asarray(observations).T
        tangent = np.asarray(axis)
        norm = np.array([-axis[1],axis[0]])
        function = PchipInterpolator(x,y if side=='L' else z)
        k = np.arange(2*int(station+x[0]-52),2*int(station+x[-1]+52))
        u = (xy[k]-origin)@tangent
        lateral = (xy[k]-origin)@norm
        u0 = u.clip(x[0],x[-1])
        target = function(u0)+(u-u0)*function(u0,1)
        fade = (1.-np.abs(u0-u)/25.).clip(0,1)
        weight = fade**3*(10.+fade*(-15.+6.*fade))
        xy[k] += (weight*(target-lateral))[:,None]*norm
        quality[k] += weight*(1.-quality[k])
    return xy,quality
