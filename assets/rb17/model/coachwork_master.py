"""Bicubic parent mould for the silver clamshells.

The columns are transverse design controls. In the axle sections they describe
bonnet, suspension trough, rising wheel crown and outside roll. In the waist
sections the same sheet ends at the upper mould edge of the sidepod cassette.
The forward and aft plan sweep is part of the three-dimensional control net.
Every trimmed panel and construction surface evaluates this same physical mould.
"""
from bisect import bisect_right
from functools import lru_cache
import numpy as np
from mathutils import Vector
from nose_section import crown, CROWN_STATIONS
from cockpit_package import canopy_join, JOIN_SECTIONS, interpolation, PLINTH_TIP, PLINTH_SHOULDER, plinth_section

# Forward shoulder, trough, crown and outward roll of the original package,
# recast as physical transverse controls. Each pair is half-breadth, height.
# The first control in every row is the inboard bonnet or cockpit coedge.
AXLE_SECTIONS = {
 -2.481: [( .078,.368),(.211,.369),(.365,.380),(.522,.389),(.655,.404),(.766,.422),(.848,.439),(.900,.447)],
 -2.308: [( .091,.396),(.220,.402),(.373,.408),(.513,.423),(.652,.465),(.771,.487),(.887,.490),(.945,.474)],
 -2.070: [( .093,.502),(.221,.456),(.372,.440),(.499,.453),(.602,.554),(.781,.611),(.926,.621),(.979,.547)],
 -1.841: [( .103,.564),(.212,.503),(.363,.473),(.489,.468),(.585,.654),(.781,.717),(.941,.724),(.994,.652)],
 -1.575: [( .151,.566),(.249,.537),(.386,.504),(.507,.495),(.595,.728),(.792,.769),(.949,.767),(1.005,.721)],
 -1.325: [( .245,.589),(.329,.563),(.426,.538),(.537,.545),(.619,.694),(.804,.741),(.946,.738),(1.002,.683)],
 -1.065: [( .382,.623),(.442,.604),(.522,.593),(.589,.614),(.684,.667),(.812,.680),(.934,.669),(.976,.627)],
 -0.883: [( .466,.645),(.517,.632),(.578,.626),(.641,.633),(.715,.644),(.788,.644),(.860,.636),(.899,.626)],
  1.070: [( .272,.719),(.360,.665),(.466,.600),(.547,.571),(.632,.635),(.773,.659),(.923,.655),(.985,.609)],
  1.310: [( .240,.675),(.320,.626),(.432,.574),(.541,.545),(.614,.717),(.795,.761),(.959,.763),(1.014,.715)],
  1.590: [( .217,.621),(.291,.586),(.418,.544),(.528,.518),(.610,.748),(.805,.791),(.962,.800),(1.016,.749)],
  1.865: [( .201,.580),(.278,.561),(.416,.526),(.538,.515),(.616,.712),(.805,.753),(.954,.757),(1.008,.687)],
  2.061: [( .192,.577),(.301,.586),(.442,.580),(.546,.572),(.642,.663),(.803,.696),(.926,.687),(.982,.619)],
  2.235: [( .193,.577),(.288,.607),(.419,.618),(.533,.620),(.627,.638),(.765,.643),(.877,.622),(.924,.572)],
}
# The pocket and blade are a separate composite moulding where the recess
# deepens. This sheet supplies its upper edge. Heights belong to the 3D
# section; a longitudinal station carries the entire transverse section.
WAIST_SECTIONS = {
 -.720: (.790,.633,(.652,.640,.634,.632,.634,.637,.637)),
 -.563: (.716,.639,(.660,.651,.645,.642,.641,.642,.642)),
 -.395: (.682,.640,(.674,.664,.656,.648,.642,.641,.642)),
 -.150: (.651,.631,(.690,.681,.670,.655,.642,.632,.632)),
  .105: (.645,.604,(.710,.694,.671,.641,.615,.604,.605)),
  .245: (.645,.582,(.725,.694,.661,.617,.586,.575,.582)),
  .430: (.673,.561,(.749,.710,.653,.584,.549,.549,.562)),
  .600: (.775,.566,(.762,.714,.638,.555,.536,.554,.569)),
  .770: (.895,.578,(.752,.699,.619,.543,.543,.566,.584)),
  .910: (.940,.591,(.738,.677,.596,.536,.578,.600,.602)),
}
LONGITUDINAL=tuple(sorted(set(AXLE_SECTIONS)|set(WAIST_SECTIONS)))
V_KNOTS=[0.0]*4+[1/6,2/6,3/6,4/6,5/6]+[1.0]*4
U_MIN,U_MAX=LONGITUDINAL[0],LONGITUDINAL[-1]
NOSE_HEIGHT=interpolation([(-2.481,.368),(-2.308,.406),(-2.070,.494),(-1.931,.552),(PLINTH_TIP,.581)])


def _smoothstep(a,b,x):
    t=min(1.,max(0.,(x-a)/(b-a)))
    return t*t*(3-2*t)


def _last_controls(x):
    if x in AXLE_SECTIONS:
        return AXLE_SECTIONS[x]
    width,edge_z,heights=WAIST_SECTIONS[x]
    root=canopy_join(x)[0]
    fractions=(.10,.235,.40,.54,.68,.82,.94)
    return [(root+f*(width-root),z) for f,z in zip(fractions,heights)]+[(width,edge_z)]


def _shaped_x(s,y):
    # A rounded bonnet in plan and a swept rear shut face. The front two
    # stations carry the designed sweep into the crowns without flattening.
    nose_sweep=.415*(max(0.,y)/.90)**2.48
    if s < -1.85:
        nose_sweep*= (max(0,(-1.85-s)/(-1.85-U_MIN)))**1.05
    else:
        nose_sweep=0.
    tail_sweep=(.048-.128*(y/.925)**1.65)*_smoothstep(1.935,U_MAX,s)
    return s+nose_sweep+tail_sweep


def _natural_slopes(x,p):
    """C2 interpolation through transverse section *controls*, in metres."""
    x=np.asarray(x);h=np.diff(x);n=len(x)
    m=np.zeros((n,n));rhs=np.zeros((n,)+p.shape[1:]);m[0,0]=m[-1,-1]=1.
    sec=np.diff(p,axis=0)/h.reshape((-1,)+(1,)*(p.ndim-1))
    for i in range(1,n-1):
        m[i,i-1:i+2]=(h[i-1],2*(h[i-1]+h[i]),h[i]);rhs[i]=6*(sec[i]-sec[i-1])
    second=np.linalg.solve(m,rhs.reshape(n,-1)).reshape(p.shape)
    slopes=np.empty_like(p)
    for i,dx in enumerate(h):slopes[i]=sec[i]-dx*(2*second[i]+second[i+1])/6
    slopes[-1]=sec[-1]+h[-1]*(second[-2]+2*second[-1])/6
    return slopes


def _hermite(s,x,p,d):
    j=max(0,min(len(x)-2,bisect_right(x,s)-1));h=x[j+1]-x[j];t=(s-x[j])/h;q=1-t
    return q*q*(1+2*t)*p[j]+q*q*t*h*d[j]+t*t*(3-2*t)*p[j+1]-q*t*t*h*d[j+1]


def _inboard(s):
    if s<PLINTH_TIP:return (s,0.,NOSE_HEIGHT(s)[0])
    if s<PLINTH_SHOULDER:
        x,y=plinth_section(s)
        return x,y,canopy_join(x)[1]
    y,z=canopy_join(min(2.170,s))
    if s>2.170:z-=.048*_smoothstep(2.170,U_MAX,s)
    tail=(.048-.128*(y/.925)**1.65)*_smoothstep(2.170,U_MAX,s)
    return (s+tail,y,z)


def _build_master():
    design=np.array([[(_shaped_x(s,y),y,z) for y,z in _last_controls(s)] for s in LONGITUDINAL]);d=_natural_slopes(LONGITUDINAL,design)
    # Insert the cockpit's actual installation stations into the first row of
    # controls so the cabin and body use the same native boundary curve.
    xs=tuple(sorted(set(LONGITUDINAL)|{U_MIN+distance for distance in CROWN_STATIONS if distance>0.}|{z[0] for z in JOIN_SECTIONS}|{-1.931,(PLINTH_TIP+PLINTH_SHOULDER)*.5}))
    nets=np.stack([np.vstack((_inboard(s),_hermite(s,LONGITUDINAL,design,d))) for s in xs]);der=np.empty_like(nets)
    for i,s in enumerate(xs):
        step=1e-5
        lo=max(U_MIN,s-step);hi=min(U_MAX,s+step)
        der[i,1:]=(_hermite(hi,LONGITUDINAL,design,d)-_hermite(lo,LONGITUDINAL,design,d))/(hi-lo)
        der[i,0]=(np.array(_inboard(hi))-np.array(_inboard(lo)))/(hi-lo)
    strips=[]
    for i in range(len(xs)-1):
        h=(xs[i+1]-xs[i])/3
        end=der[i+1].copy()
        start=der[i].copy()
        # The uncut bonnet centre and the rounded cassette share one trimming
        # corner. The first cassette span runs transversely at its foremost point.
        if xs[i+1] in (PLINTH_TIP,PLINTH_SHOULDER):
            end[0]=(np.array(_inboard(xs[i+1]))-np.array(_inboard(xs[i+1]-1e-6)))/1e-6
        if xs[i] in (PLINTH_TIP,PLINTH_SHOULDER):
            start[0]=(np.array(_inboard(xs[i]+1e-6))-np.array(_inboard(xs[i])))/1e-6
        strips.append(np.stack((nets[i],nets[i]+h*start,nets[i+1]-h*end,nets[i+1])))
    # Add the section crown as cubic controls in both native parameters.
    # All cutters and mounted optics subsequently evaluate this same surface.
    for i, (s0, s1) in enumerate(zip(xs, xs[1:])):
        if s0 >= U_MIN + CROWN_STATIONS[-1]:
            break
        def lifted(s, transverse):
            return np.array([crown(max(0.,s-U_MIN),y) for y in transverse])
        h=(s1-s0)/3.
        eps=min(1.e-5,(s1-s0)/10.)
        a=lifted(s0,nets[i,:,1]); b=lifted(s1,nets[i+1,:,1])
        d0=(lifted(s0+eps,nets[i,:,1]+eps*der[i,:,1])-a)/eps
        d1=(b-lifted(s1-eps,nets[i+1,:,1]-eps*der[i+1,:,1]))/eps
        delta=np.stack((a,a+h*d0,b-h*d1,b))
        strips[i][:,:,0]+=delta[:,:,0]
        strips[i][:,:,2]+=delta[:,:,1]
    return xs,np.array(strips)


STATIONS,SPANS=_build_master()


@lru_cache(maxsize=8192)
def _section(s):
    s=min(U_MAX,max(U_MIN,s));j=min(len(SPANS)-1,bisect_right(STATIONS,s)-1);j=max(0,j)
    t=(s-STATIONS[j])/(STATIONS[j+1]-STATIONS[j]);u=1-t
    return np.array([u*u*u,3*u*u*t,3*u*t*t,t*t*t])@SPANS[j].reshape(4,27)


@lru_cache(maxsize=65536)
def _basis(v):
    v=min(1.,max(0.,v));span=min(8,3+int(v*6));knots=V_KNOTS
    n=[1.,0.,0.,0.];left=[0.]*4;right=[0.]*4
    for j in range(1,4):
        left[j]=v-knots[span+1-j];right[j]=knots[span+j]-v;saved=0.
        for r in range(j):
            a=n[r]/(right[r+1]+left[j-r]);n[r]=saved+right[r+1]*a;saved=left[j-r]*a
        n[j]=saved
    return span-3,np.array(n)


def point(s,v):
    row=_section(float(s)).reshape(9,3);start,weights=_basis(float(v));return Vector(weights@row[start:start+4])


def outer_coedge(s):
    return point(s,1.)


def master_net():
    cps=np.concatenate([SPANS[0]]+[span[1:] for span in SPANS[1:]])
    knots=[STATIONS[0]]*4+[s for s in STATIONS[1:-1] for _ in range(3)]+[STATIONS[-1]]*4
    return {'degree':[3,3],'knotsU':knots,'knotsV':V_KNOTS,'controlNet':cps.tolist(),
            'designStations':list(LONGITUDINAL),'description':'Bicubic, untrimmed silver coachwork mould before tooling for vents, arches and the separate sidepod cassette. Metres; Blender X aft, Y to the right, Z up.'}


@lru_cache(maxsize=65536)
def _across(s,y):
    row=_section(float(s)).reshape(9,3)
    if y<=row[0,1]:return 0.
    if y>=row[-1,1]:return 1.
    a,b=0.,1.
    v=(y-row[0,1])/(row[-1,1]-row[0,1])
    for _ in range(11):
        start,w=_basis(v); residual=w@row[start:start+4,1]-y
        if abs(residual)<3.e-8:return v
        if residual<0:a=v
        else:b=v
        h=.00015 if v<.9998 else -.00015
        j,d=_basis(v+h);dy=(d@row[j:j+4,1]-y-residual)/h
        vnew=v-residual/max(.035,dy)
        v=vnew if a<vnew<b else (a+b)*.5
    return v


def nose_edge(y):
    return point(U_MIN,_across(U_MIN,abs(y)))


@lru_cache(maxsize=65536)
def parameters_at(x,y):
    """Invert the common mould for cutting a physical tooling contour."""
    y=abs(float(y));x=float(x);s=min(U_MAX,max(U_MIN,x))
    if U_MIN<=s<=U_MAX:
        lo,hi=U_MIN,U_MAX
        for _ in range(14):
            v=_across(s,y);err=point(s,v).x-x
            if abs(err)<1.e-7: return s,v
            if err>0:hi=s
            else:lo=s
            h=.0006 if s<U_MAX-.001 else -.0006
            slope=(point(s+h,_across(s+h,y)).x-x-err)/h
            guess=s-err/max(.19,slope)
            s=guess if lo<guess<hi else (hi+lo)*.5
    return s,_across(s,y)


def skin_at(x,y):
    return point(*parameters_at(x,y))


def normal_at(x,y):
    y=abs(y);d=.0006
    a=skin_at(x+d,y)-skin_at(x-d,y);b=skin_at(x,y+d)-skin_at(x,y-d)
    normal=a.cross(b)
    if normal.length<1e-10:
        x=max(x,nose_edge(y).x+.002);a=skin_at(x+d,y)-skin_at(x-d,y);normal=a.cross(skin_at(x,y+d)-skin_at(x,y-d))
    return normal.normalized() if normal.length else Vector((0.,0.,1.))
