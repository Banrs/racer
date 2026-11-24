"""Front wheelhouse side mould and spindle-indexed wheel opening. Metres."""
from math import cos, radians, sin
from mathutils import Vector
from cockpit_package import interpolation
from forebody_stations import installed_point
from package import FRONT_AXLE, FRONT_RADIUS

# The trim die is mounted to the installed front spindle. Its forward upper
# quadrant is circular. Additional clearance opens behind the tyre. Both
# sides use this one three-dimensional tool, regardless of camera position.
# Radial allowance on the control die. The rolled coedge sits slightly
# inside the cage after subdivision.
UPPER_CLEARANCE=.0215
TRAILING_RELIEF=.043
FRONT_END=radians(201.)
REAR_END=radians(-9.)
FORE_SECTION=-2.045
AFT_SECTION=-1.148
COURSES=(.05,.20,.49,.78,.946,1.)
CROWN=radians(90.)

def ease(x):
    t=max(0.,min(1.,x))
    return t*t*(3.-2.*t)

def cubic(a,b,c,d,t):
    s=1.-t
    return a*s**3+3.*b*s*s*t+3.*c*s*t*t+d*t**3

def angle_at_section(x):
    if x<FRONT_AXLE:
        t=(FRONT_AXLE-x)/(FRONT_AXLE-FORE_SECTION)
        return CROWN+(FRONT_END-CROWN)*t*(.67+.33*t)
    t=(x-FRONT_AXLE)/(AFT_SECTION-FRONT_AXLE)
    return CROWN+(REAR_END-CROWN)*t*(.68+.32*t)

def opening_radius(angle):
    c,st=cos(angle),sin(angle)
    clearance=UPPER_CLEARANCE+TRAILING_RELIEF*max(c,0.)**2*(1.-.46*st)
    if st<0. and c<0.:clearance+=.128*st*st
    return FRONT_RADIUS+clearance

def form_wheelhouse(h,stations,chart,nose_folds,nose_roll):
    roof=[installed_point(chart(s,1.)) for s in stations]
    # The seam between the formed upper bonnet and cheek remains the original
    # NURBS coedge. Width on the die follows the native longitudinal section.
    width=interpolation([(a.x,a.y) for a in roof])
    def cut(angle):
        c,st=cos(angle),sin(angle)
        radius=opening_radius(angle)
        x=FRONT_AXLE+radius*c
        return Vector((x,width(x)[0]-.003,FRONT_RADIUS+radius*st))
    nose=[installed_point(p) for p in nose_folds(1.)]
    fore=cut(FRONT_END);heel=nose[-1]
    fore_direction=(cut(FRONT_END-.001)-fore).normalized()
    aft=cut(REAR_END)
    # The outboard sill curves smoothly through a continuous bottom fillet into
    # the lower intake lip and rises cleanly into the sidepod shoulder.
    aft_line=interpolation(((AFT_SECTION,aft.x,aft.y,aft.z),
                 (-1.110,-1.110,.968,.280),(-1.055,-1.055,.956,.282),
                 (-1.015,-1.015,.946,.298),(-.980,-.980,.936,.365),
                 (-.942,-.942,.922,.488),(-.912,-.912,.904,.568),(-.883,-.883,.888,.613)))
    lower=[]
    for a in roof:
        if a.x<FORE_SECTION:
            t=(a.x-roof[0].x)/(FORE_SECTION-roof[0].x)
            b=cubic(heel,heel+Vector((.090,.014,-.004)),fore-.036*fore_direction,fore,t)
        elif a.x>AFT_SECTION:
            b=Vector(aft_line(a.x))
        else:
            b=cut(angle_at_section(a.x))
        lower.append(b)
    def surface_course(i,t):
        a,b=roof[i],lower[i]
        direction=(a-installed_point(chart(stations[i],.996))).normalized()
        d=(a-b).length
        arm=min(.020,.20*d)
        # The cheek leaves the outer crown tangentially and turns back into
        # the rolled arch flange. Whole transverse sections carry the change.
        c0=a+direction*arm
        c1=b+(a-b)*.23+Vector((0,min(.0045,.020*d),0))
        return cubic(a,c0,c1,b,t)
    h.cage.region='Front arch'
    last=roof
    for k,t in enumerate(COURSES):
        row=[]
        for i,a in enumerate(roof):
            p=surface_course(i,t)
            # The first former joins the complete physical nose hem, including
            # its convex hanging cheek and its fence-stay seat.
            fore_blend=1.-ease((a.x-roof[0].x)/.075)
            if fore_blend:
                p+=(nose[k+1]-surface_course(0,t))*fore_blend
            row.append(p)
        h.strip(last,row);last=row
    h.cage.region='Front arch return'
    nose_returns=[installed_point(p) for p in nose_roll(1.)]
    for k,(depth,drop,mat) in enumerate(((.003,-.001,0),(.008,-.0015,0),(.019,-.0006,1))):
        gauge=Vector((0.,-depth,drop));offset=nose_returns[k]-heel-gauge
        row=[b+gauge+offset*(1.-ease((a.x-roof[0].x)/.060)) for a,b in zip(roof,lower)]
        h.strip(last,row,mat);last=row
