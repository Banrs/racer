"""Physical cross-section of the painted nose, from its upper die to the carbon return."""
from bisect import bisect_right

# The rolled tip projects forward of the first upper mould control. Millimetre
# support spacing in the cage resolves the radius before subdivision.
UPPER_TO_TIP = .012
LEADING_SECTION = (
    (0.,0.),(-.0070,-.0036),(-.0137,-.0115),(-.0134,-.0202),
    (-.0015,-.0300),(.078,-.0600),(.190,-.0690))
# Physical stations measured rearward from the upper nose coedge.
CROWN_STATIONS = (0.,.025,.068,.118,.173,.291,.411)
# Clamped cubic crown spline. Three level tail controls bring both slope
# and curvature to zero where the formed crown rejoins the parent bonnet.
_CROWN_KNOTS = (CROWN_STATIONS[0],)*4 + CROWN_STATIONS[1:-1] + (CROWN_STATIONS[-1],)*4
_CROWN_CONTROLS = (-.008,-.00133254,.01216507,.02122262,.02269146,
                   .01588332,0.,0.,0.)


def crown_height(x):
    if x <= 0.:
        return _CROWN_CONTROLS[0]
    if x >= _CROWN_KNOTS[-1]:
        return 0.
    span = bisect_right(_CROWN_KNOTS, x) - 1
    controls = list(_CROWN_CONTROLS[span-3:span+1])
    for order in range(1,4):
        for j in range(3,order-1,-1):
            lo = _CROWN_KNOTS[span-3+j]
            hi = _CROWN_KNOTS[span+1+j-order]
            alpha = (x-lo)/(hi-lo)
            controls[j] = (1.-alpha)*controls[j-1] + alpha*controls[j]
    return controls[3]


def shoulder(y):
    t=min(1.,max(0.,(abs(y)-.15)/.59))
    return (1.-t)**2*(1.+2.*t)

def crown(distance,y):
    if distance>=CROWN_STATIONS[-1]:return 0.,0.
    t=min(1.,max(0.,distance/.075));weight=shoulder(y)
    return weight*UPPER_TO_TIP*(1.-t)**2*(1.+2.*t),weight*crown_height(distance)
