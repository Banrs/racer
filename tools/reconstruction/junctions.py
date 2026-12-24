"""Road unions, independent paint curves and splitter islands.

A lap-coordinate cross-section is useful for timing. Through an open junction
it is *not* an observation of the limit of asphalt. Survey the pieces of kerb,
paint and shared pavement as features in the plane, irrespective of race order.
"""
from dataclasses import dataclass, field
import numpy as np
import shapely as sh
from scipy.interpolate import CubicSpline, PchipInterpolator
from pit_controls import gp, plate, bus, descent, lemans, DUNLOP_AXES
from alignment import speed


def line(frame, *p, step=1.):
    xy = np.asarray(frame(*[(x,y,0,0) for x,y in p]))[:,:2]
    s = np.r_[0,np.cumsum(speed(np.diff(xy,axis=0)))]
    result = CubicSpline(s,xy,bc_type='natural')(np.linspace(0,s[-1],max(2,round(s[-1]/step)+1)))
    result[[0,-1]] = xy[[0,-1]]
    return result


def offset(path,width):
    delta = np.gradient(path,axis=0)
    return path+np.column_stack((-delta[:,1],delta[:,0]))*(width/speed(delta))[:,None]


def divider(leg,*controls):
    """One continuous paint path, independently of the apron width.

    Control indices follow the surveyed fast lane. Shape-preserving
    slopes keep parallel sections parallel on either side of a taper.
    """
    i,d = np.asarray(controls).T
    k = np.arange(int(i[0]),int(i[-1])+1)
    return leg['path'][k]+leg['N'][k]*PchipInterpolator(i,d)(k)[:,None]


def splice(*sections):
    """Fit one stroke across a change of survey frame. The knot gap
    leaves room to match the bearings on both sides of each join."""
    for a,b in zip(sections,sections[1:]):
        chord = b[0]-a[-1]
        if np.linalg.norm(chord)>16 or min(chord@(a[-1]-a[-2]),chord@(b[1]-b[0]))<.1:
            raise ValueError('Check direction and spacing at pit divider join')
    return np.vstack(sections)


def strip_rows(pair):
    l,r = pair
    # Match the normals of the two concentric arcs. At a lane splitter
    # their actual lengths and therefore the number of samples differ.
    u = np.linspace(0,1,max(len(l),len(r)))
    def regular(p):
        return CubicSpline(np.linspace(0,1,len(p)),p)(u)
    l,r = regular(l),regular(r)
    return l,r


def shape(*paths):
    poly = sh.Polygon(np.vstack(paths))
    if not poly.is_valid:
        raise ValueError(sh.is_valid_reason(poly))
    return poly


@dataclass
class Crossing:
    pavement: list = field(default_factory=list)
    limits: list = field(default_factory=list)
    white: list = field(default_factory=list)
    islands: list = field(default_factory=list)
    dashes: list = field(default_factory=list)
    stripes: list = field(default_factory=list)
    # The open intervals and the exposed boundaries are separate data.
    # Marking intervals are game station indices starting at the control.
    open: dict = field(default_factory=lambda:{'L':[], 'R':[]})


def gp_join(j,lane):
    # The final GP right-hander is a third piece of pavement between
    # the bridge and the home straight. External kerb on the outside
    # radius, a long tapered splitter between the two inside radii.
    # The curves continue through *both* junctions in plan.
    outside = line(gp,(-247.8,-98.95),(-257.4,-92.76),(-264.07,-86.25),
                   (-269.13,-79.12),(-273.93,-68),(-276.37,-59),
                   (-277.22,-49),(-276.43,-40),(-274.57,-32),(-271.69,-24),
                   (-267.11,-16),(-261.75,-9.97),(-256.04,-4.83),
                   (-250.01,-.33),(-242.72,3.51),(-236.21,6.05),(-231.53,7.47))
    div_outer = line(gp,(-206.59,-111.12),(-221.21,-102.5),(-237.95,-92.03),
                     (-248.99,-83.95),(-254.69,-78),(-260.6,-68),(-263.55,-58),
                     (-264.14,-49.5),(-262.73,-40),(-259.91,-32),(-254.93,-24),
                     (-246.68,-16),(-240.04,-12),(-232.39,-8.63),(-224.03,-7.6))
    div_inner = line(gp,(-206.59,-111.12),(-220.0,-102.15),(-234.85,-90.91),
                     (-245.01,-83.16),(-250.,-78),(-256.84,-68),(-260.04,-58),
                     (-260.91,-49),(-259.46,-40),(-256.02,-32),(-250.4,-24),
                     (-241.25,-16),(-233.18,-12),(-227.1,-10.6),(-221.2,-10.3))
    pit_edge = line(gp,(-139.41,-152.92),(-158.6,-139.46),(-181,-122.9),
                    (-203.5,-106.67),(-219.96,-94.56),(-238.07,-81.13),
                    (-245.93,-73),(-250.02,-68),(-254.39,-58),(-255.14,-50.4),
                    (-253.26,-40),(-249.37,-32),(-242.13,-24),(-235.92,-20),
                    (-227.18,-17.01),(-218.64,-16.28),(-202.67,-16.23))
    # DOP shows a tip of gravel at either end of the outside radius.
    # Each road marking stops precisely at that tip. No painted chord
    # crosses either the GP bend or the approach from the Nordschleife.
    hoh = line(gp,(-361.72,9.18),(-344.2,5.50),(-337.2,4.11),
               (-316.04,.11),(-294.12,-4.02),(-274.93,-7.61),(-262.61,-10.53))
    turn = line(gp,(-269.13,-79.12),(-275.1,-77.95),(-279.8,-77.77),
                (-285,-78.34),(-292,-80.21),(-298.1,-82.51),(-302.64,-84.63))
    # A low contrast lane separator is visible all the way to the pit wall.
    merge = line(gp,(-337.2,7.12),(-320.02,3.87),(-300,.1),(-280,-3.04),
                 (-260,-5.67),(-250,-7.05),(-238.8,-8.42))
    j.open['R'] += [(4140,4319),(24994,25132)]
    # The race drawing (ADAC 9.1) opens the last part of the GP
    # splitter. End the raised strip BEFORE the second approach, leaving
    # the two sets of paint in place on the flush part of the pavement.
    def until(p,end):
        v = np.asarray(gp((*end,0,0)))[0,:2]
        k = np.argmin(speed(p-v))
        return p[:k+1]
    # The approach part of 'outside' closes a polygon inside the live
    # road. Its paint only starts at the nose of the gravel island.
    exposed = until(outside[::-1],(-269.13,-79.12))[::-1].copy()
    exposed[0] = turn[0]
    j.white += [exposed,div_outer,div_inner,
                splice(pit_edge,divider(lane,(209,-3.28),(250,-3.28),(285,-3.13),
                                         (310,-2.91),(369,-2.91),(397,-1.74),(700,-1.74))),
                turn,hoh,merge]
    # The first 33 metres from the tip are just two converging white
    # lines. The raised red/white kerbs begin where the lines open out.
    j.islands.append((until(div_outer,(-252,-21))[33:],until(div_inner,(-249,-23))[34:]))
    # Extend the curved red/white kerb on the far side of the pit lane.
    j.stripes.append((offset(until(pit_edge,(-221,-16.3))[103:],-.51),.91,8))
    a,b = strip_rows(j.islands[-1])
    j.stripes.extend([((a+b)*.5,1.97,9),(offset(a,-.54),.92,8),(offset(b,.54),.92,8)])
    # The outer arc starts and ends on the racing surface. Keep the far
    # ends of the connecting polygon inside the adjoining pavement.
    j.pavement += [shape(outside,line(gp,(-214,1),(-209,-9)),
                         until(pit_edge[::-1],(-218,-93.7)),
                         line(gp,(-209,-106),(-211,-112),(-237,-102))),
                   shape(hoh,line(gp,(-251,-10.7),(-239,-9.1),(-244,-2.3),
                                 (-290,2.1),(-343,11.9))),
                   shape(until(pit_edge,(-219,-95)),
                         line(gp,(-219,-105),(-204,-117.6),(-173,-137.4),(-141,-157.12)))]
    j.limits.append(shape(turn,line(gp,(-297,-87.21),(-281,-85.43),(-264,-85.31))))


def gp_choices(j,lane):
    # Two mouths of the Mercedes Arena. In the 24-hour configuration
    # the intervening tyre wall is removed. Lines turn down the unused
    # route instead of extending the width of T1 across the gate.
    cross = plate(353453.295,5577583.155,-.140907,.990023)
    # The long GP route is visible behind the tyre wall. Follow the
    # two measured lines around the whole loop back to the other gate.
    inside = line(cross,(-30.63,-9.7),(-26.66,-10.1),(-20.4,-12.45),(-11.2,-16),
                  (-.72,-20.51),(11.83,-26.49),(30.08,-37.27),(45.98,-49.24),
                  (66.4,-67),(80,-77.1),(97,-82.54),(111,-83.74),(130,-80.63),
                  (146,-72.93),(157.4,-63.6),(168.3,-49.4),(175,-32),
                  (177.47,-10),(178.39,14),(178.07,38),(176.1,69),
                  (173.56,90),(168.35,111.44),(160.23,129),(148,142.3),
                  (132.68,149.41),(120,151.03),(106.5,148.73),(93.49,140.66),
                  (85.55,130.83),(80.2,118),(73.4,94.5),(67,75.16),(62.7,68.24),
                  (56.6,63.6),(49,61.76),(41,62.2),(30,65.4),(15,69.83),
                  (0,74.2),(-10,77.46),(-25.,82.35),(-39.96,87.25))
    outside = line(cross,(-33.95,9.52),(-26.01,9.31),(-17.14,6.77),(-2.07,.57),
                   (11.54,-6.12),(26.04,-15.2),(41.84,-25.9),(57.53,-37.6),
                   (74,-55.6),(89,-64.67),(106,-68.69),(122,-67),(136,-61.13),
                   (146.8,-52.6),(155.1,-41.3),(161.09,-26),(163.55,-7.2),
                   (164.1,20),(163.2,47),(160.9,73),(157,98),
                   (149,118.3),(137.4,131.76),(125,136.78),(114,136.01),
                   (105.3,131.8),(98.6,124.14),(95.2,112.92),(91.1,81.7),
                   (88.7,67.2),(84.17,57.91),(77.3,50.94),(68.5,46.56),
                   (58.4,44.46),(49.76,45.11),(43,47.19),(30,51.03),
                   (10,57.44),(-6.38,62.67),(-25,67.7),(-39.1,72.5))
    j.open['R'] += [(651,692),(761,800)]
    j.white += [inside,outside]
    j.pavement.append(shape(inside,outside[::-1]))
    # Flush painted blocks on the unused legs. Leave clear the removable
    # opening and the toe and ramp of the race kerb at both ends.
    def blocks(p,sign,start,end):
        j.stripes.append((offset(p[start:end],sign*.56),.96,8))
    blocks(outside,1,55,220)
    blocks(inside,-1,263,418)
    blocks(outside,1,392,458)
    blocks(inside,-1,-163,-87)
    blocks(outside,1,-102,-40)
    blocks(inside,-1,-44,-2)
    # Alternative, slower NGK chicane. Outer radius sweeps along the
    # barrier. The grass island has three distinct, hard tips.
    ngk = plate(353827.645,5578081.029,.974501,.224383)
    outer = line(ngk,(-2.,5.79),(4.1,5.99),(7.3,7.44),(8.42,11.89),(8.29,20.1),
                 (8.16,28.2),(9.94,37.43),(14.2,43.29),(20.8,47.99),
                 (29.4,50.95),(50.,55.67),(77.33,60.37),(92.5,62.21),(105.3,62.9))
    leg = line(ngk,(20.76,5.77),(20.56,15.8),(20.45,25.24),(20.81,29.94),(22.26,33.96),
               (24.92,36.12),(30.71,37.78),(50.91,42.17),(63.48,44.71))
    j.open['L'] += [(3988,4011),(4077,4119)]
    j.white += [outer,leg]
    j.stripes += [(offset(outer[1:26],.55),.91,8),
                  (offset(outer[65:112],.55),.91,8),
                  (offset(leg[2:43],-.6),1.05,8)]
    j.pavement += [shape(outer,line(ngk,(98,56),(86,54.4),(68,44.97)),leg[::-1],line(ngk,(18,1),(2,1)))]
    # A white broken continuation of the racing limit, and a second,
    # solid arc around the pit exit. They are not the same curve.
    j.open['R'].append((410,480))
    j.dashes.append((line(gp,(410,-7.83),(437,-8.12),(463,-8.51),(479.64,-8.96)),1.48,1.61))
    j.white += [splice(divider(lane,(396,1.87),(700,1.87),(721,2.03)),
                line(gp,(324.63,-10.88),(340.4,-10.69),(377.21,-9.57),(404.21,-8.34),
                    (422.82,-6.95),(454.93,-3.84),(470.4,-2.56),(481,-2.16),
                    (493.06,-2.81),(516.4,-6.25),(524.8,-7.36))),
                line(gp,(324.46,-20.78),(362.2,-17.91),(391.17,-15.47),(417.8,-12.97),
                    (450.9,-10.35),(479.64,-8.96))]
    # DOP20: the red service strip ends square, before the exit.
    for d,w,tone in [(-2.52,1.42,4),(-3.31,.16,1)]:
        j.stripes.append((divider(lane,(410,d),(700,d)),w,tone))
    j.white.append(line(gp,(296,-11.15),(296,-16.57)))


def spa_pits(j,lane,endurance):
    # Bright turquoise wedge in the Bus Stop. A broken separator extends
    # from its point towards the inside of the preceding right-hander.
    split = line(bus,(-191.15,29.56),(-193.33,25.32),(-194.64,20.5),(-195.25,16.948))
    right = line(bus,(-188.657,33.033),(-193.56,25.98),(-199.88,16.15),
                 (-203.28,8.08),(-205.13,.53),(-204.37,-7.61),(-200.31,-15.69),
                 (-193.02,-22.14),(-183.15,-26.61),(-170.53,-28.35),
                 (-142.24,-29.12),(-112.4,-29.67),(-93.33,-29.77))
    left = line(bus,(-195.25,16.948),(-198.61,11.01),(-200.45,5.16),(-200.27,-2.11),
                 (-197.33,-9.),(-192.49,-14.9),(-185.62,-19.58),(-177.04,-22.27),
                 (-160.26,-23.85),(-116.65,-24.39),(-93.33,-24.55))
    j.open['R'] += [(6784,6798),(462,519),(1557,1566)]
    j.dashes.append((split,1.29,1.11))
    # Join the throat to the fast lane. The line nearest the garages
    # becomes two parallel white lines, with a bevelled tip at either end.
    # The survey flight still had a red fill, removed at the 2026 GP.
    home = plate(763450.181,627040.708,-.515845,.856682)
    throat_l = line(bus,(-93.33,-24.55),(-86,-24.21),(-77,-22.7),(-38,-13.88),(-31,-13.01))
    throat_r = line(bus,(-93.33,-29.77),(-86,-29.58),(-78,-28.25),(-44,-20.17),(-32,-17.43))
    j.stripes += [
                  (line(home,(-23,-17.76),(279,-17.76)),.16,1),
                  (line(home,(-26,-16.54),(-23,-17.76)),.16,1),
                  (line(home,(279,-17.76),(281,-16.54)),.16,1)]
    for x,a,b in [(-27.55,-20.1,-12.0),(281,-22.7,-12.02),(300,-19.7,-12.31)]:
        j.white.append(line(home,(x,a),(x,b)))
    j.white.append(line(bus,(-198.81,18.086),(-182.835,12.975)))
    entry_l = splice(left,throat_l[1:],line(home,(-23,-12.86),(270,-12.86)))
    entry_r = splice(right,throat_r[1:],line(home,(-26,-16.54),(281,-16.54)))
    j.pavement += [shape(right,left[::-1],line(bus,(-191.1,25.34),(-187.,32.1)))]
    # The F1 exit *also* fans out into the historic through lane. Keep
    # the strip between the through lane and the racing surface open.
    # Release is across the corner after La Source. The fast through
    # lane stays to the driver's right for endurance races. At the
    # fork, the paint peels off the wall several metres before its end.
    left = line(descent,(15.42,-72.49),(-.25,-61.76),(-17.54,-49.84),
                (-23.04,-44.24),(-26.4,-39.59),(-28.7,-34.65),(-29.31,-29.23),
                (-28.83,-24.77),(-27.2,-19.11),(-24.25,-13.61),(-21.1,-10.41),
                (-18.04,-8.21),(-11.39,-4.76),(-4.85,-2.91),(2.02,-2.15),
                (18,-1.84),(38.85,-1.55))
    right = line(descent,(-2.89,-53.59),(-14.1,-45.7),(-19.47,-40.93),
                 (-22.86,-35.31),(-24.21,-29.45),(-23.41,-23.12),
                 (-21.32,-18.47),(-18.21,-14.73),(-11.11,-10.18),
                 (-5.54,-8.32),(2.47,-7.54),(19.07,-7.18),(38.48,-6.8))
    # The first part of the pavement edge is the retaining wall.
    # Keep the through-lane marking clear of its foot until the bend.
    approach = line(home,(278,-12.87),(300,-13.10),(315,-13.28),(323,-13.91))
    j.white += [splice(entry_l,approach,left[52:]),
                splice(entry_r,divider(lane,(560,-1.98),(566,-2.19)),right),
                line(descent,(38.48,-6.8),(38.85,-1.55)),
                line(descent,(8.41,-7.46),(8.41,-9.39))]
    j.pavement.append(shape(left,right[::-1]))
    # Alternative Bruxelles exit for the shorter left at Turn 11. The
    # grass wedge between the two limits tapers independently of the
    # old alignment and the kerbs on that road.
    alt = plate(764072.071,625544.698,-.175322,.984511)
    outer = line(alt,(-52.79,58.68),(-49.3,52.21),(-42.1,43.55),(-30.1,36.09),
                 (-20,33.25),(-11,31.15),(0,30.52),(57,31.54),(131,33.1),(199,34.44))
    inner = line(alt,(-39.8,28.61),(-33.95,25.54),(-23.24,21.59),
                 (-14,20.49),(-3,20.19),(46,21.2),(103,22.35))
    j.white += [outer,inner]
    j.stripes += [(offset(outer[:64],.64),1.16,8),(offset(inner[30:98],-.64),1.16,8)]
    j.pavement.append(shape(outer,inner[::-1]))
    # The old lane opens onto the Kemmel straight at a grazing angle.
    kemmel = plate(764005.603,626617.507,.556171,-.831068)
    left = line(kemmel,(-81.,-19.72),(-64.84,-17.61),(-46.64,-14.07),(-23.69,-9.49),
                (4.99,-4.6),(24.2,-2.67),(53.69,-.69),(64.2,-.85),(78,-1.70),
                (94,-3.63),(110,-6.1),(126,-9.3),(146.82,-14.86))
    right = line(kemmel,(-81.,-24.43),(-58.01,-20.65),(-30.94,-15.15),(-9.91,-10.81),
                 (9.15,-7.78),(25.67,-6.16),(42.34,-5.02),(55.91,-4.69))
    # The narrow red work strip is confined to the historic boxes.
    # Its white borders follow the same control curve through the taper.
    old = divider(endurance,(58,-1.91),(282,-1.91),(328,-2.12),
                             (523,-2.01),(548,-1.47),(572,-2.94),(593,-2.35),(811,-2.39),
                             (911,-2.13),(950,-1.84))
    # The end of the working strip hits the timing line square. The
    # through-lane stripes continue past it into the narrower descent.
    band = old[258-58:548-58+1]
    j.white.append(endurance['path'][548]+np.array([[2.53],[-7.05]])*endurance['N'][548])
    j.stripes.extend([(offset(band,-.49),.84,4),(offset(band,-.98),.16,1)])
    j.white += [splice(divider(endurance,(322,2.09),(533,2.09),(555,2.04),
                                          (912,2.04),(938,2.08),(952,2.94)),left),
                splice(old,right)]
    j.pavement.append(shape(left[:138],right[::-1]))
    j.white += [line(kemmel,(121.14,-2.08),(118.85,-12.05)),
                line(kemmel,(148.47,-9.1),(145.51,-18.89))]


def sarthe_pits(j,lane):
    ford_in = plate(491694.021,6764294.264,-.225792,.974176)
    exit = plate(491631.9,6765185.71,.264257,.964452)
    merge = plate(*DUNLOP_AXES)
    j.open['R'] += [(13078,13159),(387,523),(832,851)]
    j.dashes.append((line(ford_in,(-52,-4.74),(-20,-4.64),(29,-4.5)),.94,.48))
    j.white += [splice(line(ford_in,(-52,-4.74),(-34,-6.24),(-2,-8.04),(21,-9.42),
                            (43,-10.81),(63,-11.72),(81,-11.81)),
                       divider(lane,(193,-2.57),(440,-2.57),(497,-1.83),
                               (580,-1.55),(894,-1.55),(913,-1.70))),
                splice(line(ford_in,(29,-4.5),(44,-5.38),(59,-6.48),(82,-6.64)),
                       divider(lane,(194,2.58),(449,2.58),(505,2.15),
                               (581,1.91),(898,1.91),(916,1.57),(949,2.23)),
                       line(exit,(-61,-12.76),(-57,-12.38)))]
    j.white.append(divider(lane,(495,-2.86),(580,-2.69),(894,-2.69),(913,-2.84)))
    j.white.append(line(lemans,(350,-12.2),(350,-22.0)))
    # Chevron nose below T1. The long white line is a boundary for cars
    # leaving the pits, well inside the full width of the race pavement.
    left = line(exit,(-62.4,-8.53),(-50,-7.56),(-28.2,-6.3),(-12.4,-5.76),
               (7.14,-4.81),(32.,-3.76),(55,-3.21),(70,-3.9),(97.86,-6.63),(117.4,-8.79))
    right = line(exit,(10.,-13.18),(32.2,-11.36),(58.5,-9.42),(72.66,-8.74))
    j.white += [left,right,line(exit,(-62,-11.44),(-36,-8.8),(-18,-5.96))]
    j.dashes.append((line(exit,(-57,-12.38),(-30.7,-12.1),(-17.34,-12.18),(10.,-13.18)),1.16,1.12))
    for x in np.arange(-51,-17,3.82):
        top = -7.57+.052*(x+50.)
        low = top+.124*(-17.-x)*-1.
        j.stripes.extend((line(exit,(x+2.51,h),(x,(top+low)*.5)),.52,1) for h in (top,low))
    j.pavement += [shape(left,line(exit,(117,-13.8),(70,-8.78),
                    (10,-13.14),(-49,-12.86),(-61,-11.85)))]
    # At the Dunlop chicane the two strokes stop following the pit
    # centre at different angles. The white wedge opens out into dashes,
    # and the line to the right ends at the painted triangle.
    # The dashed continuation ends at the point of the island. Two
    # solids leave this same tip. On the right, the further bright
    # line in the IGN image is the coping of the concrete wall.
    lower = line(exit,(10.,-13.18),(13.,-13.35))
    apron = line(exit,(-81.,-21.37),(-57,-19.49),(-37,-18.01),
                 (-22,-17.48),(-10,-17.32),(4,-17.64))
    j.white += [splice(lower,divider(lane,(1036,2.31),(1090,2.19),(1311,2.10)),
                       line(merge,(-70.39,24.87),(-55,15.07),(-40,5.13),(-31,-.74),
                            (-25,-4.04),(-21.72,-5.04),(-18.24,-5.09),(-13.26,-4.31),(-9.69,-4.13))),
                splice(apron,divider(lane,(1030,-2.14),(1311,-2.14)),
                       line(merge,(-72.73,21.33),(-55,9.42),(-40,-.46),(-33,-5.1),
                            (-27.7,-7.88),(-22.01,-10.5))),
                line(merge,(-10.91,-11.71),(-4.63,-10.76),(2.06,-9.03),(7.44,-6.64),(13.1,-2.72))]
    j.dashes.append((line(merge,(-9.69,-4.13),(-5.1,-5.25),(.02,-5.61),
                             (6.1,-4.93),(10.76,-3.66),(13.1,-2.72)),1.86,1.03))


def junction(name,legs):
    j = Crossing()
    if name=='nurburgring24h':
        gp_join(j,legs['fromNord'])
        gp_choices(j,legs['fromNord'])
    elif name=='spa':
        spa_pits(j,legs['grandPrix'],legs['endurance'])
    elif name=='sarthe':
        sarthe_pits(j,legs['ford'])
    elif name=='nordschleife':
        # The white edge continues past the T13 escape on both sides
        # of the tribune. It remains visible in the macadam of the pit.
        j.white.append(divider(legs['t13'],(29,-1.87),(134,-1.87),(171,-1.99),(307,-1.99)))
    return j
