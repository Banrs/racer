"""RB17 display-car package. Metres, Blender X rearwards, Y across, Z up.

Reference-derived dimensions. Change the package and recheck orthographic views
before adjusting secondary panels, lights or material passes.
"""
PAINTED_NOSE_STATION = -2.601
NOSE, TAIL = -2.635, 2.50
WHEELBASE = 3.15  # User-supplied datum, axle center to axle center.
AXLE_MIDPOINT = 0.0
FRONT_AXLE, REAR_AXLE = AXLE_MIDPOINT - WHEELBASE/2, AXLE_MIDPOINT + WHEELBASE/2
RIM_BEAD_DIAMETER = 18 * .0254  # Nominal bead seat, not the rolled lip.
RIM_FLANGE_RADIUS = .253
FRONT_RADIUS, REAR_RADIUS = .348, .355
FRONT_HALF_TRACK, REAR_HALF_TRACK = .7859, .79922
FRONT_TYRE_WIDTH, REAR_TYRE_WIDTH = .350, .380
HALF_WIDTH = 1.017
