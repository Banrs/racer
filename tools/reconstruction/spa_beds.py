"""Spa. SPW spring and summer orthophotos, checked against 2026 race notes."""
from ground_cover import GRASS, GRAVEL, PAVED, GREEN


def belgium(plan):
    strip = plan.strip

    # La Source. Keep the diagonal access to the escape road and the long
    # taper of the stone clear of the old pit straight. The island on the
    # inside of the hairpin is asphalt, not grass under the parked trucks.
    draw = plan.patch(763333.573,627357.913,.911363,-.411603)
    draw(PAVED,'-149,11 | -99,39 | 1,39 | 112,19 | 117,4 | -24,-28 | -80,-30')
    draw(GRASS,'21,31.2 48,26 79,16.67 119,5.5 145,.1 | 208,-18 | 213,20 | 32,36')
    draw(GRAVEL,'-119.1,17 -104,25.3 -94,29 -82,30 -54,29.2 -12,28 17,26.9 44,23.2 74,16.3 99,8 116,1.1 | -77,9 | -91.4,14.8 | -102,6.5')
    draw(GREEN,'-34,-6.3 | -16.4,-6 | -22,-10 -26.9,-15.3 -30.7,-23.3')
    strip('L',GRASS,'2,0,3 235,0,5 259,0,11 350,0,11 378,0,6 384,0,2')
    strip('L',GRASS,'620,0,18 748,0,18 956,0,17')
    strip('L',PAVED,'954,0,20 997,0,23 1060,0,9')
    draw = plan.patch(763792.016,626966.952,.855183,-.518327)
    draw(GRASS,'-71,15.8 | -65.8,32.47 | -10,15 | -14,5 -26,5 -39,6.3')
    # White line up the hill, then the fast straight.
    strip('L',GRASS,'1399,0,8 1450,0,7 1650,0,8 2300,0,7 2397,0,9')
    strip('R',GRASS,'1537,0,4 1800,0,7 2299,0,8')
    strip('R',GRASS,'1078,0,1 1100,0,8 1140,0,13 1199,0,8 1238,0,4 1252,0,0')

    # Les Combes and the escape road behind the chicane. The short new
    # asphalt shoulder inside T5 replaces grasscrete (FIA §30).
    strip('R',PAVED,'2354,0,7 2390,0,7 2458,0,7 2500,0,13')
    strip('R',GRAVEL,'2356,7.25,7.25 2364,.32,7.4 2378,.24,7.4 2386,1.92,7.3 2404,1.96,7.3 2459,1.92,7.3 2467,.27,8.6 2497,.19,14.6 2516,.17,16.7 2540,.46,13 2608,.63,12.3 2630,.57,11.75 2654,.58,8.55 2680,.77,6.92 2698,.75,4.2 2703,.7,3.3')
    plan.flush('R',GRAVEL,2363,2380,2.45)
    plan.flush('R',GRAVEL,2465,2700,2.15)
    strip('R',PAVED,'2633,10.74,12 2681,7.18,11.5 2703,3.53,9 2774,0,4.8')
    draw = plan.patch(764239.053,625663.494,.227199,-.973848)
    draw(GRASS,'-9,66 20,60 54,49 74,41 | 94,11 | 23,5')
    draw(GRAVEL,'66.8,39.8 84,22 103,11 121,4.2 | 117,-1.6 98,6.2 83.2,16.6 | 77.5,22.5')
    strip('L',GRAVEL,'2626,1.1,5.8 2639,.78,7.5 2654,.19,5.54 2664,.22,8.3 2681,.25,22.2 2694,.85,24.8 2721,.89,23 2759,.87,11 2770,.89,7 2806,.9,5.1')
    strip('L',GRASS,'2806,.9,5 2820,.3,5 2993,.19,5 3021,.26,4.8')
    strip('R',GRASS,'2792,.25,5.1 3015,.27,6 3100,.15,7 3277,.69,6.8')

    # Bruxelles (Rivage). A constant-width apron in the middle of the bend,
    # two angular ends to the gravel and a triangular grass infield.
    draw = plan.patch(763925.044,625385.835,.003989,.999992)
    draw(PAVED,'-92,-41 | -91,-12 -76,6 -33,30 3,33 44,22 66,5 96,-47 | 74,-62 | 22,-3 | -51,-13 | -60,-64')
    draw(GRAVEL,'-89,-12 -77,-3 -44,16 -20,25 2,28 29,22 44,14 | 51,14 | 94,-55 | 86,-60 62,-23 48,-2 31,9 5,15 -14,14 -31,8 -49,-3 -64,-18 -73,-40')
    plan.flush('L',GRAVEL,2629,2805,1.89)
    strip('L',GREEN,'2963,.67,1.4 3025,.48,1.4 3067,.1,1.34 3104,.1,1.34 3120,.93,1.35')
    draw = plan.patch(764040.45,625487.764,.838092,.54553)
    draw(GRASS,'-53.8,4 | -53.8,28 | 19,28 | 22,25 16,17 6,11 -7,5.1')
    draw(GRASS,'18,4 33,9 47,21 57,36 66,60 78,91 | 56,90 41,50 30,24 14,11 -10,4')
    strip('R',PAVED,'3281,.25,6 3296,0,18 3315,0,18 3341,0,10')
    strip('R',GRAVEL,'3340,.81,11 3350,.8,9.4 3378,.75,7.74 3412,.76,5.41')
    strip('R',GREEN,'3410,.72,2.22 3480,.57,2.18 3682,.55,2.12 3762,.42,1.87')
    strip('R',GRASS,'3446,2.2,5.4 3504,2.20,5 3710,2.11,5 3772,1.76,5.4 3801,.1,7')
    strip('L',GRASS,'3413,0,8 3644,0,9 3834,0,7 4212,0,7 4413,.79,6 4457,.98,5.9')

    draw = plan.patch(764072.071,625544.698,-.175322,.984511)
    draw(GRASS,'-54,67 | -21,74 | -16,39 | 201,44.83 | 201,32 | -5,28 -26,33 -43,46')
    draw(PAVED,'-44,35 | -31,19 -18,9 -4,4 14,4.94 | 205,33.5 | 205,34.55 | 0,30.67 -22,34 -35,42')
    draw(GRASS,'-36,23 -19,19.08 4,17.74 59.8,19.4 | 59.8,16.6 32,12 17,8 3,5 -17,7.41 -26,11')
    # Pouhon. The back edge of the trap follows the tyre wall. The inside
    # opens to almost twenty metres of tarmac before it comes back in.
    strip('R',PAVED,'3801,0,10 3834,0,15 3904,0,16 4000,0,20 4027,0,21.5 4091,0,17 4180,0,14 4291,0,14 4380,0,16 4418,0,10')
    strip('R',GRAVEL,'3801,2,9 3820,3.64,16.3 3839,8.27,31 3853,12.35,38 3868,14.4,36 3895,13.1,32 3952,14.73,39.5 3970,14.86,40.5 3997,17.98,47 4021,19.95,49.4 4045,19.19,50 4072,14.92,39.7 4110,12,32 4140,11.83,24.8 4240,12.02,23 4290,12.35,23 4350,15.13,19.8 4368,15.78,17')
    strip('R',GREEN,'3795,.14,1.44 3875,.15,1.47 3892,.51,2.23 4044,.51,2.23 4067,.1,1.4 4119,.15,1.45 4140,.46,2.32 4245,.46,2.32 4266,.13,1.44')

    # Fagnes. Keep the two grass triangles and the narrow opening in the
    # wall on the first left verge. No gravel across the access road.
    strip('L',GRAVEL,'4457,1.66,5.4 4483,1.8,9.14 4501,1.7,18.34 4520,1.6,27.32 4540,1.53,36 4552,1.53,33.4 4577,1.36,24 4602,1.38,23')
    strip('L',GRASS,'4602,.83,22.62 4640,.71,24.9 4703,.21,22 4755,.2,6.12 4899,.89,4.24 4930,.27,7')
    strip('R',GRASS,'4456,0,5 4480,.4,7 4589,.1,7.94')
    strip('R',GRAVEL,'4590,.23,8 4626,.21,15.93 4641,.2,18.49 4669,.23,17.17 4691,.21,16.62 4712,.28,12.7 4730,.9,10 4751,.87,9.4 4781,.83,8.35 4799,.9,6.12')

    plan.flush('L',GRAVEL,4457,4602,2.7)
    plan.flush('R',GRAVEL,4590,4799,2.1)

    # Campus and Paul Frère. On the climb the trap recedes sharply behind
    # the paved apron at the access gate, and ends square to the road.
    strip('L',GRAVEL,'4930,.19,7.2 4948,.15,18 4970,.13,21.7 5005,1.54,18.64 5118,1.56,18 5144,.1,21.9 5162,.2,28.6 5197,.37,32 5235,1.11,30 5289,1.1,25.1 5329,1.11,28')
    strip('L',PAVED,'5314,0,29 5330,0,13.44 5632,0,14 5704,0,10 5762,0,5')
    strip('L',GRAVEL,'5314,1.19,26 5328,1.34,22.5 5336,10.95,23.1 5465,11.26,24.6 5652,11.54,24 5674,10.64,22.2 5707,7.64,18.3 5740,4.2,11.42 5763,2.41,7.87')
    plan.flush('L',GRAVEL,4930,5326,2.3)
    strip('L',GREEN,'5324,1,2.1 5488,.9,2.21 5678,.91,2.07 5699,.13,1.41 5820,.1,1.48')
    strip('R',GRASS,'4820,.15,5 5051,.67,5.12 5091,.67,5.8')
    strip('L',GRASS,'5763,1,8 5783,.91,6.6 6116,.1,7 6422,.2,6 6550,.34,5.5 6620,.51,11 6661,.59,11')

    # Blanchimont. The pale shelf outside the first narrowing is behind
    # the rail, then the two align as the bed comes into view.
    strip('R',PAVED,'5768,0,4 5866,0,9 6043,0,10.12 6262,0,10.31 6428,0,9.67 6465,0,10')
    strip('R',GRAVEL,'5870,9,9 5891,9.05,15.13 5921,9.18,19.53 5947,8.92,20.6 6048,8.18,18.22 6145,8.22,20 6177,8.5,21 6222,8.51,28 6248,8.11,31 6295,7.73,27.5 6390,7.64,20.43 6434,7.6,20.48 6466,7.44,21.33')
    strip('R',GREEN,'5769,.09,1.43 6033,.09,1.46 6228,.11,1.39 6251,.7,2.4 6320,.73,2.45 6348,.12,1.44 6466,.14,1.48')
    strip('R',GRASS,'6466,.71,20 6560,.17,24 6648,.1,34 6710,.12,31')
    # Two survey years agree here. The paved escape ends two metres
    # earlier than the high side of the stones. The strip behind the
    # kerb remains turf even where the spring image shows bare soil.
    draw = plan.patch(763520.425,626587.849,-.328459,.944518)
    draw(GRASS,'-2.13,-5.67 -2.08,-10.5 -1.92,-12.47 | -1.32,-13.12 -.91,-16.8 -.63,-20.57 -.11,-24.84 | 5,-24.9 | 5,-5.57')

    # The Bus Stop. Behind the left-hand exit there is a single small
    # trapezoidal bed and a clear paved strip under the main grandstand.
    draw = plan.patch(763450.181,627040.708,-.515845,.856682)
    draw(GRASS,'-272,63 | -219,84 | -179,64 | -193,30 | -209,0')
    draw(PAVED,'-243,110 | -241,118 | -87,25 | -87,6 | -34,2 | -76,-30 | -202,-25 | -206,11 | -180,48 | -192,82')
    draw(GRAVEL,'-136.1,12.13 | -122.72,44.64 | -94.4,27.54 | -94.4,12.13')
    # The turquoise strip meets the back of the T18 kerb, then stops
    # at the same saw cut. Grass meets the white line beyond it.
    draw(GRASS,'-206,70 | -197,62 | -176,52.5 | -169,51 | -197,17 | -205,34')
    draw(GREEN,'-215,82 | -183.4,67.65 -176.91,63.27 -174.83,59.83 -174.27,56.44 -174.86,53.28 -176.44,50.18')
