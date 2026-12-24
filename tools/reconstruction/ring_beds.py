"""Nürburgring. DOP20 and RLP LiDAR.

The through-road edges in the forest are the same geographic features in
both configurations. The two timing origins and the number of one-metre
samples along a lap differ. Always use the standalone survey in this part.
"""
from functools import partial
from mesh import load
from ground_cover import GRASS, PAVED, GRAVEL, GREEN
from pit_controls import GP_AXES, NS_AXES


def forest(plan):
    base = load('nordschleife','stations')
    strip = partial(plan.strip,track=base)
    # Immediately beyond the kerbs, trees and the Armco cast very dark
    # shadows. The road does not continue under those shadows. Narrow sod
    # all the way to and just behind the guard rail, except marked gates.
    # Longer transients such as the field at Metzgesfeld have different
    # setback profiles on the two sides.
    strip('L',GRASS,'193,.2,9 264,.31,19 410,.2,6 1201,.17,6 1335,.21,18 1530,.17,8 2000,.17,7 2616,.22,10 2846,.18,13 3030,.17,7 3500,.21,10 3652,.19,13 3905,.34,15 4120,.17,5')
    strip('R',GRASS,'216,.16,6 1120,.2,11 1237,.32,16 1398,.21,8 1549,.23,11 1662,.19,7 2550,.14,7 3460,.2,5 3695,.21,7 3816,.2,14 3894,.27,17 3972,.19,12 4120,.19,6')
    strip('L',GRASS,'4120,.17,5 5010,.18,6 5122,.3,14 5217,.57,24 5300,.36,13 5350,.43,12 5480,.22,8 5766,.18,6 5824,.15,14 6071,.19,20 6215,.23,16 6283,.27,8 6847,.19,5 7755,.18,5 8195,.21,6')
    strip('R',GRASS,'4120,.19,6 5100,.17,6 5236,.19,3.6 5262,.33,8 5305,.4,29 5373,.4,32 5423,.24,8 5656,.17,5 6040,.21,8 6101,.23,15 6285,.19,12 6471,.19,6 7718,.26,6 7902,.32,10 8195,.21,6')
    for k in 'LR':
        strip(k,GRASS,'8195,.21,6 8655,.24,7 10080,.18,4 11180,.16,6 11716,.2,7 12027,.18,6 12125,.19,5 12283,.12,5 12771,.24,6 12942,.22,14 13188,.16,7 13676,.22,5 14005,.26,14 14206,.21,7')
    strip('L',GRASS,'14206,.21,7 14343,.26,9 14521,.34,10 14765,.21,8 15039,.17,14 15150,.16,6 15315,.09,4 15444,.29,16 15543,.2,17 15649,.23,6 16045,.24,10 16257,.22,12 16621,.21,6 17000,.18,12 17150,.22,6 17635,.17,6')
    strip('R',GRASS,'14206,.21,7 14519,.1,10 14772,.26,11 15191,.33,10 15590,.14,6 16100,.17,5 16620,.16,5 17120,.27,6 17635,.17,6')
    for k in 'LR':
        strip(k,GRASS,'17635,.17,6 18337,.26,5 19378,.19,5 19942,.27,5 20088,.18,12 20263,.21,14 20477,.21,6 20556,.16,12')
    strip('R',GRASS,'20556,.16,12 20587,.21,19 20620,.24,8 20646,.2,4')
    # The bowl is grass. The broad strip of concrete on its rim is
    # part of the race mesh, including the transverse banking.
    draw = plan.patch(356759.007,5581901.502,.686148,-.727462)
    draw(GRASS,'-27,62 | -29,30 | -18,8 | 6,8 | 23,19 | 26,53 | 13,60 | 10,39 2,30 -7,29 -17,43')
    # Access roads at Quiddelbacher Höhe, Breidscheid and the entrance
    # to the tourist lap on Döttinger Höhe, plus short service gates.
    for side,a,b,w in [('L',1919,1928,9),('R',2243,2291,7),
                       ('L',4297,4305,7),('L',5123,5129,11),('L',5794,5809,14),
                       ('R',6097,6110,12),('R',7871,7896,9),('R',8096,8110,7),
                       ('L',11283,11290,6),('R',14524,14535,7),('L',15339,15349,6),
                       ('R',19353,19481,5),('R',19744,19750,5),('L',20517,20539,10)]:
        strip(side,PAVED,f'{a},0,{w} {b},0,{w}')
    # No tarmac gutter along the narrow sod in front of the stones.
    plan.flush('L',GRASS,15355,15492,2.34,track=base)
    # Aremberg: the stones reach the outside kerb, with a grass fillet
    # widening into the downhill cut. The opposite verge is turf.
    strip('L',GRAVEL,'3862,1.4,5 3867,.87,10 3886,.4,12.2 3903,.31,14.8 3937,.21,14 3967,.5,11.6 3996,.92,12.32 4017,1.45,9.35 4026,2.02,7.14')
    plan.flush('L',GRAVEL,3876,4002,2.06,track=base)
    # Brünnchen two and Pflanzgarten. The interruptions on both aerial
    # views follow tree shadows. Retain the taper behind each exit kerb.
    strip('L',GRAVEL,'14500,1.12,3.71 14509,1.48,7.73 14532,1.29,8.84 14565,1.26,9.68 14587,1.49,7.8 14605,1.65,4.83')
    strip('L',GRAVEL,'15365,.93,4.72 15379,.67,7.14 15419,1.31,12.48 15450,1.7,11.22 15476,1.83,10.72 15480,3.26,9.51')


def t13(plan):
    draw = plan.patch(*NS_AXES)
    draw(PAVED,'-99,-123 | -58,23 | 85,18 | 192,-14 | 184,-35 | -18,-19')
    draw(GRASS,'-5,5.3 | -5,22 | 54,19 | 52,4.57')
    draw(GRASS,'85,4.08 123,.28 150,-3.73 189,-8.9 | 206,24 | 82,22')
    plan.strip('L',GRASS,'20556,.16,12 20655,.18,6 20733,.34,6')
    plan.strip('R',GRASS,'20646,.2,4 20670,.14,5 20692,.2,6')
    plan.strip('L',GRASS,'169,.19,3.7 194,.22,3.9')


def home(plan):
    # The last GP hairpin between the two Nordschleife approaches.
    # Two cusps of gravel meet the paved roads at the forks. The grass
    # strip follows the pit entry almost to the start of the splitter.
    draw = plan.patch(*GP_AXES)
    draw(PAVED,'-351,13 | -296,16 | -271,35 | -142,34 | -110,16 | 422,12 | 402,-27 | -192,-28 | -246,-4 | -341,2')
    draw(GRASS,'-265,-59 | -245,-37 | -209,-19 | -175,-17 | -175,-54 | -250,-88')
    draw(GRAVEL,'-306,-1.6 | -306,-85 | -292,-80.3 -280,-77.72 -269,-79.2 | -274,-68 -277.26,-55 -276.9,-44 -273,-28 -267.8,-18 -261,-9.88 | -276,-7.15 -293,-4.2')
    # The gantry and the roof shadow obscure the back of this bed.
    draw(GRAVEL,'-313,9.3 -296,8 -276,7 -251,7 -241,8.85 -228,9.2 -177,9.3 -121,8.78 | -121,19 -151,26.5 -189,28 -263,28 -280,26.5 | -298,13 | -313,12')
    plan.flush('L',GRAVEL,25043,25104,2.55)
    plan.strip('L',GRAVEL,'25104,-1,3.4 25112,1.84,3.4 25121,1.84,3.4 25123,.4,3.4 25219,.4,3.4')
    plan.strip('L',GREEN,'25149,1.35,1.46 25157,1.23,2.35 25192,1.29,2.5 25214,1.34,2.38 25220,1.45,1.61')
    draw(GRASS,'-121,8.6 | -121,17.2 | -40,16 | -40,8.7')
    draw(GRASS,'-256,-90 | -233,-67 | -175,-106 | -103,-117 | 110,-192 | 132,-253 | 59,-244 | -140,-150')
    draw(GRASS,'-183,-142 | -242,-107 | -287,-89 | -257,-165 | -71,-198 | -15,-216 | -16,-183')
    draw(GRAVEL,'-165,-122 -137,-125 -109,-124 -82,-121.4 -70,-123.6 -35,-136.4 9,-155 | 1,-160 -11,-159 -34,-151 -48,-153 -70,-166 -95,-168 -101,-167 | -133,-142 -156,-130')
    # The service road drops under the short straight. The upper face
    # of the approach is a grass bank, even in the shadow of the rail.
    plan.strip('L',GRASS,'24800,.4,6 24845,.28,6 24911,.17,9 24962,.17,13 25020,.2,12 25038,.2,6')
    plan.strip('R',GRASS,'24855,.31,8 24916,.17,8 24964,.2,4 24986,.17,3')
    plan.strip('L',GRASS,'430,.36,6 485,.24,7 529,.15,8 583,.2,8 614,.2,4.5')
    plan.strip('R',GRASS,'488,.2,3 590,.14,2.6 614,.19,2.2')


def arena(plan):
    # N24 takes the short connection at the arena. Wide asphalt escape
    # at the first apex, and the bed cut by the return across the top.
    draw = plan.patch(353453.295,5577583.155,-.140907,.990023)
    draw(PAVED,'-45,-123 | -82,12 | -87,68 | -98,96 | -16,66 | 33,13 | 14,-31 | -55,-66')
    draw(GRAVEL,'-96,14 | -84,43 -79,64 -58,61 -28,46 4,25 | 7,14 7.4,9 | 1,10 -26,15 -50,29 -68,30 -84,21 -84,9 | -63,-28')
    draw(GREEN,'-56,-26 -61,-15 -63,-7 -59,.2 -48,8 -32,12.8 -19,14 6,13.2 | 7,8.1 | -17,10 -31,9 -44,5 -52,-1 -56.3,-11 -53,-25')
    # DOP and return intensity both show grass inside the apex rail.
    # A dry shoulder continues to the access path on the other side
    # of the arena, with a hard apron right behind the white line.
    draw(GRASS,'-34.96,-24 -36,-14 -34.9,-12 -31,-10.6 -22,-13 -9,-18 4,-24 14,-29 21,-33.7 | 14,-37 | 8,-34 -6,-31 -14,-30 -20,-28 -25,-29 -24,-37 -18,-55 | -24,-54')
    draw(PAVED,'12,-5 | 31,7 43,0 55,-18 | 66,-34 | 49,-32 | 28,-15')
    draw(GRASS,'27,-16 38,-23 47,-30 55,-36 | 68,-33 | 61,-20 52,-7 41,2 34,6 29,8 26,6')
    draw(PAVED,'-15,62 | -7,47 | 25,18 | 71,11 | 71,42 | 49,45')
    draw(GRASS,'15,54 28,50 46,44.5 58,44.7 70,48 | 70,44 | 55,41 46,41.3 34,44.6 21,48.8 15,51.6')
    draw(GRASS,'-41,88 | -32,101 | 2,87 | -1,77')
    # Paved escape, service roads and the open centre of the closed
    # longer layout. Maintain one ground surface behind the tyre wall.
    draw(PAVED,'87,-101 113,-110 143,-111 181,-94 209,-62 224,-18 221,33 | 168,195 | 57,160 | 66,128 76,122 94,105 131,71 148,21 132,-36 90,-55')
    draw(PAVED,'43,47 56,43.2 77,50.3 89,72 95,113 112,121 | 90,6 | 20,16 | -4,50')
    draw(GRASS,'25,-13 47,-31 74,-55 92,-63.6 115,-67 137,-58 152,-44 160,-22 163,13 161,60 156,98 143,123 124,135 103,128 96,107 | 91.6,9.6 53,18 40,12 25,6')
    draw(GRASS,'-7,75 33,63 47,61 59,66 66,77 75,101 84,132 | 58,140 | 55,92 47,85 37,85')
    draw(PAVED,'23,12 | 52,6 75,2 90,0 | 101,52 107,112 112,121 119,120 124,89 129,78 | 127,36 119,6 111,-21 108,-39 100,-40 75,-22 54,1 44,6 31,6 | 23,8')
    draw(GRASS,'49,4 56,6 88,0 77,-12 70,-18 | 54,-3')
    draw(GRASS,'74,-20 | 92,-3 | 100,48 107,104 118,113 123,80 | 126,52 122,23 110,-14 107,-38 95,-37')
    draw(PAVED,'104,-18 125,-14 144,-12 163,-12 | 163,-16 140,-16 110,-21')
    draw(PAVED,'66,-18 | 70,-20 | 80,-60 | 76,-58')
    draw(PAVED,'126,84 | 145,120 | 151,117 | 130,78')
    plan.strip('L',GRASS,'782,.25,4 810,.16,5 895,.19,7 1026,.22,8 1109,.23,7 1157,.23,12 1207,.13,11 1277,.11,11')
    # Narrow band of gravel between the shortcut and the service rail.
    draw(GRAVEL,'-97,91.7 -79,85 -61,78.8 -47,74 -39.6,71 | -46,62.6 | -70,74 -89,82 -97,84')
    plan.strip('R',GRASS,'799,.35,5 857,.18,8 1011,.18,5 1053,.3,5 1068,.31,3')
    # Downhill left, right and service road through the two gravel
    # tongues. Shape the return around the inside of the Ford curve.
    draw = plan.patch(353319.82,5577136.258,.86353,-.504297)
    draw(GRASS,'-108,138 | -65,140 | -28,43 | 80,23 | 75,-44 | -68,-50 | -114,47')
    draw(GRAVEL,'-65,21 | -59,18 -42,7 -23,-3 | -36,-11 -47,-25 -56,-38 | -61,-12 -65,9')
    draw(GRAVEL,'-60,-53 | -50,-45 -36,-31 -21,-14 -3,-7 34,-6 65,-6 87,-10 | 77,-19 77,-31 84,-44 | 67,-43 48,-49 9,-61 -29,-65 -48,-63')
    draw(PAVED,'-20.5,-3.2 -32,-14 -42,-26 -54,-38 -65,-43 -75,-42 -84,-36 -92,-22 -102,-11 -112,-10 | -111,1 -99,-1 -90,-7 -83,-18 -75,-30 -68,-32 -57,-28 -45,-15 -30,-4 -18,-1')
    draw(GRASS,'101,-3 108,-14 114,-33 106,-53 | 75,-28 | 86,-8')
    plan.strip('L',GRASS,'1437,0,24 1488,0,23 1505,0,22 1522,0,21')
    draw(GRAVEL,'53,8 81,9 105,3 121,-13 127,-32 122,-55 99,-93 72,-134 56,-160 | 70,-162 93,-130 119,-99 138,-71 149,-43 148,-29 145,-11 131,6.8 107,19 84,21 71,18')
    plan.strip('L',GRASS,'1510,.14,18 1550,.13,22 1584,.2,21 1659,.29,18 1746,.16,19 1805,.13,17')
    plan.strip('R',GRASS,'1324,.12,7 1366,.2,14 1442,.26,13 1514,.16,12 1644,.23,17 1714,.12,12 1806,.32,13 1866,.27,16')
    plan.strip('R',PAVED,'1504,.12,15 1513,.23,15 1520,.33,3')
    plan.strip('L',GRASS,'1474,1.25,1.48 1482,.1,2.04 1498,0,2.3 1504,.08,2.86')
    plan.strip('L',GREEN,'1351,.98,1.86 1383,1.05,2.12 1457,1.07,2.21 1476,1.11,1.84')


def hairpin(plan):
    # Dunlop. The two escape roads cut the verge well before turn-in.
    plan.strip('L',GRASS,'1805,.13,17 1842,.15,15.9 1865,.18,16 1894,.11,14')
    plan.strip('L',PAVED,'1761,0,22 1781,0,22')
    plan.strip('R',PAVED,'1817,.21,21 1827,.21,15')
    draw = plan.patch(353086.295,5576804.702,-.611651,-.791128)
    draw(GRAVEL,'27,22 53,24.5 111,29 166,32.5 189,34.5 | 189,31 | 149,18 121,16 99,13 69,10.5 57,12.5 27,11')
    draw = plan.patch(352949.859,5576722.868,-.16582,.986156)
    draw(GRAVEL,'-111,-14 -80,-47 -40,-83 -15,-104 | -1,-96 | -23,-76 -40,-57 -46,-41 -43,-20 -29,-6 -13,3 2,5 20,.6 34,-11 57,-44 98,-107 | 118,-107 | 90,-58 60,-11 23,27 -8,42 -37,43 -62,33 -85,3 -109,-1')
    draw(GRAVEL,'-109,-12 -85,-6 -69,23 -40,37 -5,39 | -25,46 -62,45 -94,27')
    plan.flush('L',GRAVEL,1936,2131,2.47)
    plan.flush('R',GRAVEL,1894,2017,2.8)
    draw(GRASS,'-67,9 -50,27 -26,34 -9,30 | -27,26 -51,15')
    draw(GRAVEL,'-82,2 -65,35 -41,47 -8,41 | -27,51 -64,48 -93,32 -120,-3 -118,-19')
    draw(PAVED,'-55,-52 | -45,-39 | -39,-59')
    draw(GRAVEL,'-23,-65 | -34,-40 -28,-18 -5,-5 15,-8 31,-24 | 3,-44')
    draw(PAVED,'20,-44 28,-43 39,-39 | 46,-48 30,-49 24,-49')
    plan.strip('L',GRASS,'2090,.2,18 2167,.17,19 2216,.16,20 2266,.31,20')
    plan.strip('L',GRAVEL,'2055,.06,18 2112,.24,16 2135,.8,16.7 2154,4.56,16.9 2168,4.4,14.9 2178,4.05,5.6')
    plan.strip('R',GRASS,'1809,.2,13 1849,.16,15 1881,.25,15')
    plan.strip('L',PAVED,'2218,.17,22 2226,.21,22')
    plan.strip('R',GRASS,'2056,.18,7 2141,.2,9 2234,.16,9 2280,.21,9 2347,.18,21')


def schumacher(plan):
    # Grass and a paved slice precede the entry. On the right the bed
    # recedes towards the back of the barrier halfway through the S.
    draw = plan.patch(353183.675,5577043.408,-.263868,.964559)
    draw(PAVED,'-122,114 | -96,109 -68,83 -24,42 27,39 | 12,5 -12,4 -62,22 -108,65')
    draw(GRAVEL,'-101,103 -84,82 -54,47 -29,35 -3,30 16,12 | 15,6 2,7 -12,18 -45,24 -67,37 -88,60')
    draw(GRASS,'-118,114 -96,64 -62,24 -18,5 17,4 | -12,14 -43,22 -69,37.5 -91,75 -112,117')
    draw(PAVED,'15,5 | 25,32 | 45,32 | 59,2')
    draw(GRASS,'27,8 | 42,35 | 83,32 | 154,8 | 127,3 | 45,2')
    draw(GRAVEL,'-89,33.5 -69,16 -47,4 -7,-3.5 40,-5 71,-12 91,-24.5 119,-42 125,-54 | 96.5,-46.5 57.5,-34 34,-31 -11.5,-34.5 -44.5,-26 -61,-13.5 -76,-4.5')
    draw(GRAVEL,'108.5,-17 165,-15 184.5,-33.5 199.5,-58.5 204,-82.5 | 172,-62 136,-36')
    plan.flush('R',GRAVEL,2340,2408,2.5)
    plan.strip('R',GREEN,'2404,.03,.21 2411,.1,1.43 2451,.21,1.71 2467,.17,1.53')
    plan.strip('R',GRASS,'2469,.56,2 2495,.3,3 2506,.16,2.9')
    plan.strip('R',PAVED,'2508,.23,3.5 2525,.12,12 2544,.17,14 2566,.21,16')
    plan.strip('L',GRASS,'2628,.22,18 2663,.28,11 2669,.23,12')
    plan.strip('L',GRASS,'2700,.23,10 2830,.18,12 2887,.23,22 2918,.21,12 2948,.17,24 3044,.2,15 3096,.2,9')
    plan.strip('R',GRASS,'2524,.22,9 2572,.2,12 2646,.19,9 2668,.21,10')
    plan.strip('R',GRASS,'2714,.13,6 2828,.18,9 2864,.19,11 2880,.26,4')
    # Small service switchback at the far end of the short course.
    plan.strip('R',PAVED,'2666,.12,14 2688,.21,16 2706,.12,12 2714,.13,4')
    plan.strip('R',PAVED,'2882,.1,9 2917,.19,15 2950,.11,52 3011,.1,28 3044,.1,12')
    plan.strip('L',PAVED,'2856,.11,18 2863,.11,21')
    plan.strip('R',GRASS,'3047,.21,24 3110,.11,17 3157,.24,15 3211,.09,9 3254,.17,10 3314,.24,7 3414,.24,8')
    plan.strip('L',GRASS,'3096,.21,15 3211,.18,32 3345,.18,11 3415,.17,8 3465,.16,10')
    plan.strip('L',GRAVEL,'3082,.15,.6 3091,1.06,13.9 3108,.93,29 3126,.21,35 3156,.29,34 3184,.35,32.5 3227,.41,24.5 3258,.86,19 3288,1.64,8.1 3296,2.75,4.2')
    plan.flush('L',GRAVEL,3106,3258,2.85)
    plan.strip('L',GREEN,'3170,.83,1.45 3175,1.05,2.35 3243,.93,2.3 3252,.88,1.43')


def chicane(plan):
    plan.strip('L',GRASS,'3465,.16,10 3568,.21,11 3655,.13,16 3741,.25,10 3794,.15,36 3905,.14,21 3959,.27,18 3986,.16,6')
    plan.strip('R',GRASS,'3414,.24,8 3465,.25,7 3542,.2,36 3646,.15,37 3788,.21,26 3919,.12,17 3973,.3,13')
    plan.strip('R',PAVED,'3432,0,13 3440,.15,12')
    plan.strip('L',GRAVEL,'3536,1.06,2.07 3555,.97,6.2 3579,1.42,18.3 3597,1.43,31.5 3638,1.29,42.4 3683,1.86,38.6 3744,4.35,30.92 3774,6.24,26.3 3787,6.5,13.72')
    plan.strip('R',PAVED,'3810,.13,32 3817,.22,35')
    draw = plan.patch(353847.144,5578085.44,.971904,.235378)
    draw(GRASS,'-13,4 | -6,33 | 53,51 | 47,17 | 23,4')
    # The island has a green apron down the back of the slow route,
    # a grass point, then separate paved and green patches at the toe.
    draw(GREEN,'.6,5.8 .6,22 1.3,30 4.5,35.4 17,39.2 | 9,31 5,24 3,16 1.9,10 | 5.2,7 10,7.5 | 8,5.7')
    draw(PAVED,'4.6,7.5 10,8.4 17,11.3 23,15.8 | 24,13 | 14,7.3 5,5.9')
    draw(GREEN,'16,10.4 21,14.5 26,20.1 | 27,19.5 | 21,12 17,9')
    # The lower edge stops at the paved emergency lane, which goes
    # uphill alongside the bed. Do not extend gravel over that road.
    draw(GRASS,'-54,-9 | -50,-27 | 46,-25 | 135,23 | 135,50 | 72,49 | 37,25 | -23,-3')
    draw(PAVED,'-30,-16.3 30,-14.6 54,-13.5 78,-4 120,18 147,33 | 147,29 | 119,14 79,-8 55,-17 25,-18.6 -30,-19.6')
    draw(GRAVEL,'-36,-15.5 | -27.5,-5.57 | -7,-5.4 12,-4.1 26,1.6 34,10 42,24 50,34 62.3,41.3 | 73,41.1 90,39.7 108,39.8 132,39.4 143,38 | 116,20 88,4 70,-6 56,-12 41,-13.2 12,-14.4 -18,-15 -30,-15.4')
    plan.strip('L',GRASS,'4119,.27,27 4161,.15,33 4259,.16,27 4286,.18,13 4370,.18,7 4446,.16,10')
    plan.flush('R',GRAVEL,3984,4090,2.1)
    plan.strip('R',GRASS,'4320,.07,20 4372,.18,12 4458,.18,6')


def eifel(plan):
    forest(plan)
    if plan.site.name=='nordschleife':
        t13(plan)
    else:
        home(plan)
        arena(plan)
        hairpin(plan)
        schumacher(plan)
        chicane(plan)
