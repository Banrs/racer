"""RLP LiDAR and DOP20 barrier plan. Both configurations use the very
same runs through the forest. The bridge at Hohenrain, GP track and the
two distinct sets of pit walls have independent survey controls.
"""
import numpy as np
from scipy.ndimage import median_filter
from walls import Site, RAIL, TYRES, FENCE, CONCRETE, PITS
from pit_controls import plate, tribune, gp


def observed(s,side,start,end,kind=RAIL,stitch=False):
    """Denoise short laser dropouts along one exposed roadside.
    Explicit breaks at offset gates, including the backs of tyre stacks.
    """
    i = np.arange(start,end+1)
    w = s.w[side][i]
    good = s.w['q'+side][i]>.105
    w = np.interp(i,i[good],w[good])
    filt = median_filter(w,5,mode='nearest')
    # A kerb/welt alone may appear in the inside cell on steep ground.
    w = np.maximum(.30,np.clip(w,filt-.20,filt+.20))
    breaks = np.flatnonzero(np.abs(np.diff(filt))>1.65)+1
    for run in np.split(np.arange(len(i)),breaks):
        if len(run)<2:
            continue
        p = s.edge(side,i[run],w[run])
        tag = f'{side}{i[run[0]]}-{i[run[-1]]}'
        s.add(side,kind,p,2.35,tag)
        if stitch:
            s.connect()
            stitch = False


def forest(s):
    af = plate(352877.384,5581443.361,-.513762,.857933)
    # Steep tangent in the Adenauer Forst escape area. Normal rays on
    # the two arms of the esses see the *same* rail at different setbacks.
    # Quiddelbacher Höhe. Below the deck the ground returns belong
    # to the B257 cutting. Hold the observed bearings across the span.
    observed(s,'L',200,1911)
    s.offset('L',RAIL,'1911,.36 1918,.39 1925,.37 1932,.37')
    s.connect()
    observed(s,'L',1932,5200,stitch=True)
    s.xy('L',RAIL,af,'-55.73,46.29 -55.14,37.56 -52,30.42 -46,26.3 -30,21.59 -8,14.94 10,9.3 30,2.72 40,-4.08 44,-11.12 48.63,-25.1 52.13,-34.9')
    s.connect()
    observed(s,'L',5361,5791,stitch=True)
    s.offset('L',RAIL,'5811,8.67 5820,11.71 5836,12.87')
    observed(s,'L',5836,8004,stitch=True)
    # Under the bridge the only reliable returns are on either approach.
    s.offset('L',RAIL,'8004,3.3 8011,3.16 8027,3.06 8033,3.04')
    s.connect()
    observed(s,'L',8033,12067,stitch=True)
    observed(s,'L',12075,17867)
    s.offset('L',RAIL,'17867,4.04 17880,3.92 17900,3.68 17905,3.45')
    s.connect()
    observed(s,'L',17905,20501,stitch=True)
    observed(s,'L',20510,20630)
    observed(s,'R',200,2037)
    observed(s,'R',2044,5240)
    s.xy('R',RAIL,af,'-60.48,2.5 -51,-6.26 -39,-12.46 -26,-19.47 -11,-27.65 2,-36.3 14,-47.51 23.8,-60.51 32.7,-75.7 39.61,-87.8')
    s.connect()
    observed(s,'R',5410,7999,stitch=True)
    s.offset('R',RAIL,'7999,2.8 8011,2.79 8028,2.99 8034,3.05')
    s.connect()
    observed(s,'R',8034,17868,stitch=True)
    s.offset('R',RAIL,'17868,4.15 17887,4.09 17901,3.64')
    s.connect()
    observed(s,'R',17901,20649,stitch=True)


def north(s):
    observed(s,'L',20630,20712)
    s.xy('L',RAIL,tribune,'-50.94,-39.9 -47.1,-21.03 -43.91,-10.26 -42.17,-3.3 -38.53,9.2 -32,16.86 -24.19,20.06 -10,22.59 10.1,21.69')
    s.connect()
    s.xy('L',RAIL,tribune,'10.1,21.69 34,19.74 60,17.42 79.3,16.71 90.05,10.61 100,4.02 114,.12 140,-5.97 155,-10.6 185,-20.61 198.66,-24.18')
    s.connect()
    # Low Armco along the entry separates the race route from T13.
    s.offset('R',RAIL,'20652,.29 20680,.32 20738,.36 20769,.39 20802,.36 20918,.39 20928,.5')
    s.pit('t13','R',RAIL,'41,2.50 70,2.48 122,2.38 135,2.53 141,3.82 146,4.71')
    s.xy('R',FENCE,tribune,'-21.5,-15.5 -13,-17.26 3,-20.26 21,-22.98 51,-26.34 95,-29.75 108,-29.72 133,-29.57 147,-28.93')
    s.connect()
    s.xy('R',RAIL,tribune,'147,-28.93 157,-28.61 166,-29.7 181.6,-34.34 194.1,-39.29')
    s.connect()


def stadium(s):
    s.xy('L',RAIL,gp,'-444.8,57.24 -438.72,49.83 -426.47,39.59 -419.2,34.83 -409.21,30.99 -390.33,26.18 -357,20.08 -335,16.53 -309.2,14.4 -297,14.02')
    s.xy('L',TYRES,gp,'-297,14.02 -292.8,16.5 -287,21.2 -279.14,27.4')
    s.connect()
    s.xy('L',CONCRETE,gp,'-277.7,29.88 -252,29.83 -198,29.95 -176,29.96 -157,28.83 -142,25.76 -123,21.89')
    s.xy('L',FENCE,gp,'-118,24.11 -65,15.63 -45,13.21 80,13.25 394,13.22 432,13.42 459,13.73 471.89,13.97')
    # Overlapping ends at the access between the two buildings.
    s.xy('L',TYRES,gp,'476,16.94 489.12,16.02 500,15.41 516.56,14.22')
    # Open right-hand split at Post 207. The temporary barrier in
    # the DOP runs across the link when only the GP course is in use.
    s.offset('R',RAIL,'24914,.36 24947,.38 24983,.43 25043,.44')
    s.xy('R',PITS,gp,'-213,-8.95 -113,-8.95 -76,-8.97 -32,-8.96 54,-8.97 288,-8.94 322,-8.94')
    s.xy('L',CONCRETE,gp,'-5,-11.14 36,-11.14 263,-11 306,-10.91 322,-10.71')
    s.xy('R',RAIL,gp,'-201,-16.72 -136,-16.88 -118,-16.77 -94,-17 -85,-18.02 -70,-19.03 -44,-19.21 -31,-18.28')
    s.xy('R',FENCE,gp,'-30,-18.26 -12,-17.09 -1,-18.53 13,-23.43 25,-26.03')
    s.connect()
    s.xy('R',CONCRETE,gp,'25,-26.03 274,-25.91','garage')
    s.xy('R',FENCE,gp,'274,-25.91 285,-24.57 305,-19.45 324,-18.08 359,-16.13 407,-13.45 464,-10.21 479,-10.23 499,-11.87 516,-15')


def link(s):
    # The RLP flight shows a removable gate across the *live track*
    # between the Mercedes arena and T13. The two 24h walls turn away.
    s.xy('R',TYRES,gp,'-80.7,-113.04 -130.2,-112.37 -167.21,-111.31')
    s.xy('R',RAIL,gp,'-171.76,-105.91 -206.91,-81.15 -226.37,-67.23 -233.93,-59.96 -239.7,-49.6 -240.88,-35.4 -238.4,-26.9 -233.1,-21.22')
    s.xy('R',TYRES,gp,'-309.14,-4.39 -307.48,-25.53 -306.24,-55.92 -306,-74.14 -306.74,-81.07')
    s.offset('R',RAIL,'4321,4.39 4342,4.91 4354,1.52 4374,.56 4384,.36 4416,.32 4420,.43')
    s.offset('R',RAIL,'4420,3.43 4435,3.68 4451,3.55 4461,3.24')
    s.xy('L',TYRES,gp,'-174.6,-194.91 -208.21,-185.22 -229.44,-178.66 -235.72,-172.11 -247.62,-148.62 -259.1,-125.6 -266.61,-117.8 -293.01,-96.38')
    s.xy('L',RAIL,gp,'-302.8,-101.7 -310.9,-108.14 -315.03,-118.12 -318.61,-133.28 -320,-155.54 -323,-184.91 -327.18,-205.18 -330.57,-221.7')



def arena(s):
    short = plate(353458.165,5577550.561,-.300164,.953887)
    # 24-hour route takes the shortcut between T1 and the first left.
    # Race-day protection must leave this gate and the fork beyond open.
    s.xy('L',TYRES,short,'-6,-129 -26,-85 -44,-45 -59,-10 -65.66,11.43')
    # Turn the temporary tyre stack back around its nose before the
    # fence starts. A sharp switchback exposes the backs of the stacks.
    s.xy('L',TYRES,short,'-69.1,15.73 -59.11,30.11 -54,39.64 -50,52.32 -47,64 -45,70 -38,74.66 -31,74.51 -22,71.31 -11.11,63.3 -2.5,59.6 1.3,59.08 4.1,59.09 5.39,59.6 5.96,60.48 5.81,61.55 5,62.63 2.6,64.12')
    s.xy('L',FENCE,short,'2.6,64.12 -2.89,67.66 -20.7,80.52 -47.31,94.71')
    s.xy('L',FENCE,short,'-51.49,93.7 -55,99.5 -67.13,108.04 -113.88,135.68')
    s.xy('R',RAIL,short,'23.97,-118.21 16,-91.7 7.5,-56.58 2.06,-32.3 2.06,-22.07 7.42,-19.76 16.17,-23.03 31.1,-33.11')
    s.xy('R',TYRES,short,'75.77,-45.11 67.91,-28.69 65,-13.23 66.73,-3.17 72.42,2.25 89.95,6.48')
    s.xy('R',TYRES,short,'93.9,9.22 106.67,26.4 108.43,39.51 102.11,49.18 94.31,52.02 84.78,51.52 79.93,51.3 70.54,55.58 42.19,68.64')
    s.xy('R',TYRES,short,'45.9,78.61 28,90.05 9.16,103.09 -11.19,118.04 -26,125.48 -31.94,127.59')
    s.xy('R',TYRES,short,'-31.74,134 -57.2,135.71 -69.4,138 -91.06,150.51')

    # The rail on the service road behind the deck can also be seen
    # by the laser. Stay on the front line at the exit of the shortcut.
    s.offset('R',RAIL,'917,9.53 925,9.99 933,10.41 944,10.65 960,10.71 1007,10.9 1040,10.9')
    s.connect()
    s.offset('L',FENCE,'931,5.51 947,8.56 965,9.65 984,10.92 1041,10.64 1075,10.62')

    # The Armco around the service loop and the back of the escape
    # area can be seen across the short link. Separate marshal gates.
    loop = plate(353453.295,5577583.155,-.140907,.990023)
    s.xy('L',RAIL,loop,'75,-28 88,-38 99,-45 108,-44 113,-39 116,-26')
    s.xy('L',RAIL,loop,'112,-17 119,4 126,27 130,49 131,82')
    s.xy('L',RAIL,loop,'124,85 123.6,106 120.5,120 114,123 107,119 104,105 98,54 92,11')
    s.xy('R',TYRES,loop,'87,-101 107,-108 128,-109')
    s.xy('R',TYRES,loop,'129,-116 153,-110 176,-98 201,-75 216,-48 223,-19 220,30')
    s.xy('R',RAIL,loop,'226,30 208,80 189,133 171,181')


def mercedes(s):
    ford = plate(353286.347,5577183.81,.185795,-.982589)
    s.xy('L',RAIL,ford,'-69.32,46.42 -52,37.19 -36,32.19 -19.4,30.55 -4.91,31.91 13.2,37.4 27,47')
    s.xy('L',TYRES,ford,'31,48 50,60.23 61.13,72.05 92,104.53 118,127.59 135,135.12 151,135.49 168.3,129.33 185.13,114.82 196,96 201.84,75.08 203.14,63.21')
    s.xy('L',TYRES,ford,'208.55,58.27 218.2,9.61 229.62,-42.5 236.07,-60.76')
    observed(s,'L',1537,1810,TYRES,True)
    s.xy('R',RAIL,ford,'-99.44,26.81 -85.48,18.51 -80.68,15.61 -77.31,10.12 -77.71,.7')
    s.xy('R',TYRES,ford,'-77.8,-14.77 -66.56,-11.8 -56.53,-10.99 -47.32,-11.9')
    s.xy('R',RAIL,ford,'-47.86,-16.47 -27.02,-29.74 -5,-39.46 19.78,-47.95 39.29,-51.76')
    s.xy('R',TYRES,ford,'49.33,-55.49 62.83,-56.11 73.31,-51.97 90.01,-33.5 106.41,-9.71')
    s.xy('R',RAIL,ford,'111.43,-1.03 119,12.89 123.18,34.72 127,44.05 134.72,51.06 143.24,54.89')
    s.xy('R',RAIL,ford,'145.96,51.33 155.13,48.86 162.81,41.53 168.21,28.99 174.33,6.53 187.67,-43.13')
    observed(s,'R',1504,1810,RAIL,True)


def dunlop(s):
    bowl = plate(352966.534,5576696.556,-.824117,.56642)
    # The wall at the top of the gravel trap is outside the scan strips
    # through parts of the hairpin. Continue on the aerial control points.
    s.xy('L',FENCE,bowl,'-60,-117.13 -61.2,-41.76 -62.36,13.07 -62.9,57.14')
    s.xy('L',TYRES,bowl,'-66.84,79.53 -57,86.11 -41,89.55 -19,91.27 1.5,89.73 19,85.71 31.5,79.38 42.77,66.58 54,43.19 60.47,15.4 62.48,-17.27 60.68,-48.81 50.74,-96.54')
    observed(s,'L',2073,2700,FENCE)
    s.xy('R',RAIL,bowl,'-9.3,-117 -13.24,-95.73 -16.2,-77.43 -16.96,-62.14 -14.52,-55.48 -8.9,-52.16 -2.67,-49.8 6.83,-49.47 13.53,-51.51 17.83,-60.6 18.91,-69.61')
    s.xy('R',RAIL,bowl,'13.46,-73.83 13.19,-85.22 9.16,-111.42 6.39,-127.67')
    observed(s,'R',2105,2632,RAIL,True)
    s.offset('R',TYRES,'2632,8.92 2644,8.41 2657,8.4 2664,8.41')
    s.connect()
    observed(s,'R',2665,2700,RAIL)


def ess(s):
    # Two neighbouring straights under the same causeway. Use returns
    # before and after the obstruction to establish the four bearings.
    rise = plate(353279.342,5577434.898,.32888,.944372)
    drop = plate(353189.385,5577585.652,-.901865,.432019)
    s.xy('L',RAIL,rise,'-110,17.93 -87,19.54 -68,19.26 -50,16.62 -37,15.66 12,15.65')
    s.xy('L',RAIL,rise,'16.24,18.87 30.44,19.27 44.16,22.08 55.33,27.6 61.68,36.62 64,46.94 75.08,95.61 81.6,128')
    s.xy('L',TYRES,drop,'-2.11,26.13 14.71,21.7 26,19.12')
    s.xy('L',RAIL,drop,'27.12,22.46 52.6,20.61 82.56,17.56 103.12,11.22')
    s.xy('L',TYRES,drop,'115,17.64 124.56,2.88 133.72,-17.92 138.52,-42.87 134.7,-68.89 126,-97.72 112,-118.06')
    observed(s,'L',3210,3777,FENCE)
    s.xy('R',RAIL,rise,'-110,-16.08 -68,-15.74 44.71,-15.62')
    s.xy('R',RAIL,rise,'48,-20.54 96.52,-17.13 151.13,-13 182.23,-10.53')
    s.xy('R',TYRES,rise,'182.23,-10.53 176.3,14.61 167.01,36.62 151.5,72.27 145.54,94.1')
    s.connect()
    observed(s,'R',3000,3044,TYRES)
    s.xy('R',RAIL,drop,'14.47,-27.9 23.13,-29.64 32.57,-33.08 45,-41.22 58.71,-56.83')
    s.connect()
    s.xy('R',RAIL,drop,'55,-59.12 58.69,-87.29 56.7,-114.16 52.37,-136.51')
    observed(s,'R',3240,3823,RAIL)


def chicane(s):
    # Racing (faster) version of the chicane. The secondary lane belongs
    # to the tarmac apron, with the outer guardrail behind the entire fork.
    s.xy('L',RAIL,gp,'155.47,-319.44 105.13,-278.14 82.63,-260.23 54.11,-243.61 29.82,-232.54 6.48,-223.89')
    s.xy('L',TYRES,gp,'5,-229.17 -8,-222.98 -24.98,-216.59 -42.31,-212.73 -105.36,-206.28 -144.32,-201.6 -175.11,-196.01')
    s.xy('R',RAIL,gp,'157.56,-214.81 115.26,-199.18 55.51,-177.72 19.34,-164.36 -1.25,-153.54 -26.97,-141.5 -53.12,-130.42 -61.95,-125.63')
    s.xy('R',TYRES,gp,'-61.95,-125.63 -69.31,-118.14 -76.61,-113.5 -80.7,-113.04')
    s.connect()


def layout(s):
    if s.name=='nordschleife':
        forest(s)
        north(s)
    else:
        both = Site('nordschleife')
        forest(both)
        s.lines.extend(both.lines)
        stadium(s)
        link(s)
        arena(s)
        mercedes(s)
        dunlop(s)
        ess(s)
        chicane(s)
