"""Survey kerb runs, widths and heights along each independent road edge.

Use the repeating pattern, not a string of thresholded pixels. Width and
profile are design parameters fitted over a whole run. A changing viewing
angle, tree shadow or dirt between two blocks cannot change the road width.
"""
import sys
import numpy as np
from scipy.ndimage import gaussian_filter1d as gaussian
from alignment import speed
from sources import SURVEY
from barrier_fit import runs
from route import length
from pavement import sample
from straights import ease


def blur(x,sigma):
    return gaussian(x,sigma,axis=0,mode='wrap')


def spectrum(name,side,edge,rgb=None):
    if rgb is None:
        rgb = np.load(SURVEY/f'{name}-{side}-verge.npz')['rgb'][:,9:20,:]
    r,g,b = rgb.astype('f').transpose(2,0,1)
    if name=='sarthe':
        # Blue and yellow alternate on the permanent course.
        pigment = (b-r)*170/(r+g+b+16)
        periods = [3,3.5,4,4.5,5,5.5,6,7,8]
    else:
        pigment = (r-g)*240/(r+g+b+23)
        periods = [3.3,3.6,4,4.5,5,5.5,6] if name=='spa' else [2.9,3.23,3.64,4.,4.45,4.9,5.5,6.07,6.6]
    # Correlate with a bank of stripe periods measured around this edge.
    # The inside of a hairpin has appreciably less length than the outside.
    s = np.r_[0,np.cumsum(length(edge)[:-1])]
    v = np.clip(pigment-blur(pigment,4.0),-29.,29.)
    levels = []
    for period in periods:
        phase = np.exp(-2j*np.pi/period*s).astype('complex64')
        levels.append(2*abs(blur(v*phase[:,None],4.25)))
    amplitude = np.max(levels,axis=0)
    rms = np.sqrt(blur(v*v,4.25))
    # Reject long solid paint, sun/shadow transitions and red gravel.
    coherence = (amplitude/(rms+.7)).clip(0,1.35)
    signal = amplitude*coherence
    return signal


def detect(name,side,edge):
    a = spectrum(name,side,edge)
    if name=='spa':
        from orthophoto import sample
        sign = 1 if side=='L' else -1
        v = np.load(SURVEY/f'{name}-stations.npz')
        q = edge[:,None,:]+v['N'][:,None,:]*sign*(.25*np.arange(1,12))[None,:,None]
        a = np.maximum(a,.82*spectrum(name,side,edge,sample('spw24',q,missing=True)))
    s = a[:,0:4].mean(1)*.48+a[:,0:4].max(1)*.52
    th = {'spa':3.15,'sarthe':5.1}.get(name,2.55)
    result = []
    for lo,hi in runs(s>th,10):
        if hi-lo<10 or (s[lo:hi]>th*1.48).sum()<5:
            continue
        # Find where the dominant coherent band ends. Intensity within
        # a red block varies with paint wear, shadow and the aerial exposure.
        q = np.median(a[lo:hi+1],axis=0)
        level = q[:4].max()*.44
        if q[:3].max() < th*.7:
            continue
        k = np.argmax(np.r_[q[1:]<level,True])+1
        frac = np.clip((q[k-1]-level)/max(q[k-1]-q[min(k,len(q)-1)],.1),0.,1.)
        width = .25*(k+frac)-.1
        # Clip to the observed widths of regular blocks. Additional painted
        # or asphalt strips outside them belong to the escape area.
        width = np.clip(np.round(width*10)*.1,.55,2.10 if name=='spa' else 1.55)
        result.append((lo,hi,round(float(width),2)))
    return result


def excess(name,side):
    # Compare the outer part of the kerb with the local pavement plane.
    # Work with the raw returns here. A half-metre terrain grid softens the step.
    h = np.load(SURVEY/f'{name}-hits.npy',mmap_mode='r')
    v = np.load(SURVEY/f'{name}-stations.npz')
    w = v['edges']
    sign = 1 if side=='L' else -1
    H = np.load(SURVEY/f'{name}-heights.npz')['H'][:,::sign]
    slope = (H[:,-1]-H[:,-3])*6/w.sum(1)
    sets = []
    for j in range(0,len(h),750000):
        b = h[j:j+750000]
        k = (b[:,1]*sign>2)&(b[:,5]==0)
        s = b[k,0].astype(float)
        d = b[k,1]*sign-sample(w[:,int(side=='R')],s)
        dz = b[k,2]-sample(H[:,-1],s)-sample(slope,s)*d
        keep = (d>=0)&(d<2.6)&(abs(dz)<.31)
        sets.append(np.column_stack([s[keep],d[keep],dz[keep]]))
    return np.vstack(sets).T


def measurements(name,side):
    v = np.load(SURVEY/f'{name}-stations.npz')
    sections = detect(name,side,v[side])
    s,d,dz = excess(name,side)
    out = []
    for lo,hi,width in sections:
        i,j = np.searchsorted(s,[lo+1,hi])
        test = (d[i:j]>.49*width)&(d[i:j]<width+.08)
        h = np.median(dz[i:j][test]) if test.sum()>1 else 0.
        out.append((lo,hi,width,round(float(h),3)))
    return out


def profile_notes(name,side,raw):
    # Continuations visible across shade, openings through patterned
    # surfaces and flush paint. Bounds in metres from the timing stripe.
    survey = {
        ('spa','L'): [(385,594,1.48,.055),(1040,1084,1.67,.052),
                      (1137,1320,1.77,.048),(4992,5120,1.34,.05)],
        ('spa','R'): [(1620,1640,0,0),(3579,3615,0,0),
                      (1089,1235,1.4,.042),(2379,2466,.98,.068),(4451,4587,.98,.052),
                      (6733,6762,1.32,.062),(6826,6914,1.46,.048)],
        # IGN 20 cm. Thin, faded alternating sections (notably on the
        # D338) are still legible in the along-edge colour profiles.
        # Exit of Mulsanne Corner: low blocks against the gravel, visible
        # on Ferrari #51 at 25:33. IGN profile rises 3–4 cm at the rear.
        ('sarthe','L'): [(7764,7816,1.13,.036),(13400,13423,1.20,.024),
                      (1448,1524,1.07,.042),(1649,1704,1.36,.037),
                      (1786,1898,.83,.032),(1938,2033,1.05,.036),
                      (4074,4154,.98,.035),(5993,6049,1.02,.049),
                      (6170,6244,1.04,.036),(10099,10135,.86,.036),
                      (10181,10223,1.03,.028),(11744,11814,1.18,.086),
                      (11974,12021,.93,.061),(12384,12466,1.14,.032),
                      (13173,13193,1.11,.035),(13237,13273,1.15,.042),
                      (13439,13545,1.36,.045)],
        ('sarthe','R'): [(526,832,1.22,.028),(851,918,1.27,.039),
                      (1195,1263,1.18,.027),(1551,1597,1.16,.041),
                      (1892,1936,1.18,.054),(4039,4071,.96,.047),
                      (4204,4274,1.1,.031),(6053,6129,1.14,.062),
                      (7600,7744,1.21,.064),(9632,9668,.98,.048),
                      (9762,9785,1.21,.042),(9863,9906,1.27,.034),
                      (10145,10173,1.05,.067),(11519,11590,1.22,.038),
                      (11824,11930,1.38,.045),(12090,12282,1.09,.054),
                      (12485,12535,.93,.045),(12662,12691,1.01,.042),
                      (13180,13241,.96,.037),(13367,13395,0,0),
                      (13413,13455,1.28,.064)],
        ('nordschleife','L'): [(11185,11205,0,0),(14499,14600,2.01,.078),
                      (3547,3750,.85,.044),(3980,4052,.87,.051)],
        ('nordschleife','R'): [(269,329,.91,.108),(1243,1297,.86,.057),
                      (1362,1407,.79,.052),(8889,9054,.66,.063),(11274,11344,.83,.088)],
        ('nurburgring24h','L'): [(2046,2090,0,0),(2286,2577,1.12,.065),
                      (2884,2923,1.29,.065),(3112,3255,1.12,.062),
                      (3980,3996,0,0),(4013,4047,1.11,.046),
                      (4119,4157,.98,.045),(4171,4420,.90,.090)],
        ('nurburgring24h','R'): [(2457,2520,1.12,.076),(2906,3008,1.17,.052),
                      (4043,4140,1.29,.055),(615,651,.94,.071),(800,845,.95,.045),(4252,4268,0,0),
                      (25138,25236,.92,.024),(25257,25309,.7,.012)],
    }
    data = []
    for a,b,width,h in raw:
        if name=='spa':
            # The DTM filters out many raised blocks. Use a low-profile
            # section where their crossfall is unresolved.
            height = .055
        elif name=='sarthe':
            height = np.clip(round(h*120)*.01,.03,.11)
        else:
            height = np.clip(round(h*118)*.01,.035,.135)
            # Newer, flatter kerbs at Hatzenbach, the Fuchsroehre exit,
            # Adenauer Forst and the post-Karussell apron. Heights are
            # modelled, not 2026 laser measurements.
            if name=='nordschleife':
                if any(x<(a+b)/2<y for x,y in [(780,1430),(4630,5375),(12140,12330)]):
                    height = min(height,.062)
        data.append((a,b,width,height))
    for a,b,width,h in survey.get((name,side),[]):
        data = [r for r in data if r[1]<a or r[0]>b]
        if width:
            data.append((a,b,width,h))
    return sorted(data)


# Offset of the in-situ concrete bowls from the left-hand edge,
# measured from reflectance and visible seams. Fade the slab into
# the already banked surface without changing the laser profile.
BOWLS = [
    [(12009,.04,2.79),(12016,.18,3.34),(12028,1.0,3.92),
     (12126,.96,3.90),(12143,.78,3.75),(12155,.31,3.42),(12162,.03,3.01)],
    [(16971,1.19,4.12),(16985,1.44,4.90),(16996,2.11,5.49),
     (17005,2.03,5.42),(17016,1.56,5.09),(17028,1.42,4.68),(17035,1.33,4.41)],
]


# Transverse joints read along the banked surface in the rectified
# DOP20 strips, in Nordschleife stations. Interpolate the short section
# in tree shadow. The second Karussell has two narrower rows and its
# outer row stops three panels early.
JOINTS = [
    [12008.5,12012.9,12016.5,12020.4,12024.8,12028.9,12032.9,
     12036.2,12040.2,12044.2,12048.7,12053.1,12056.8,12061.4,
     12065.2,12069.0,12073.3,12076.9,12081.4,12086.2,12090.1,
     12094.8,12099.4,12102.9,12106.8,12110.5,12115.4,12119.6,
     12123.6,12127.6,12131.6,12135.5,12139.5,12143.4,12148.,
     12152.7,12156.5,12160.9],
    [16971.4,16975.2,16978.2,16981.6,16985.2,16988.6,16992.1,
     16995.6,16999.,17002.6,17006.,17009.5,17012.5,17016.4,
     17019.3,17022.7,17026.,17029.6,17032.5,17035.1],
]


def slabs(s):
    data = np.zeros((len(s),6))
    for k,points in enumerate(BOWLS):
        t,lo,hi = np.array(points).T
        joints = JOINTS[k]
        dist = np.minimum(s-joints[0],joints[-1]-s)
        i = dist>=-3.
        v = s[i]
        left,right = np.interp(v,t,lo),np.interp(v,t,hi)
        phase = np.interp(v,joints,np.arange(len(joints)))
        middle = (left+right)*.5 if k else 0.
        outer_end = (joints[-4]-v).clip(-5,5) if k else 5.
        data[i] = np.column_stack([left,right,phase,dist[i].clip(-5,5),
                                   np.broadcast_to(middle,v.shape),np.broadcast_to(outer_end,v.shape)])
    return data


def design(name,side,sections,n):
    k = np.arange(n)
    w,y,phase = np.zeros((3,n))
    edge = np.load(SURVEY/f'{name}-stations.npz')[side]
    arc = np.r_[0,np.cumsum(length(edge)[:-1])]
    for lo,hi,width,height in sections:
        r = slice(lo,hi+1)
        start = 7. if name=='spa' and side=='R' and lo==6826 else 3.1
        fade = ease((k[r]-lo)/start)*ease((hi-k[r])/3.1)
        # Metres per pair of blocks. Make the pattern follow each kerb's
        # own physical arc, including the inside and outside of hairpins.
        if name=='spa':
            period = 4.8
        elif name=='nurburgring24h' and lo<4200:
            period = 6. if 1300<lo<3700 else 4.9
        else:
            period = 3.65 if name!='sarthe' else 4.
        if name=='sarthe' and lo<1132:
            # Flush blocks and paint around Dunlop (ACO kerb notes).
            height = min(height,.012)
        if name=='nordschleife' and side=='R' and lo<20620<hi:
            # The T13 entry kerb shelves into a flush tongue before
            # the two lanes divide. The last blocks carry flat paint.
            height = height*ease((20633-k[r])/11.)
        # The last blocks are flush with the paving. Their width stays
        # full right up to the saw cut; tapering it leaves a pointed
        # wedge when seen along the paint at driver height.
        w[r] = width
        y[r] = height*fade
        if name=='spa' and side=='L' and lo<6780<hi:
            # A continuous colour pattern joins the outer kerb of T18
            # to the inner T19 kerb. The latter has a gentler lead-in
            # in 2026 (FIA Competition Notes 30).
            y[r] *= 1-.78*ease((k[r]-6771)/9.)*(1-ease((k[r]-6782)/15.))
        phase[r] = (arc[r]-arc[lo])/period
    return w,y,phase


def common(name,info):
    if name=='nordschleife':
        info['bowl'] = slabs(np.arange(len(info['L'])))
    elif name=='nurburgring24h':
        # Same piece of concrete, same physical endpoints, even at sub-
        # station offsets. Match the two surfaces by geographic positions.
        from alignment import Curve
        a = np.load(SURVEY/f'{name}-stations.npz')
        base = np.load(SURVEY/'nordschleife-stations.npz')
        details = np.load(SURVEY/'nordschleife-kerbs.npz')
        q = Curve(base['path'])
        s = np.arange(4416,24955)
        u,p = q.nearest(a['path'][s])
        station = np.interp(u,q.s,np.arange(len(q.s)))
        if np.max(speed(p-a['path'][s]))>.35:
            raise ValueError('inconsistent Nordschleife registration')
        info['bowl'] = np.zeros((len(info['L']),6))
        info['bowl'][s] = slabs(station)
        for key in ['L','R','heightL','heightR','phaseL','phaseR']:
            v = details[key]
            if 'phase' in key:
                # Avoid interpolation across discontinuities on exit.
                info[key][s] = v[station.astype(int)]+(station%1)*np.maximum(0.,sample(np.roll(v,-1)-v,station.astype(int)))
            else:
                info[key][s] = sample(v,station)


def kerbs(name):
    save = {}
    n = len(np.load(SURVEY/f'{name}-stations.npz')['path'])
    for side in 'LR':
        raw = measurements(name,side)
        print(name,side,len(raw),sum(b-a for a,b,w,h in raw),'m',flush=True)
        print(' '.join(f'{a}-{b}/{w:.1f}/{round(h*100)}' for a,b,w,h in raw),flush=True)
        w,y,phase = design(name,side,profile_notes(name,side,raw),n)
        save[side] = w
        save['height'+side] = y
        save['phase'+side] = phase
        save['runs'+side] = np.array(raw)
    common(name,save)
    np.savez(SURVEY/f'{name}-kerbs.npz',**save)


if __name__=='__main__':
    for name in sys.argv[1:]:
        kerbs(name)
