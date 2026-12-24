"""Corner cues for the map, braking boards, lights and rubber deposition.

The numbers below identify bends on the NEW one-metre survey, not control
points of the road. Length, angle and radius all come from the change in
direction of its paired sections. Retain unnamed braking points where the
map groups several consecutive bends under one place name.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


SPA = [
    (393, 'La Source'), (1058, 'Eau Rouge'), (1141, 'Raidillon'),
    (1288, 'Raidillon crest'), (2421, 'Les Combes'), (2492, 'Les Combes'),
    (2653, 'Malmedy'), (3049, 'Bruxelles'), (3313, 'Speaker’s Corner'),
    (3890, 'Pouhon'), (3985, 'Double Gauche'), (4536, 'Fagnes'),
    (4669, 'Fagnes'), (4959, 'Campus'), (5132, 'Courbe Paul Frère'),
    (5965, 'Blanchimont'), (6168, 'Blanchimont'),
    (6749, 'Bus Stop'), (6807, 'Bus Stop'),
]

SARTHE = [
    (620, 'Courbe Dunlop'), (842, 'Chicane Dunlop', 'passerelle_chicane1'),
    (904, 'Chicane Dunlop', 'passerelle_chicane2'), (1099, 'Descente du Dunlop'),
    (1236, 'La Chapelle'), (1443, 'Esses de la Forêt', 'esses1'),
    (1607, 'Esses de la Forêt'), (1914, 'Tertre Rouge', 'tertre_rouge1'),
    (4046, 'Chicane Daytona', 'premiere_chicane1'),
    (4103, 'Chicane Daytona', 'premiere_chicane2'),
    (4243, 'Chicane Daytona', 'premiere_chicane3'),
    (6002, 'Chicane Michelin', 'deuxieme_chicane1'),
    (6077, 'Chicane Michelin', 'deuxieme_chicane2'),
    (6235, 'Chicane Michelin', 'deuxieme_chicane3'),
    (7602, 'Courbe de Mulsanne'), (7734, 'Virage de Mulsanne', 'mulsanne'),
    (9667, 'Indianapolis'), (9829, 'Indianapolis', 'indianapolis'),
    (10158, 'Arnage', 'arnage'), (11465, 'Entrée des Courbes', 'courbes1'),
    (11791, 'Virage du Pont'), (11961, 'Virage du Pont'),
    (12293, 'Virage du Karting'), (12412, 'Virage Corvette'),
    (12685, 'Maison Blanche'), (12791, 'Maison Blanche'),
    (13254, 'Chicane Ford', 'raccord_chicane1'),
    (13296, 'Chicane Ford', 'raccord_chicane2'),
    (13405, 'Raccordement', 'raccordement1'),
    (13437, 'Raccordement', 'raccordement2'),
]

FOREST = [
    (247, 'Sabine-Schmitz-Kurve'), (414, 'Hatzenbogen'), (964, 'Hatzenbach'),
    (1518, 'Hocheichen'), (2010, 'Quiddelbacher Höhe'), (2342, 'Flugplatz'),
    (3539, 'Schwedenkreuz'), (3915, 'Aremberg'), (4406, 'Fuchsröhre'),
    (5256, 'Adenauer Forst'), (5992, 'Metzgesfeld'), (6496, 'Kallenhard'),
    (6799, 'Spiegelkurve'), (7093, 'Dreifach-Rechts'), (7472, 'Wehrseifen'),
    (7957, 'Breidscheid'), (8170, 'Ex-Mühle'), (8704, 'Lauda-Links'),
    (8976, 'Bergwerk'), (9508, 'Senkenlinks'), (10357, 'Kesselchen'),
    (10868, 'Mutkurve'), (11323, 'Klostertal'), (11611, 'Steilstrecke'),
    (12104, 'Karussell'), (13053, 'Hohe Acht'), (13367, 'Hedwigshöhe'),
    (13623, 'Wippermann'), (14056, 'Eschbach'), (14274, 'Brünnchen'),
    (14770, 'Eiskurve'), (15345, 'Pflanzgarten'), (15733, 'Sprunghügel'),
    (15998, 'Stefan-Bellof-S'), (16753, 'Schwalbenschwanz'),
    (16983, 'Kleines Karussell'), (17349, 'Galgenkopf'),
    (19857, 'Antoniusbuche'), (20253, 'Tiergarten'), (20586, 'Hohenrain'),
]

GP = [
    (636, 'RAVENOL-Kurve'), (699, 'Variante 24h'), (1201, 'Müllenbach'),
    (1320, 'PAGID Racing Curve'), (2001, 'Goodyear-Kehre'), (2306, 'Michael-Schumacher-S'),
    (2893, 'Xiaomi-Kurve'), (3147, 'BILSTEIN-Kurve'), (4033, 'Veedol-Schikane'),
    (4300, 'Anbindung zur Nordschleife'), (24913, 'Anbindung zum GP-Kurs'),
]


def turn_cues(name,site):
    if name=='spa':
        return [(s,n,'T'+str(k+1)) for k,(s,n) in enumerate(SPA)]
    if name=='sarthe':
        return SARTHE
    if name=='nordschleife':
        return [(118,'T13'),*FOREST]
    # Locate the same landmarks geographically on the combined lap.
    from mesh import load
    from scipy.spatial import cKDTree
    single = load('nordschleife','stations')
    _,ix = cKDTree(site.t['path']).query(single['path'][[s for s,_ in FOREST]])
    return sorted(GP+[(int(s),label) for s,(_,label) in zip(ix,FOREST)])


def turns(name,site):
    k = gaussian_filter1d(site.t['k'],7,mode='wrap')
    ds = float(site.t['length']/len(k))
    peaks = find_peaks(abs(k),height=.0012,prominence=.00155,distance=25)[0]
    named = {}
    for station,title,*ids in turn_cues(name,site):
        p = int(peaks[np.argmin(abs(peaks-station))])
        if abs(p-station)>22 or p in named:
            raise ValueError(f'Check {title}, expected a bend at {station}, got {p}')
        named[p] = (title,ids[0] if ids else f's{p}')
    out = []
    for i,u in enumerate(peaks):
        p = int(u)
        if p not in named and abs(k[p])<1/230:
            continue
        # Bound each crest by adjacent troughs in absolute curvature.
        # Exclude the long tails of almost-straight transitions.
        a = 0 if i==0 else peaks[i-1]
        b = len(k)-1 if i+1==len(peaks) else peaks[i+1]
        left = a+np.argmin(abs(k[a:p+1]))
        right = p+np.argmin(abs(k[p:b+1]))
        lo = hi = p
        while lo>left and k[lo]*k[p]>.20*k[p]**2:
            lo -= 1
        while hi<right and k[hi]*k[p]>.20*k[p]**2:
            hi += 1
        label,key = named.get(p,('',f's{p}'))
        angle = np.degrees(k[lo:hi].sum()*ds)
        if abs(angle)<4 and not label:
            continue
        out.append(dict(id=key,name=label,apex=round(p*ds,2),
                        s0=round(float(lo)*ds,2),s1=round(float(hi)*ds,2),
                        a=round(float(angle),2),r=round(1/abs(float(k[p])),2),
                        minor=not label))
    return out
