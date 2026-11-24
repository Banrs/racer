"""Exterior skin of the 2026 RB17.

The low-resolution quad shell follows longitudinal section curves. Apertures have
continuous concentric returns in the same cage. The outer rail turns under to
form the wheelarches, while the wheelhouse and sidepod keep separate flow paths.
"""
import math
import bpy
from mathutils import Vector
from package import FRONT_AXLE, REAR_AXLE

def smooth(rows, x):
    """Shape-preserving cubic interpolation between design sections."""
    if x <= rows[0][0]:
        return tuple(rows[0][1:])
    if x >= rows[-1][0]:
        return tuple(rows[-1][1:])
    i = next(n for n in range(len(rows) - 1) if x <= rows[n + 1][0])
    a, b = rows[i], rows[i + 1]
    h = b[0] - a[0]
    t = (x - a[0]) / h
    def slope(k, j):
        if k == 0 or k == len(rows) - 1:
            k0 = 0 if k == 0 else k - 1
            return (rows[k0+1][j]-rows[k0][j]) / (rows[k0+1][0]-rows[k0][0])
        prev, cur, nxt = rows[k-1:k+2]
        l = (cur[j]-prev[j])/(cur[0]-prev[0])
        r = (nxt[j]-cur[j])/(nxt[0]-cur[0])
        return 2*l*r/(l+r) if l*r > 0 else 0
    return tuple((2*t**3-3*t*t+1)*a[j] + (t**3-2*t*t+t)*h*slope(i,j) +
                 (-2*t**3+3*t*t)*b[j] + (t**3-t*t)*h*slope(i+1,j)
                 for j in range(1, len(a)))

def mix(a,b,t):
    return a + (b-a)*t

def material(name, base, metal, rough, coat=0, emission=0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*base,1)
    mat.use_nodes = True
    p = mat.node_tree.nodes.get('Principled BSDF')
    for key,value in [('Base Color',(*base,1)),('Metallic',metal),('Roughness',rough),
                      ('Coat Weight',coat),('Coat Roughness',.145)]:
        p.inputs[key].default_value = value
    if emission:
        p.inputs['Emission Color'].default_value = (*base,1)
        p.inputs['Emission Strength'].default_value = emission
    return mat

class Cage:
    def __init__(self):
        self.verts, self.faces, self.ids, self.lookup = [], [], [], {}
        self.region=None;self.regions=[]
    def vertex(self, xyz):
        key=tuple(round(c,7) for c in xyz)
        if key not in self.lookup:
            self.lookup[key]=len(self.verts)
            self.verts.append(tuple(xyz))
        return self.lookup[key]
    def quad(self, a,b,c,d, mat=0):
        face=tuple(dict.fromkeys((a,b,c,d)))
        if len(face)==4:
            self.faces.append(face)
            self.ids.append(mat)
            if self.region:self.regions.append(self.region)
    def object(self, name, mats, coll, subd=0):
        mesh=bpy.data.meshes.new(name+' · cage')
        used=sorted({i for face in self.faces for i in face})
        remap={old:new for new,old in enumerate(used)}
        mesh.from_pydata([self.verts[i] for i in used],[],[tuple(remap[i] for i in face) for face in self.faces])
        mesh.update()
        ob=bpy.data.objects.new(name,mesh)
        coll.objects.link(ob)
        for m in mats:
            mesh.materials.append(m)
        for poly,k in zip(mesh.polygons,self.ids):
            poly.use_smooth=True
            poly.material_index=k
        if self.regions:
            names=list(dict.fromkeys(self.regions))
            regions=mesh.attributes.new('Mould region','INT','FACE')
            regions.data.foreach_set('value',[names.index(name) for name in self.regions])
            ob['rb17MouldRegions']='|'.join(names)
        if subd:
            mod=ob.modifiers.new('Catmull–Clark · body finish','SUBSURF')
            mod.levels=mod.render_levels=subd
            mod.boundary_smooth='PRESERVE_CORNERS'
        return ob


def closed_loft(name,rings,mat,coll,level=1):
    c=Cage();ids=[[c.vertex(p) for p in ring] for ring in rings]
    for a,b in zip(ids,ids[1:]):
        for j in range(len(a)):
            k=(j+1)%len(a);c.quad(a[j],b[j],b[k],a[k])
    for row in (ids[0],ids[-1][::-1]):
        c.faces.append(tuple(row));c.ids.append(0)
    obj=c.object(name,[mat],coll,level)
    import bmesh
    bm=bmesh.new();bm.from_mesh(obj.data);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(obj.data);bm.free();obj.data.update()
    return obj

def front_sill(coll,paint):
    # Compact lower painted return tucked completely flush inside the bottom
    # heel of the front wheelhouse cheek (cmp_detail plate 011).
    for sign in (-1,1):
        rings=[]
        for x,y,z,span,height in [(-1.078,.942,.282,.008,.0026),(-1.045,.938,.282,.020,.0036),
                (-1.010,.928,.282,.022,.0034),(-.978,.914,.282,.014,.0026),
                (-.958,.904,.283,.005,.0016)]:
            rings.append([(x,sign*(y-d*span),z+k*height) for d,k in
                [(0,0),(.018,.73),(.20,1),(.77,.6),(1,0),(.95,-.45),(.16,-.45),(.008,-.2)]])
        closed_loft('Silver • trailing sill of the front wheel housing',rings,paint,coll)

def rear_cframe(coll,paint):
    # Painted silver lower horizontal C-frame closing tightly inboard behind
    # each rear wheel right above the lower red tail-light beam (cmp_tail/studio-008).
    for sign in (-1,1):
        rings=[]
        for fy in (0.,.14,.38,.66,.86,1.):
            y=mix(.892,.622,fy)
            z=mix(.388,.422,fy**0.85)
            x=mix(2.244,2.186,fy**0.95)
            h=.0095*(1.-.32*fy)
            rings.append([
                (x-.044,sign*y,z+h),
                (x-.012,sign*y,z+h),
                (x,sign*y,z+.002),
                (x-.004,sign*y,z-.005),
                (x-.018,sign*y,z-.006),
                (x-.046,sign*y,z-.003),
            ])
        closed_loft('Silver • lower rear wheelhouse C-frame return',rings,paint,coll)

def deck_closeout(coll,carbon):
    # Sleek tapered black carbon spine fairing aft of the top-exit exhaust
    # narrowing cleanly into the central tow-eye housing (cmp_tail/studio-008).
    rings=[]
    for x,w,z in ((2.147,.102,.536),(2.172,.098,.528),(2.208,.092,.508),(2.252,.085,.480),
                  (2.294,.078,.454),(2.332,.070,.434),(2.362,.058,.422)):
        rings.append([(x,y*w,z+h) for y,h in [(-1,-.008),(-.94,0),(-.55,.007),(0,.009),
                        (.55,.007),(.94,0),(1,-.008),(.95,-.020),(.47,-.038),(-.47,-.038),(-.95,-.020)]])
    closed_loft('Tail • removable plenum closeout',rings,carbon,coll)

def build(detail=True):
    from surfacing import make_skin
    import exterior_details, sidepod
    coll=bpy.data.collections.new('Coachwork');bpy.context.scene.collection.children.link(coll)
    paint=material('Body • two-stage ice silver metallic',(.435,.484,.563),.77,.277,.24)
    paint['rb17Zone']='PAINT'
    carbon=material('Carbon • cured lower survival cell',(.020,.024,.031),.26,.32,.13)
    inner=material('Carbon • wheelhouse and aperture interior',(.019,.023,.028),.21,.351,.12)
    carbon['rb17Zone']=inner['rb17Zone']='CARBON'
    make_skin(coll,paint,inner,with_details=detail)
    for obj in sidepod.build(coll,paint,carbon,inner,detail):
        if obj.type=='MESH':
            obj['rb17WheelClearance']=True
            if len(obj.modifiers) and all(len(f.vertices)==4 for f in obj.data.polygons):
                obj['rb17CoachworkCage']=True
    front_sill(coll,paint);rear_cframe(coll,paint);deck_closeout(coll,carbon)
    if detail:
        exterior_details.build(coll,paint,carbon,inner)
        from paint_finish import apply
        apply(paint,coll.all_objects)
    return coll
