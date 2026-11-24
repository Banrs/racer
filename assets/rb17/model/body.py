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
    # Sleek lower turning lip seated flush into the bottom fillet of the front
    # wheelhouse cheek so the lower edge runs in one unbroken continuous curve
    # aft into the carbon sidepod inlet vane without any gap or protruding paddle.
    for sign in (-1,1):
        rings=[]
        for x,y,z,span,height in [(-1.095,.958,.282,.010,.003),(-1.055,.955,.282,.034,.0055),
                (-1.010,.943,.282,.058,.0060),(-.955,.918,.283,.068,.0055),
                (-.880,.876,.284,.064,.0050),(-.790,.820,.285,.050,.0042),
                (-.710,.768,.286,.032,.0032),(-.640,.724,.287,.012,.0020),(-.605,.704,.288,.003,.0012)]:
            rings.append([(x,sign*(y-d*span),z+k*height) for d,k in
                [(0,0),(.018,.73),(.20,1),(.77,.6),(1,0),(.95,-.45),(.16,-.45),(.008,-.2)]])
        closed_loft('Silver • trailing sill of the front wheel housing',rings,paint,coll)

def deck_closeout(coll,carbon):
    rings=[]
    for x,w,z in ((2.147,.140,.550),(2.168,.141,.550),(2.199,.144,.543),(2.243,.155,.510),
                  (2.267,.169,.488),(2.327,.149,.463),(2.364,.115,.452)):
        rings.append([(x,y*w,z+h) for y,h in [(-1,-.008),(-.94,0),(-.55,.007),(0,.009),
                        (.55,.007),(.94,0),(1,-.008),(.95,-.022),(.47,-.043),(-.47,-.043),(-.95,-.022)]])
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
    front_sill(coll,paint);deck_closeout(coll,carbon)
    if detail:
        exterior_details.build(coll,paint,carbon,inner)
        from paint_finish import apply
        apply(paint,coll.all_objects)
    return coll
