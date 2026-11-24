"""RB17 rolling chassis in metres, with a common layout for the four wheelhouses.

Each wishbone is one closed subdivision cage with three through-bored eyes.
The open rear fork follows the studio plan and rear intake detail. Hidden
bearings, bracket gauge, hydraulic linkage and pivots are reconstruction.
"""
from math import atan2, cos, pi, sin

import bpy
from mathutils import Vector

TAU = 2*pi


def _mesh(name, vertices, faces, material, group, woven=False):
    data=bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.materials.append(material)
    data.update()
    for face in data.polygons:
        face.use_smooth=True
    if woven:
        uv=data.uv_layers.new(name='Ply orientation')
        for face in data.polygons:
            for k in face.loop_indices:
                x,y,z=data.vertices[data.loops[k].vertex_index].co
                uv.data[k].uv=((.89*x+.46*y)/.0126,(-.46*x+.89*y+.19*z)/.0126)
    obj=bpy.data.objects.new(name,data)
    group.objects.link(obj)
    return obj


def _hardware_profile(vertices, faces, start, end, profile, sides):
    """Solid of revolution along a physical pin, rod, damper or shaft axis."""
    a,b=Vector(start),Vector(end)
    direction=b-a
    axis=direction.normalized()
    e1=axis.cross(Vector((0,0,1)))
    if e1.length < .1:
        e1=axis.cross(Vector((1,0,0)))
    e1.normalize()
    e2=axis.cross(e1)
    base=len(vertices)
    for u,r in profile:
        p=a+u*direction
        for j in range(sides):
            ang=TAU*j/sides
            vertices.append(tuple(p+r*(e1*cos(ang)+e2*sin(ang))))
    for i in range(len(profile)-1):
        for j in range(sides):
            k=(j+1)%sides
            f=base+i*sides
            faces.append((f+j,f+k,f+sides+k,f+sides+j))
    for i,reverse in ((0,True),(len(profile)-1,False)):
        idx=len(vertices)
        vertices.append(tuple(a+profile[i][0]*direction))
        ring=base+sides*i
        for j in range(sides):
            k=(j+1)%sides
            face=(idx,ring+j,ring+k)
            faces.append(tuple(reversed(face)) if reverse else face)


def _interp(a,b,t):
    return a + (b-a)*t


def _fork(front, upper, track, radius, half):
    """Bridge two foil sections into a common saddle and outboard bearing eye."""
    if front:
        upper_span = ((-.110,.203),(.287,.220))
        lower_span = ((-.312,.223),(.310,.200))
        roots_xy = upper_span if upper else lower_span
        tip=(.040 if upper else -.003, track-half+(.041 if upper else .062))
        left_width, right_width = (.128,.112) if upper else (.070,.069)
        join_y=tip[1]-(.067 if upper else .078)
        join_x=tip[0]-.002
        gauge=.0144 if upper else .0107
        def plane(x,y):
            if upper:
                # Caster and the anti-dive axis give the two blades different
                # projected heights. The outer joint sits inside the wheel rim.
                # The inner heels step down to the clevises under the bonnet.
                # The broad exposed chord clears the turned edge of the opening.
                out=min(1.,max(0.,(y-.245)/.165))
                recess=1.-out*out*(3.-2.*out)
                leading=min(1.,max(0.,(tip[0]+.035-x)/.145))
                heel=min(1.,max(0.,(y-.266)/.079))
                inner=1.-heel*heel*(3.-2.*heel)
                # Machined leading clevis is set below the inboard arch lip.
                # The drop is taken up by the buried heel before the free span.
                mount=min(1.,max(0.,(y-.225)/.04))
                release=min(1.,max(0.,(y-.278)/.061))
                step=.011*leading*mount*mount*(3.-2.*mount)*(1.-release*release*(3.-2.*release))
                return (radius+.1715-.091*(y-tip[1])-.140*(x-tip[0])
                        -recess*(.029+.016*leading)-inner*(.013+.024*leading)-step)
            return radius-.105-.030*(y-tip[1])+.008*(x-tip[0])
    else:
        # The variable cross-section upper fork is visible through the rear body.
        if upper:
            roots_xy=((- .323,.251),(.114,.197))
            tip=(.038,track-half+.0648)
            left_width,right_width=.148,.118
            join_y,join_x=tip[1]-.172,-.001
            gauge=.0160
            def plane(x,y):
                return radius+.190-.095*(y-.32)+.048*(x+.235)
        else:
            roots_xy=((- .389,.320),(.230,.218))
            tip=(.030,track-half+.0968)
            left_width,right_width=.078,.076
            join_y,join_x=tip[1]-.129,-.024
            gauge=.0105
            def plane(x,y):
                extra=min(1.,max(0.,(y-.59)/.116))
                return radius+.006-.105*(y-.25)-.020*x-.029*extra*extra*(3-2*extra)
    eye_radius = .020 if upper else .018
    eye_bore = .0094 if upper else .0084
    eye_half = .0103 if upper else .0095
    cross_spans = 3 if upper else 2
    planes,faces,boundary,pins=[],[],{},[]

    def point(x, y, top, bottom, camber=0.):
        z=plane(x,y)+camber
        i=len(planes)
        planes.append(((x,y,z+top),(x,y,z-bottom)))
        return i

    def quad(ids):
        ids=list(ids)
        area=0.
        for a,b in zip(ids,ids[1:]+ids[:1]):
            p,q=planes[a][0],planes[b][0]
            area+=p[0]*q[1]-p[1]*q[0]
        if area<0:
            ids.reverse()
        faces.append(ids)
        for a,b in zip(ids,ids[1:]+ids[:1]):
            key=tuple(sorted((a,b)))
            if key in boundary:
                del boundary[key]
            else:
                boundary[key]=(a,b)

    def bridge(lo,hi):
        for j in range(len(lo)-1):
            quad((lo[j],lo[j+1],hi[j+1],hi[j]))

    def eye(x,y,toward,n):
        # A circular crown with a planar attachment face unites the arm skin
        # and the eye. The bore wall remains part of the same manifold cage.
        outer,inner=[],[]
        for k in range(4*n):
            side,t=divmod(k,n)
            u=2*t/n-1
            across,along=((u,1),(1,-u),(-u,-1),(-1,u))[side]
            r=(across*across+along*along)**.5
            flat=1. if along>0 else 1./r
            outer.append(point(x+eye_radius*across*flat,y+toward*eye_radius*along*flat,
                               eye_half,eye_half))
            inner.append(point(x+eye_bore*across/r,y+toward*eye_bore*along/r,
                               eye_half-.0006,eye_half-.0006))
        for k in range(4*n):
            j=(k+1)%(4*n)
            quad((outer[k],outer[j],inner[j],inner[k]))
        pins.append((x,y,plane(x,y),eye_bore,eye_half))
        return outer[:n+1]

    def foil(lo,hi,n,shared=None):
        row=[]
        for j in range(n+1):
            if j==0 and shared is not None:
                row.append(shared)
                continue
            t=j/n
            x,y=_interp(lo[0],hi[0],t), _interp(lo[1],hi[1],t)
            # A blunter leading edge and a tapered trailing edge form the blade.
            edge_depth = .44 if upper else .24
            depth=gauge*(edge_depth+(1.-edge_depth)*sin(pi*t)**.58)*(1.13-.22*t)
            camber=.0019*sin(pi*t)*(1.-t)
            row.append(point(x,y,depth,.85*depth,camber))
        return row

    limbs=[]
    fork_point=None
    for side,((root_x,root_y),width) in enumerate(zip(roots_xy,(left_width,right_width))):
        sign=1 if side else -1
        join_center=join_x+sign*width/2
        def center(y):
            return _interp(root_x,join_center,(y-root_y)/(join_y-root_y))
        row=eye(root_x,root_y,1,cross_spans)
        stations=((.15,.72),(.53,.99),(.87,1.)) if upper else ((.21,.58),(.84,1.))
        for t,width_scale in stations:
            y=_interp(root_y+eye_radius,join_y,t)
            x=center(y)
            # Outer stations lay in a shared plane. A short inboard neck
            # gently flares from the captured bearing into the carbon foil.
            span=width*width_scale
            next_row=foil((x-span/2,y),(x+span/2,y),cross_spans)
            bridge(row,next_row)
            row=next_row
        inner=(join_x,join_y-.017)
        outer=(join_center+sign*width/2,join_y)
        if side:
            next_row=foil(inner,outer,cross_spans,fork_point)
        else:
            next_row=foil(outer,inner,cross_spans)
            fork_point=next_row[-1]
        bridge(row,next_row)
        limbs.append(next_row)

    row=limbs[0]+limbs[1][1:]
    for t in (.29,.69):
        y=_interp(join_y,tip[1]-eye_radius,t)
        lo=(_interp(join_x-left_width,tip[0]-eye_radius,t),y)
        hi=(_interp(join_x+right_width,tip[0]+eye_radius,t),y)
        next_row=foil(lo,hi,2*cross_spans)
        bridge(row,next_row)
        row=next_row
    bridge(row,eye(*tip,-1,2*cross_spans))
    verts=[p for pair in planes for p in pair]
    skin=[]
    for face in faces:
        skin.append(tuple(2*i for i in face))
        skin.append(tuple(2*i+1 for i in reversed(face)))
    for a,b in boundary.values():
        skin.append((2*b,2*a,2*a+1,2*b+1))
    rolls=set()
    for a,b in boundary.values():
        if abs(planes[a][0][1]-planes[b][0][1])>.026:
            rolls.update((tuple(sorted((2*a,2*b))),tuple(sorted((2*a+1,2*b+1)))))
    return verts,skin,pins,rolls


def _clevis_plate(vertices,faces,pin,side):
    x,y,z,bore,eye_half=pin
    axial=z+side*(eye_half+.0036)
    # The rootward ear extends inside the chassis casting. Its circular
    # outboard end and through-bore follow the wishbone's captured stud.
    n=10
    outer=bore+.0068
    base=len(vertices)
    section=((bore-.0003,.0033,False),(outer-.0008,.0033,True),(outer,.0023,True),
             (outer-.0003,-.0033,True),(bore-.0003,-.0033,False))
    for rr,dh,body in section:
        for j in range(n):
            a=TAU*j/n
            stretch=.031*max(0.,-sin(a))**2 if body else 0.
            vertices.append((x+rr*cos(a),y+rr*sin(a)-stretch,axial+dh))
    for i in range(len(section)):
        for j in range(n):
            k=(j+1)%n
            next_i=(i+1)%len(section)
            faces.append((base+i*n+j,base+next_i*n+j,base+next_i*n+k,base+i*n+k))


def _upright(front,upper,lower,track,radius,rotor,rotor_y,steering):
    """Cast knuckle with a spindle bore, two kingpin lugs and caliper ears."""
    high_x,high_y,high_z,_,_=upper
    low_x,low_y,low_z,_,_=lower
    bearing_y=track-.049
    bore=.0265
    n=28
    ear_angle=TAU*2/n
    mount_radius=.87*rotor
    mount_y=track+rotor_y-.0488
    verts,faces=[],[]
    # Axial faces grow from the cylindrical bore and blend into two kingpin lugs.
    section=((0.,-.024),(0.,.024),(.08,.027),(.86,.026),(1.,.020),
             (1.,-.020),(.86,-.026),(.08,-.027))
    for frac,ax in section:
        for j in range(n):
            a=TAU*j/n
            c,s=cos(a),sin(a)
            t=abs(s)
            tx,ty,tz=(high_x,high_y,high_z-.0125) if s>=0 else (low_x,low_y,low_z+.0120)
            rx=.054*c + tx*t**1.65
            rz=radius+(tz-radius)*t
            # Two trailing cast ears project into the inner caliper's mount
            # face. A smooth lobe leaves an open relief between their bolts.
            separation=max(cos(a-ear_angle),cos(a+ear_angle))
            extent=cos(.50)
            lug=(max(0.,separation-extent)/(1.-extent))**1.20
            rx=_interp(rx,(mount_radius+.018)*c,lug)
            rz=_interp(rz,radius+(mount_radius+.018)*s,lug)
            # A third cast arm carries the spherical steering or toe-link end.
            toe=(max(0.,(-c if front else c)-cos(.20))/(1.-cos(.20)))**1.1
            rx=_interp(rx,steering[0]+(-.010 if front else .010),toe)
            rz=_interp(rz,steering[2],toe)
            x=_interp(bore*c,rx,frac)
            z=_interp(radius+bore*s,rz,frac)
            y=bearing_y+(ty-bearing_y)*t**1.8*frac+ax*(1.-.48*t*frac)
            y=_interp(y,mount_y+.50*ax,lug*frac)
            y=_interp(y,steering[1]+.004+.54*ax,toe*frac)
            verts.append((x,y,z))
    for i in range(len(section)):
        ii=(i+1)%len(section)
        for j in range(n):
            if i in (3,5) and j in (1,2,n-3,n-2):
                continue
            k=(j+1)%n
            faces.append((i*n+j,ii*n+j,ii*n+k,i*n+k))
    ears=[]
    for j in (2,n-2):
        hx,hz=mount_radius*cos(TAU*j/n),radius+mount_radius*sin(TAU*j/n)
        ears.append((hx,mount_y,hz))
        def outline(inner,outer):
            return [k*n+t%n for k,t in ((inner,j-1),(outer,j-1),(outer,j),
                                         (outer,j+1),(inner,j+1),(inner,j))]
        front_rim,back_rim=outline(3,4),outline(6,5)
        # Form the six-sided machined pad in the radial / tangential frame of
        # its bolt. The underlying casting, pad rim and twelve-sided through-
        # bore share their vertices, with a constant wall around the fastener.
        radial=Vector((cos(TAU*j/n),sin(TAU*j/n)))
        tangent=Vector((-radial.y,radial.x))
        pad=((- .013,-.014),(.009,-.014),(.018,0),(.009,.014),(-.013,.014),(-.017,0))
        hole_front,hole_back=[],[]
        for k,(dr,dt) in enumerate(pad):
            offset=radial*dr+tangent*dt
            verts[front_rim[k]]=(hx+offset.x,mount_y+.011,hz+offset.y)
            verts[back_rim[k]]=(hx+offset.x,mount_y-.011,hz+offset.y)
            angle=atan2(dt,dr)
            ndr,ndt=pad[(k+1)%len(pad)]
            step=(atan2(ndt,ndr)-angle)%TAU
            for angle2 in (angle,angle+step/2):
                off=.00565*(radial*cos(angle2)+tangent*sin(angle2))
                for loop,ax in ((hole_front,.011),(hole_back,-.011)):
                    loop.append(len(verts))
                    verts.append((hx+off.x,mount_y+ax,hz+off.y))
        for rim,hole,back in ((front_rim,hole_front,False),(back_rim,hole_back,True)):
            for k in range(6):
                p0,p1=rim[k],rim[(k+1)%6]
                h0,hm,h1=hole[2*k],hole[2*k+1],hole[(2*k+2)%12]
                for face in ((p0,p1,h1,hm),(p0,hm,h0)):
                    faces.append(tuple(reversed(face)) if back else face)
        for k in range(12):
            j2=(k+1)%12
            faces.append((hole_front[k],hole_front[j2],hole_back[j2],hole_back[k]))
    return verts,[tuple(reversed(f)) for f in faces],ears


def _rod(vertices,faces,start,end,gauge):
    _hardware_profile(vertices,faces,start,end,
                      ((0,.0067),(.026,.0074),(.049,.0060),(.082,gauge),
                       (.92,gauge),(.945,.0058),(.976,.0071),(1.,.0068)),12)


def _damper_and_links(front, pins, radius, steering_out):
    top,low=pins[0][-1],pins[1][-1]
    outer=(low[0]+.009,low[1]-.029,low[2]+.010)
    rocker=(.058 if front else -.047,.236 if front else .243,radius+(.188 if front else .212))
    # The pushrod ends at a rocker. Its short output arm drives the inboard
    # spring/damper rather than disappearing into the body panel.
    axle=(rocker[0]+.038,rocker[1]-.028,rocker[2]-.014)
    damper_end=(rocker[0]+.062,rocker[1]-.050,rocker[2]+.018)
    cylinder_end=(damper_end[0]+(.167 if front else -.185),damper_end[1]-.015,damper_end[2]-.019)
    steering_root=((-.113 if front else .123),.237,radius+(.019 if front else -.034))
    rods,rod_faces,metal,metal_faces=[],[],[],[]
    _rod(rods,rod_faces,outer,rocker,.0092 if front else .0104)
    _rod(rods,rod_faces,steering_root,steering_out,.0072)
    _hardware_profile(metal,metal_faces,rocker,axle,((0,.011),(.48,.013),(1,.015)),12)
    _hardware_profile(metal,metal_faces,axle,damper_end,((0,.014),(.63,.013),(1,.010)),12)
    _hardware_profile(metal,metal_faces,damper_end,cylinder_end,
                      ((0,.0081),(.18,.0081),(.21,.018),(.29,.0200),(.31,.0176),
                       (.80,.0176),(.83,.0200),(.89,.0200),(.91,.014),(1,.011)),16)
    for a,b in ((outer,rocker),(rocker,outer),(steering_root,steering_out),(steering_out,steering_root)):
        _hardware_profile(metal,metal_faces,a,b,((.047,.0077),(.051,.0089),(.067,.0089),(.071,.0077)),6)
    return (rods,rod_faces),(metal,metal_faces)


def build(name,axle_x,track,radius,width,rotor,rotor_y,materials,axle_collection):
    front=name=='Front'
    group=bpy.data.collections.new(name+' suspension')
    axle_collection.children.link(group)
    def add(label,verts,faces,material,woven=False):
        return _mesh(name+' '+label,verts,faces,materials[material],group,woven)
    pins=[]
    for upper in (True,False):
        verts,faces,joints,rolls=_fork(front,upper,track,radius,width/2)
        fork=add(('upper' if upper else 'lower')+' wishbone',verts,faces,'blade',True)
        crease=fork.data.attributes.new('crease_edge','FLOAT','EDGE')
        for edge in fork.data.edges:
            if tuple(sorted(edge.vertices)) in rolls:
                crease.data[edge.index].value=.42 if upper else .22
        subdiv=fork.modifiers.new('Radiused carbon laminate and bonded eyes','SUBSURF')
        subdiv.levels=subdiv.render_levels=1
        pins.append(joints)
    high,low=pins[0][-1],pins[1][-1]
    steering_out=((- .067 if front else .067),high[1]+.013,radius+(.006 if front else -.012))
    upright,casting_faces,caliper_ears=_upright(front,high,low,track,radius,rotor,rotor_y,steering_out)
    add('bearing upright',upright,casting_faces,'brake')
    ears,ear_faces,fasteners,fastener_faces=[],[],[],[]
    for joints in pins:
        for i,pin in enumerate(joints):
            x,y,z,bore,eye_half=pin
            if i<2:
                for side in (-1,1):
                    _clevis_plate(ears,ear_faces,pin,side)
            h=eye_half+(.0105 if i<2 else .0066)
            profile=((0,.78*bore),(.05,.83*bore),(.78,.83*bore),(.80,1.18*bore),
                     (.95,1.18*bore),(1.,1.03*bore))
            _hardware_profile(fasteners,fastener_faces,(x,y,z-h),(x,y,z+h),profile,8)
    add('inboard mounting clevises',ears,ear_faces,'brake')
    for x,y,z in caliper_ears:
        # The inboard bolt head captures the ear and threads into the caliper.
        profile=((0.,.0081),(.31,.0081),(.33,.0049),(1.,.0049))
        _hardware_profile(fasteners,fastener_faces,(x,y-.015,z),(x,y+.022,z),profile,6)
    sx,sy,sz=steering_out
    _hardware_profile(fasteners,fastener_faces,(sx,sy,sz-.010),(sx,sy,sz+.012),
                      ((0.,.0062),(.67,.0062),(.73,.0083),(1.,.0083)),6)
    add('pivot studs and caliper bolts',fasteners,fastener_faces,'machined')
    rods,damper=_damper_and_links(front,pins,radius,steering_out)
    add('pushrod and '+('steering link' if front else 'toe link'),*rods,'blade',True)
    add('rocker, damper and locknuts',*damper,'cap')
    hub,hub_faces=[],[]
    _hardware_profile(hub,hub_faces,(0,track-.070,radius),(0,track+(.087 if front else .078),radius),
                      ((0,.024),(.33,.024),(.37,.035),(.43,.035),(.45,.030),
                       (.81,.030),(.86,.036),(1.,.036)),20)
    add('wheel bearing and spindle',hub,hub_faces,'cap')
    if not front:
        shaft,shaft_faces,boots,boot_faces=[],[],[],[]
        _hardware_profile(shaft,shaft_faces,(0,.18,radius),(0,track-.072,radius),
                          ((0,.040),(.025,.042),(.048,.040),(.061,.034),(.118,.034),
                           (.146,.024),(.174,.0185),(.86,.0185),(.891,.024),(.94,.025),(1.,.023)),16)
        add('differential coupling and halfshaft',shaft,shaft_faces,'cap')
        profile=((0,.0208),(.055,.022),(.12,.029),(.20,.030),(.26,.0244),
                 (.34,.0322),(.42,.0325),(.48,.026),(.56,.035),(.64,.035),(.71,.0295),
                 (.82,.0340),(.90,.0325),(.96,.0269),(1.,.0252))
        for start,end in ((.213,.298),(track-.178,track-.073)):
            _hardware_profile(boots,boot_faces,(0,start,radius),(0,end,radius),profile,12)
        add('constant velocity joint boots',boots,boot_faces,'brake')
    # Geometry is designed once in axle space. Mirroring about the car centre
    # plane retains the steering arm / caliper position on the opposite side.
    for part in tuple(group.objects):
        twin=part.copy()
        group.objects.link(twin)
        for obj,side in ((part,'Right'),(twin,'Left')):
            obj.name=part.data.name+' · '+side
            obj.location.x=axle_x
            obj.scale.y=1 if side=='Right' else -1
            obj['rb17Role']='body'
            obj['rb17Corner']=name[0]+side[0]
