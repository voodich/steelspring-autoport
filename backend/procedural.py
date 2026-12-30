"""Independently authored compact sports coupe, no existing model or stock geometry."""
from math import sqrt,sin,cos,pi
def vsub(a,b): return tuple(x-y for x,y in zip(a,b))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def unit(a):
 d=sqrt(max(1e-20,dot(a,a)));return tuple(x/d for x in a)
def procedural_rig():
    nodes=[];beams=[];seen=set();wheels=[]
    def node(x,y,z,zone,m):
        nodes.append({'pos':[x,y,z],'mass':m,'zone':zone})
        return len(nodes)-1
    def connect(a,b,style=None):
        if a==b:return
        key=tuple(sorted((a,b)))
        if key in seen:return
        seen.add(key)
        za,zb=nodes[a]['zone'],nodes[b]['zone']
        if style=='bumper_link': k,c,y,s=170000,1200,.11,.34
        elif style=='bumper_frame': k,c,y,s=1150000,1900,.28,1.30
        elif style=='wheel': k,c,y,s=490000,1900,.11,.80
        elif za==zb==0:k,c,y,s=1620000,2800,.38,1.35
        elif 3 in (za,zb):k,c,y,s=290000,1750,.075,.68
        elif 4 in (za,zb):k,c,y,s=190000,1200,.065,.62
        else:
            dz=abs(nodes[a]['pos'][2]-nodes[b]['pos'][2]);k,c,y,s=(270000,1700,.070,.59) if dz>.24 else (680000,2100,.18,.95)
        beams.append({'a':a,'b':b,'spring':float(k),'damping':float(c),'yield':y,'strength':s})
    # 7 transverse sections, triangulated 3-D box lattice rather than skin collision.
    # (left/right lower and upper nodes, plus center-low and center-upper per section)
    rings=[]
    for z,w,lo,hi,zone,m in [
        (-2.03,.82,.34,.57,1,7),(-1.66,.82,.30,.67,1,8.5),(-1.12,.78,.32,.72,1,11),
        (-.74,.72,.28,.74,0,20),(0,.72,.28,.74,0,22.5),(.74,.72,.28,.74,0,20),
        (1.12,.79,.31,.73,2,11),(1.63,.83,.30,.64,2,8.5),(2.03,.82,.35,.60,2,7)
    ]:
        ring=[node(x,y,z,zone,m) for x,y in ((-w,lo),(w,lo),(-w,hi),(w,hi),(0,lo+.015),(0,hi))]
        for i in range(len(ring)):
            for j in range(i+1,len(ring)):connect(ring[i],ring[j])
        if rings:
            prev=rings[-1]
            for i,a in enumerate(prev):
                for j,b in enumerate(ring):
                    if nodes[a]['zone']==nodes[b]['zone']==0 or i==j or j==(i^1) or i>=4 or j>=4: connect(a,b)
        rings.append(ring)
    # Roof pillars and cage. The upper nodes resist collapse but remain connected to crush structure.
    roof=[]
    for z,w,y,rr in [(-.62,.56,1.09,rings[3]),(0,.57,1.25,rings[4]),(.63,.56,1.12,rings[5])]:
        r=[node(-w,y,z,0,15),node(w,y,z,0,15),node(0,y+.045,z,0,10)]
        for a in r:
            for b in rr:connect(a,b)
        for a in r:
            for b in r:connect(a,b)
        if roof:
            for a in r:
                for b in roof[-1]:connect(a,b)
        roof.append(r)
    # Separate door-beam side crush nodes.
    for sign in (-1,1):
        previous=None
        for ri in (3,4,5):
            z=nodes[rings[ri][0]]['pos'][2]
            flank=node(sign*.90,.44,z,3,14)
            for j in ((0,2,4,5) if sign<0 else (1,3,4,5)):connect(flank,rings[ri][j])
            if previous is not None: connect(previous,flank)
            previous=flank
    # Wheel anchor locations at axle centers. Four wheel centers at ride radius.
    for i,(side,z) in enumerate(((-1,-1.27),(1,-1.27),(-1,1.27),(1,1.27))):
        x=side*.815
        anchor=node(x,.51,z,3,16)
        lo=2 if z<0 else 6
        for ri in ([1,2,3] if z<0 else [5,6,7]):
            for k in ([0,2,4] if side<0 else [1,3,4]): connect(anchor,rings[ri][k],'wheel')
        wheels.append({'anchor':anchor,'offset':[0,-.18,0],'radius':.33,'width':.23 if i<2 else .25,'spring':30000 if i<2 else 36000,'damping':3300 if i<2 else 4400,'steer':i<2,'drive':i>=2})
    # Front bumper is its own six-node noncoplanar island. The only paths back to the
    # vehicle are 6 breakable mount beams; the panel itself stays triangulated.
    bumper=[]
    for x,y,z in [(-.72,.33,-2.14),(.72,.33,-2.14),(-.72,.51,-2.14),(.72,.51,-2.14),(0,.33,-2.19),(0,.51,-2.19)]:
        bumper.append(node(x,y,z,4,3.2))
    for i,a in enumerate(bumper):
        for j in range(i+1,len(bumper)):connect(a,bumper[j],'bumper_frame')
        connect(a,rings[0][i],'bumper_link')
    # Normalize mass while preserving front/rear and safety-cell weighting.
    mass=sum(n['mass'] for n in nodes)
    for n in nodes:n['mass']=n['mass']*1200/mass
    return {'version':1,'nodes':nodes,'beams':beams,'wheels':wheels}

def procedural_mesh():
    verts=[];indices=[]
    paint=(.18,.43,.48); paint_dark=(.075,.20,.235);paint_light=(.24,.51,.56)
    glass=(.045,.085,.10);rubber=(.065,.070,.073); chrome=(.68,.74,.76);light=(.85,.94,1.0);rear_light=(.86,.075,.065)
    # Local per-face topology: subdivisions feed smooth vertex-normal updates under node-based skinning.
    def face(a,b,c,d,col,ss=1,tt=1,part=False):
        b0=len(verts)
        def interp(i,j):
            u,v=i/ss,j/tt
            return tuple((1-u)*(1-v)*a[k]+u*(1-v)*b[k]+u*v*c[k]+(1-u)*v*d[k] for k in range(3))
        normal=unit(cross(vsub(b,a),vsub(d,a)))
        for j in range(tt+1):
            for i in range(ss+1):verts.append((interp(i,j),normal,col,part))
        for j in range(tt):
            for i in range(ss):
                k=b0+j*(ss+1)+i
                indices.extend((k,k+1,k+ss+2,k,k+ss+2,k+ss+1))
    # Profile with wheel cutouts on lower side. Sampling preserves local face density around impact.
    profile=[(-2.10,.77,.53),(-1.96,.89,.62),(-1.60,.91,.68),(-1.15,.905,.70),(-.78,.875,.73),(0,.865,.73),(.77,.90,.73),(1.19,.92,.72),(1.64,.92,.68),(2.05,.82,.60)]
    def sample(z):
        for (z0,x0,t0),(z1,x1,t1) in zip(profile,profile[1:]):
            if z<=z1:
                u=max(0,min(1,(z-z0)/(z1-z0)));return x0+(x1-x0)*u,t0+(t1-t0)*u
        return profile[-1][1:]
    def rim(z):
        d=min(abs(z+1.27),abs(z-1.27));r=.37
        return max(.23,.33+sqrt(max(0,r*r-d*d))) if d<r else .23
    zs=sorted(set([float(q[0]) for q in profile]+[-2.1+j*(4.15/64) for j in range(65)]+[-1.27-.37,-1.27+.37,1.27-.37,1.27+.37]))
    def section(z):
        w,h=sample(z)
        bot=min(h-.018,rim(z)); gap=h-bot
        return [(w*.91,bot),(w,bot+min(.045,gap*.25)),(w*.985,bot+gap*.70),(w*.82,h),(0,h+.025)]
    for z0,z1 in zip(zs,zs[1:]):
        s0,s1=section(z0),section(z1)
        for k in range(4):
            a=s0[k];b=s0[k+1];c=s1[k+1];d=s1[k]
            # +X side needs outward normals. Mirrored side winding is reversed.
            face((a[0],a[1],z0),(b[0],b[1],z0),(c[0],c[1],z1),(d[0],d[1],z1),paint if k else paint_dark,3 if k==3 else 1,1)
            face((-d[0],d[1],z1),(-c[0],c[1],z1),(-b[0],b[1],z0),(-a[0],a[1],z0),paint if k else paint_dark,3 if k==3 else 1,1)
    for z,front in [(-2.10,True),(2.05,False)]:
        w,h=sample(z)
        a=(-w*.87,.29,z);b=(w*.87,.29,z);c=(w*.84,h,z);d=(-w*.84,h,z)
        face(*(reversed([a,b,c,d]) if front else [a,b,c,d]),paint,14,5)
    face((-.68,.225,-2.02),(.68,.225,-2.02),(.68,.225,1.99),(-.68,.225,1.99),rubber,10,26)
    # cabin roof, windshield, and side glass.
    front=(-.73,-.37,.72,.56,1.16)
    rear=(.79,.49,.73,.56,1.15)
    f0l=(-.73,.744,front[0]);f0r=(.73,.744,front[0])
    f1l=(-.56,1.16,front[1]);f1r=(.56,1.16,front[1])
    r1l=(-.56,1.15,rear[1]);r1r=(.56,1.15,rear[1])
    r0l=(-.73,.744,rear[0]);r0r=(.73,.744,rear[0])
    face(f0l,f1l,f1r,f0r,glass,8,2)
    face(f1l,r1l,r1r,f1r,paint_light,16,16)
    face(r1l,r0l,r0r,r1r,glass,8,2)
    face(f0r,f1r,r1r,r0r,glass,4,12)
    face(r0l,r1l,f1l,f0l,glass,4,12)
    # Roof/door window frames and central panel highlights: slender physical quads.
    for side in (-1,1):
        p0=(side*.741,.759,-.732);p1=(side*.572,1.17,-.37)
        p2=(side*.572,1.157,.49);p3=(side*.741,.759,.79)
        face(p0,p1,(p1[0],p1[1],p1[2]+.025),(p0[0],p0[1],p0[2]+.035),paint_light)
        face((p3[0],p3[1],p3[2]-.040),(p2[0],p2[1],p2[2]-.026),p2,p3,paint_light)
        face((side*.584,1.159,.10),(side*.584,1.159,.13),(side*.748,.765,.13),(side*.748,.765,.10),rubber)
        face((side*.74,.758,.79),(side*.74,.751,-.732),(side*.738,.735,-.732),(side*.738,.742,.79),chrome,10,1)
        # recessed door trim and rocker
        x=side*.889
        face((x,.36,-.72),(x,.36,.78),(x,.335,.78),(x,.335,-.72),paint_dark,14,1)
    # Separate bumper shell; the main body stays at z=-2.10.  Panel vertices use the
    # six dedicated Part nodes only, and the body never binds across those mounts.
    for sign in (-1,1):
        xs=(0,.74*sign)
        a=(xs[0],.30,-2.193);b=(xs[1],.30,-2.143);c=(xs[1],.535,-2.143);d=(xs[0],.535,-2.193)
        p=[a,b,c,d]
        face(*(reversed(p) if sign>0 else p),paint_dark,10,5,True)
        a=(xs[0],.535,-2.193);b=(xs[1],.535,-2.143);c=(xs[1],.535,-2.105);d=(xs[0],.535,-2.105)
        p=[a,b,c,d]
        face(*(reversed(p) if sign>0 else p),paint,10,2,True)
        a=(xs[0],.30,-2.193);b=(xs[1],.30,-2.143);c=(xs[1],.30,-2.105);d=(xs[0],.30,-2.105)
        p=[a,b,c,d]
        face(*(p if sign>0 else reversed(p)),paint_dark,10,2,True)
    # Front and rear light bands, bumper grilles. A few emissive-looking polygons only.
    for z,cl,front in [(-2.197,light,True),(2.058,rear_light,False)]:
        def zz(x):return z+.05*abs(x)/.74 if front else z
        for xa,xb in [(-.73,-.36),(.36,.73)]:
            p=[(xa,.45,zz(xa)),(xb,.45,zz(xb)),(xb,.51,zz(xb)),(xa,.51,zz(xa))]
            face(*(reversed(p) if front else p),cl,5,1,front)
        for xa,xb in ([(-.51,0),(0,.51)] if front else [(-.51,.51)]):
            p=[(xa,.335,zz(xa)),(xb,.335,zz(xb)),(xb,.414,zz(xb)),(xa,.414,zz(xa))]
            face(*(reversed(p) if front else p),rubber,6,2,front)
        for j in range(3):
            y=.344+j*.022
            for xa,xb in ([(-.48,0),(0,.48)] if front else [(-.48,.48)]):
                za=zz(xa)+(-.001 if front else .001);zb=zz(xb)+(-.001 if front else .001)
                p=[(xa,y,za),(xb,y,zb),(xb,y+.006,zb),(xa,y+.006,za)]
                face(*(reversed(p) if front else p),chrome,3,1,front)
    return verts,indices
