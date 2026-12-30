"""Bounded static Torque DTS v26 mesh reader, no model scripts/animation execution.

Format: Torque3D documentation dts_format.html, and compatible with the
v26 tsShape::assembleShape / tsMesh::assemble layout in MIT Torque3D.
Only static standard meshes and empty detail slots supported. Coordinates,
normals, UV0 and materials preserved; selected flexbody conversion belongs
to the caller. Reject other features rather than produce a guessed body.
"""
import numpy as np
import struct
import re
from dataclasses import dataclass

MAX_BYTES=256<<20
MAX_MESHES=20000
MAX_VALUES=20000000
def need(test,why):
    if not test:raise ValueError("DTS: "+why)

class _Buffers:
    def __init__(self,data):
        n=len(data);need(16<=n<=MAX_BYTES,"shape byte limit")
        version,exporter,words,off16,off8=struct.unpack_from('<HHIII',data)
        need(version==26,"only static v26 supported")
        need(0<off16<=off8<=words and 16+words*4<=n,"buffer offsets")
        self.raw=data;self.words=words;self.pos=[16,16+4*off16,16+4*off8];self.end=[16+4*off16,16+4*off8,16+4*words];self.g=0
    def vec(self,n,typ='i4',buff=0):
        dt=np.dtype('<'+typ);p=self.pos[buff];end=p+dt.itemsize*n
        need(0<=n<=MAX_VALUES and end<=self.end[buff],"bounded vector")
        self.pos[buff]=end
        return np.frombuffer(self.raw,dtype=dt,count=n,offset=p)
    def integer(self):
        return int(self.vec(1)[0])
    def num(self,limit=MAX_VALUES):
        v=self.integer();need(0<=v<=limit,"count");return v
    def guard(self):
        vals=tuple(int(self.vec(1,kind,i)[0]) for i,kind in enumerate(('u4','u2','u1')))
        need(vals==(self.g,self.g&65535,self.g&255),f"buffer checkpoints mismatch {self.g}: {vals}")
        self.g+=1
    def name(self):
        p=self.pos[2];q=self.raw.find(b'\0',p,min(p+1025,self.end[2]))
        need(q>=p,"unterminated name");self.pos[2]=q+1
        return self.raw[p:q].decode('utf-8','replace')
    def materials(self):
        p=self.end[2]
        need(p+9<=len(self.raw),"material stream length");seq=struct.unpack_from('<I',self.raw,p)[0];p+=4
        need(seq==0,"animated shape unsupported")
        need(self.raw[p]==1,"binary material stream required");p+=1
        nm=struct.unpack_from('<I',self.raw,p)[0];p+=4;need(nm<=20000,"materials count");names=[]
        # Torque MaterialList writes stream string length in a single byte.
        for _ in range(nm):
            need(p<len(self.raw),"material name length");n=self.raw[p];p+=1
            need(p+n<=len(self.raw),"material string bounds");names.append(self.raw[p:p+n].decode('utf-8','replace'));p+=n
        need(p+24*nm==len(self.raw) or p+24*nm<len(self.raw)<=p+24*nm+4,"material records size")
        return names
@dataclass
class _Mesh:
    P:np.ndarray
    N:np.ndarray
    U:np.ndarray
    UV1:np.ndarray
    color:np.ndarray
    primitives:np.ndarray
    indices:np.ndarray
    frames:int
    vertices_per_frame:int

@dataclass
class Shape:
    objects:list
    meshes:list
    materials:list
    names:list
    global_matrices:list
    source_bounds:list

def _decode_mesh(b,typ,prev):
    if typ==4:return None
    need(typ==0,f"unsupported mesh type {typ}")
    b.guard();frames=b.num(1024);mat_frames=b.num(1024);parent=b.integer();need(-1<=parent<len(prev) and (parent<0 or prev[parent] is not None),"mesh parent index")
    b.vec(10)
    p=prev[parent] if parent>=0 else None
    def arr(n,dim,key,typ='f4'):
        if p is None:return b.vec(n*dim,typ).reshape(-1,dim)
        a=getattr(p,key);need(len(a)>=n and a.shape[1]==dim,"shared mesh vertex bounds");return a[:n]
    n=b.num(8000000);P=arr(n,3,'P')
    U=arr(b.num(8000000),2,'U');UV1=arr(b.num(8000000),2,'UV1')
    color=arr(b.num(8000000),1,'color','u4')
    N=arr(n,3,'N')
    if p is None:b.vec(n,'u1',2)
    primitives=b.vec(3*b.num(8000000),'i4').reshape(-1,3)
    ix=b.vec(b.num(20000000),'u4')
    b.vec(b.num(),'u2',1); per=b.num(8000000);flags=b.vec(1,'u4')[0];b.guard()
    need(frames>=1 and (0<per<=n or n==0),"frame vertex count")
    return _Mesh(P,N,U,UV1,color,primitives,ix,frames,per)
def _rotation(q):
    q=q.astype('f8')/32767.
    norm=np.linalg.norm(q)
    if norm<1e-10:return np.eye(3)
    x,y,z,w=q/norm
    # Torque's QuatF->MatrixF uses the right-handed inverse convention, unlike
    # the usual active-rotation formula. Static exported node matrices use it.
    return np.array([[1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)],
                     [2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)],
                     [2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y)]],dtype='f8')
def decode(data):
    b=_Buffers(data)
    N,O,D,S,IF,R,T,SU,SA,SAR,G,OS,DS,TR,DE,M,NA=map(int,b.vec(17))
    need(all(0<=x<=MAX_VALUES for x in (N,O,D,S,IF,R,T,SU,SA,SAR,G,OS,DS,TR,DE,M,NA)),"shape count")
    need(N<=MAX_MESHES and O<=MAX_MESHES and M<=MAX_MESHES and DE<=1024 and NA<=MAX_MESHES*3 and S<=1024,"scene count")
    need(not D and not IF and not R and not T and not SU and not SA and not SAR and not G and not DS and not TR,"unsupported animated/decal shape features")
    b.vec(2);b.guard();bounds=b.vec(11,'f4');need(np.isfinite(bounds).all(),"shape bounds");b.guard()
    nodes=b.vec(N*5).reshape(-1,5);b.guard()
    objects=b.vec(O*6).reshape(-1,6);b.guard()
    b.vec(D*5);b.guard();b.vec(IF*5);b.guard()
    sub_first=b.vec(S*3).reshape(3,-1);b.guard()
    sub_count=b.vec(S*3).reshape(3,-1);b.guard()
    rot=b.vec(N*4,'i2',1).reshape(-1,4);trans=b.vec(N*3,'f4').reshape(-1,3);b.guard()
    b.guard();b.guard()
    b.vec(OS*3);b.guard();b.vec(DS);b.guard();b.vec(TR*2);b.guard()
    details=b.vec(DE*13).reshape(-1,13);b.guard()
    meshes=[]
    for i in range(M):
        typ=b.integer();meshes.append(_decode_mesh(b,typ,meshes))
    b.guard();names=[b.name() for _ in range(NA)];b.guard()
    # Remaining bytes may contain DTS dword padding (0..3) or align words.
    need(all(0<=end-pos<=3 for pos,end in zip(b.pos,b.end)),"unconsumed shape data")
    mats=b.materials();need(np.isfinite(trans).all(),"nonfinite node transform")
    matrices=[None]*N
    def matrix(i,stack=()):
        if i==-1:return np.eye(4)
        need(0<=i<N and i not in stack and len(stack)<64,"node hierarchy cycle or depth")
        if matrices[i] is not None:return matrices[i]
        m=np.eye(4);m[:3,:3]=_rotation(rot[i]);m[:3,3]=trans[i]
        matrices[i]=matrix(int(nodes[i,1]),stack+(i,))@m
        return matrices[i]
    out=[]
    for obj in objects:
        nam,nm,start,node=map(int,obj[:4]);need(0<=nam<len(names) and 0<=nm<=M and 0<=start<=M and start+nm<=M,"object mesh reference")
        # v26 detail order is most detailed first, optional null slots. Only
        # first non-null mesh per object; no duplicated lower detail geometry.
        j=next((k for k in range(start,start+nm) if meshes[k] is not None),None)
        if j is not None:out.append((names[nam],j,matrix(node)))
    for i in range(N):matrix(i)
    return Shape(out,meshes,mats,names,matrices,bounds.tolist())

def load_shape(stream):
    data=stream.read(MAX_BYTES+1);need(len(data)<=MAX_BYTES,"shape byte cap");return decode(data)
def geometry_blocks(shape,selected=None,use_scene=True):
    """Yield (object name, material name, source P,N,U,I) for static meshes.
    Source positions are Torque Z-up metres. Caller converts handedness once.
    """
    for name,i,m in shape.objects:
        if selected and name not in selected:continue
        o=shape.meshes[i]
        n=o.vertices_per_frame
        if n<3:continue
        p=o.P[:n]@m[:3,:3].T+m[:3,3] if use_scene else o.P[:n];norm=o.N[:n]@m[:3,:3].T if use_scene else o.N[:n]
        u=o.U[:n] if len(o.U)>=n else None
        need(np.isfinite(p).all() and np.isfinite(norm).all() and (u is None or np.isfinite(u).all()),"nonfinite selected mesh")
        p=p.astype('f4',copy=False);norm=norm.astype('f4',copy=False)
        for a,count,flags in o.primitives:
            a=int(a);count=int(count);fl=int(flags)&0xffffffff
            need(a>=0 and count>=0,"primitive range")
            if fl&0x20000000:
                need(a+count<=len(o.indices),"indexed primitive bounds");ix=o.indices[a:a+count]
            else:
                need(a+count<=n,"primitive vertex bounds");ix=np.arange(a,a+count,dtype='u4')
            if len(ix)<3:continue
            kind=fl>>30
            if kind==0:
                need(len(ix)%3==0,"triangle element count");I=ix.reshape(-1,3)
            elif kind==1:
                I=np.stack([ix[:-2],ix[1:-1],ix[2:]],axis=1)
                I[1::2]=I[1::2][:,[1,0,2]]
            elif kind==2:I=np.stack([np.full(len(ix)-2,ix[0],dtype='u4'),ix[1:-1],ix[2:]],axis=1)
            else:raise ValueError("DTS: unknown primitive")
            need(int(np.max(I))<n,"triangle index")
            k=fl&0x0fffffff
            if fl&0x10000000:mat=name
            else:
                need(k<len(shape.materials),"material index");mat=shape.materials[k]
            # Locked first rest frame, UV0 unchanged; all positions/normals
            # carry the original object transform.
            yield name,mat,p,norm,u,I

def read_dts(path,selected,palette,seen,notes,body_wheels):
    from web_archive import open_data, data_size
    from autoport_geometry import (Mesh, finite, weld, weld_source, normals,
                                   paint_material, collapse_opaque_glass, RAW_TRI_LIMIT)
    need(data_size(path)<=MAX_BYTES,"shape byte cap")
    with open_data(path) as source:shape=load_shape(source)
    chosen={}
    total=0;mesh_count=0;out=[]
    for name in set(n for n,_,_ in shape.objects):
        if (selected and name not in selected) or name in seen:continue
        chosen[name]=selected.get(name,'')
    if not chosen:return [],{'file':path.name,'source_up_axis':'Z_UP','unit_meter':1.,'selected_raw_triangles':0,'material_blocks':0,'geometry_format':'DTS v26'}
    # BeamNG flexbodies use mesh-local geometry. Alternate body styles can be
    # placed apart for editing in DTS hierarchy; the flexbody mounts directly
    # by its JBeam nodes. Standalone (unselected) shapes use scene transforms.
    for name,mat,p,n,u,I in geometry_blocks(shape,chosen,use_scene=not bool(selected)):
        wheel=name in body_wheels
        # Torque faces are clockwise relative to its authored normals. The
        # target basis [-x,z,y] has determinant +1, so flip once here.
        I=I[:,[0,2,1]]
        total+=len(I);need(total<=RAW_TRI_LIMIT,"selected triangle cap")
        # Work only on vertices referenced by this material primitive, not
        # a whole multimaterial mesh for each material.
        unique,inv=np.unique(I,return_inverse=True)
        I=inv.reshape(-1,3).astype('u4')
        P=p[unique][:,[0,2,1]];P[:,0]*=-1
        N=n[unique][:,[0,2,1]];N[:,0]*=-1
        # Torque textures use top-left V; MaterialPalette samples DAE bottom-left.
        U=u[unique].copy() if u is not None else None
        if U is not None:U[:,1]=1-U[:,1]
        need(finite(P) and finite(N),"selected geometry range")
        paired=re.sub(r'([_.-](?:glass|cover))(?=[_.-]|$)','',name,flags=re.I)
        if paired!=name and paired in selected and palette.should_omit_surface(mat,name):
            notes.add('Paired transparent lamp cover omitted; SCAR v1 has no alpha');continue
        if U is not None:
            vis=palette.alpha_visibility(mat,U)
            if vis is not None and not np.all(vis):
                UV=U[I];candidate=np.flatnonzero(~vis[I].any(1)&(np.ptp(UV,axis=1).max(1)<=.05))
                if len(candidate):
                    T=UV[candidate];mid=np.stack(((T[:,0]+T[:,1])*.5,(T[:,1]+T[:,2])*.5,(T[:,2]+T[:,0])*.5,T.mean(1)),axis=1)
                    probe=palette.alpha_visibility(mat,mid.reshape(-1,2))
                    gone=candidate[~probe.reshape(-1,4).any(1)] if probe is not None else []
                    if 0<len(gone)<len(I):
                        keep=np.ones(len(I),dtype=bool);keep[gone]=False;I=I[keep]
                        notes.add('Fully transparent source alpha-test microfaces omitted conservatively')
        C=palette.colors(mat,U,name,[.58,.58,.58],len(P))
        textured=bool(U is not None and palette.has_texture(mat))
        smooth=paint_material(mat) or 'glass' in mat.lower() or wheel
        lamp_uv=[] if mat.casefold() in getattr(palette,'lamp_aliases',()) and not wheel else None
        if paint_material(mat) and not wheel:r=weld(P,N,C,I)
        else:r=weld_source(P,N,C,I,U,textured=textured,smooth=smooth,lamp_uv_out=lamp_uv)
        if r:
            mesh=Mesh(name,chosen[name],mat,*r,wheel)
            if lamp_uv:mesh.source_lamp_uv=lamp_uv[0];mesh.lamp_corner_uv=lamp_uv[1]
            out.append(mesh);mesh_count+=1
    seen.update(m.name for m in out)
    notes.add('Static DTS v26 flexbody rest geometry; no DTS animation or scripts executed')
    return collapse_opaque_glass(out,notes),{'file':path.name,'source_up_axis':'Z_UP','unit_meter':1.,'selected_raw_triangles':total,'material_blocks':mesh_count,'geometry_format':'DTS v26','source_objects':len(shape.objects),'source_materials':len(shape.materials)}
