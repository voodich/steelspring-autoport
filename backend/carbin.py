#!/usr/bin/env python3
"""Offline, data-only static mesh importer with strict limits. See tools/README.md."""
import argparse, json, math, pathlib, struct, sys, xml.etree.ElementTree as ET
from web_archive import data_size,read_data
from procedural import procedural_mesh, procedural_rig, dot, cross, unit, vsub

VERSION=1; HEADER=struct.Struct('<4s6I')
MAX_NODES=4096;MAX_BEAMS=131072;MAX_WHEELS=16;MAX_VERTS=250000;MAX_INDEX=1500000
FORMATS={'nodes':struct.Struct('<4fI'),'beams':struct.Struct('<2I4f'),'wheels':struct.Struct('<I7fI'),'verts':struct.Struct('<9f4I4f'),'indices':struct.Struct('<I')}
class FormatError(ValueError):pass
def require(x,msg):
    if not x:raise FormatError(msg)
def finite(values):
    return all(math.isfinite(x) for x in values)
def capfile(path,limit):
    require(path.is_file() and data_size(path)<=limit,'file absent or too large')
    return read_data(path)
def vector(seq,n=3,limit=1e5):
    require(isinstance(seq,(list,tuple)) and len(seq)==n,'vector size')
    x=tuple(float(a) for a in seq)
    require(finite(x) and all(abs(a)<=limit for a in x),'invalid vector')
    return x
def normalized(a):
    require(dot(a,a)>1e-14,'zero normal')
    return unit(a)
def matmul(a,b):
    return [sum(a[r*4+k]*b[k*4+c] for k in range(4)) for r in range(4) for c in range(4)]
IDENT=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]
def matrix_colmajor(values):
    v=vector(values,16)
    return [v[c*4+r] for r in range(4) for c in range(4)]
def translate(v):
    m=IDENT[:];m[3],m[7],m[11]=v;return m
def scale(v):
    m=IDENT[:];m[0],m[5],m[10]=v;return m
def quat(q):
    x,y,z,w=vector(q,4);n=x*x+y*y+z*z+w*w
    require(n>1e-12,'zero quaternion')
    k=2/n
    return [1-k*(y*y+z*z),k*(x*y-z*w),k*(x*z+y*w),0,k*(x*y+z*w),1-k*(x*x+z*z),k*(y*z-x*w),0,k*(x*z-y*w),k*(y*z+x*w),1-k*(x*x+y*y),0,0,0,0,1]
def axisangle(v):
    x,y,z=normalized(v[:3]);a=math.radians(v[3])/2;b=math.sin(a);return quat((x*b,y*b,z*b,math.cos(a)))
def point(m,v):
    x,y,z=v
    q=tuple(m[r*4]*x+m[r*4+1]*y+m[r*4+2]*z+m[r*4+3] for r in range(4))
    require(abs(q[3]-1)<1e-4,'non-affine transform')
    return vector(q[:3])
def normal(m,n):
    a=tuple(m[k] for k in (0,4,8));b=tuple(m[k] for k in (1,5,9));c=tuple(m[k] for k in (2,6,10));co=[cross(b,c),cross(c,a),cross(a,b)];det=dot(a,co[0])
    require(abs(det)>1e-10,'singular transform')
    return normalized(tuple(sum(n[j]*co[j][k] for j in range(3))/det for k in range(3)))
def is_mirrored(m):
    return dot(tuple(m[k] for k in (0,4,8)),cross(tuple(m[k] for k in (1,5,9)),tuple(m[k] for k in (2,6,10))))<0
def face_normal(a,b,c):
    v=cross(vsub(b,a),vsub(c,a));return None if dot(v,v)<1e-14 else unit(v)
def triangles_poly(points,ref):
    # Deterministic ear clipping on the dominant plane. No fan fill across concave boundaries.
    require(3<=len(ref)<=1024,'polygon size unsupported')
    ps=[points[i] for i in ref]
    n=[0.,0.,0.]
    for p,q in zip(ps,ps[1:]+ps[:1]):
        n[0]+=(p[1]-q[1])*(p[2]+q[2]);n[1]+=(p[2]-q[2])*(p[0]+q[0]);n[2]+=(p[0]-q[0])*(p[1]+q[1])
    i=max(range(3),key=lambda j:abs(n[j]));require(abs(n[i])>1e-9,'zero polygon area');u,v=[k for k in range(3) if k!=i];plane=[(p[u],p[v]) for p in ps]
    def side(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    area=sum(x[0]*y[1]-x[1]*y[0] for x,y in zip(plane,plane[1:]+plane[:1]));require(abs(area)>1e-10,'degenerate polygon')
    s=1 if area>0 else -1;live=list(range(len(ps)));out=[]
    while len(live)>3:
        ok=False
        for j,b in enumerate(live):
            a,c=live[j-1],live[(j+1)%len(live)]
            if side(plane[a],plane[b],plane[c])*s<=1e-10:continue
            if any(min(side(plane[a],plane[b],plane[d])*s,side(plane[b],plane[c],plane[d])*s,side(plane[c],plane[a],plane[d])*s)>=-1e-10 for d in live if d not in (a,b,c)):continue
            out.append((a,b,c));del live[j];ok=True;break
        require(ok,'non-simple polygon or collinear duplicate')
    out.append(tuple(live));return out
class Mesh:
    def __init__(self):self.vertices=[];self.indices=[]
    def triangle(self,positions,normals=None,colors=None,transform=IDENT):
        p=[point(transform,x) for x in positions]
        if is_mirrored(transform):p=[p[0],p[2],p[1]];normals=[normals[0],normals[2],normals[1]] if normals else None;colors=[colors[0],colors[2],colors[1]] if colors else None
        nf=face_normal(*p)
        if nf is None:return
        require(len(self.vertices)+3<=MAX_VERTS,'mesh vertex limit')
        for i,k in enumerate(p):
            no=normal(transform,normals[i]) if normals and normals[i] is not None else nf
            color=colors[i] if colors else (.7,.7,.7)
            require(all(0<=a<=1 for a in color),'vertex color range')
            self.indices.append(len(self.vertices));self.vertices.append((k,no,color))
def parse_obj(path):
    data=capfile(path,64*1024*1024).decode('utf-8-sig');verts=[];norms=[];cs=[];m=Mesh()
    def idx(x,count):
        i=int(x); i=i-1 if i>0 else count+i
        require(0<=i<count,'OBJ index out of bounds');return i
    for line in data.splitlines():
        bits=line.split('#',1)[0].split()
        if not bits:continue
        command,values=bits[0],bits[1:]
        if command=='v':
            require(len(verts)<MAX_VERTS and len(values) in (3,4,6,7),'OBJ vertex limit/format')
            verts.append(vector([float(x) for x in values[:3]]));cs.append(vector([float(x) for x in values[-3:]]) if len(values)>=6 else (.7,.7,.7))
        elif command=='vn':
            norms.append(normalized(vector(tuple(map(float,values[:3])))))
        elif command=='f':
            vs=[x.split('/') for x in values];require(all(1<=len(x)<=3 and x[0] for x in vs),'OBJ face fields')
            vv=[idx(x[0],len(verts)) for x in vs]
            for a,b,c in triangles_poly(verts,vv):
                chosen=(a,b,c)
                m.triangle([verts[vv[i]] for i in chosen], [norms[idx(vs[i][2],len(norms))] if len(vs[i])==3 and vs[i][2] else None for i in chosen],[cs[vv[i]] for i in chosen])
    require(m.indices,'no triangles in OBJ');return (m.vertices,m.indices)
def parse_glb(path):
    data=capfile(path,128*1024*1024);require(len(data)>=20,'short GLB')
    magic,version,size=struct.unpack_from('<4s2I',data);require((magic,version,size)==(b'glTF',2,len(data)),'GLB header')
    chunks={};i=12
    while i<len(data):
        require(i+8<=len(data),'truncated GLB');n,k=struct.unpack_from('<I4s',data,i);i+=8
        require(n%4==0 and i+n<=len(data) and k not in chunks,'GLB chunk bounds/order')
        chunks[k]=data[i:i+n];i+=n
    require(b'JSON' in chunks and b'BIN\0' in chunks,'embedded GLB bin required')
    j=json.loads(chunks[b'JSON'].decode('utf-8'));blob=chunks[b'BIN\0']; b=j.get('buffers',[])
    require(len(b)==1 and 'uri' not in b[0] and 0<=b[0]['byteLength']<=len(blob)<=b[0]['byteLength']+3,'external buffers not supported')
    require(j.get('asset',{}).get('version','').split('.')[0]=='2' and not j.get('extensionsRequired'),'GLB extensions not supported')
    mm=Mesh();cached={}
    def accessor(no,role):
        require(isinstance(no,int) and 0<=no<len(j['accessors']),'accessor index')
        if (no,role) in cached:return cached[no,role]
        a=j['accessors'][no];require('sparse' not in a and 'bufferView' in a,'sparse or empty accessor unsupported')
        view=j['bufferViews'][a['bufferView']];ct=a['componentType'];t=a['type'];allowed={5126:('f',4),5121:('B',1),5123:('H',2),5125:('I',4),5120:('b',1),5122:('h',2)}
        ar={'SCALAR':1,'VEC3':3,'VEC4':4};require(ct in allowed and t in ar,'accessor type unsupported')
        require(role!='idx' or (ct in (5121,5123,5125) and t=='SCALAR' and not a.get('normalized')),'index accessor format')
        require(role not in ('pos','normal') or (t=='VEC3' and ct==5126),'position/normal must be FLOAT VEC3')
        require(role!='color' or (t in ('VEC3','VEC4') and (ct==5126 or (ct in (5121,5123) and a.get('normalized')))),'unsupported vertex color type')
        char,w=allowed[ct];fm=struct.Struct('<'+char*ar[t]);stride=view.get('byteStride',fm.size);count=a['count'];offset=view.get('byteOffset',0);ab=a.get('byteOffset',0);length=view['byteLength']
        require(view['buffer']==0 and isinstance(count,int) and 0<count<=(MAX_INDEX if role=='idx' else MAX_VERTS) and stride>=fm.size and 0<=offset<=len(blob) and 0<=length<=len(blob)-offset and ab>=0 and ab+(count-1)*stride+fm.size<=length,'GLB bounds')
        out=[fm.unpack_from(blob,offset+ab+q*stride) for q in range(count)]
        if a.get('normalized') and ct!=5126:
            maxv={5120:127,5121:255,5122:32767,5123:65535,5125:2**32-1}[ct];out=[tuple(max(-1,v/maxv) for v in x) for x in out]
        if role=='idx':out=[q[0] for q in out]
        else:
            out=[vector(q[:3]) for q in out];require(all(finite(q) for q in out),'non-finite asset')
        cached[no,role]=out;return out
    def mesh(idx,transform):
        require(0<=idx<len(j.get('meshes',[])),'mesh index')
        for p in j['meshes'][idx]['primitives']:
            require(p.get('mode',4)==4 and not p.get('extensions') and not p.get('targets'),'triangles only; no compressed/morph meshes')
            attrs=p['attributes'];pos=accessor(attrs['POSITION'],'pos');nn=accessor(attrs['NORMAL'],'normal') if 'NORMAL' in attrs else None;cc=accessor(attrs['COLOR_0'],'color') if 'COLOR_0' in attrs else None
            inds=accessor(p['indices'],'idx') if 'indices' in p else list(range(len(pos)))
            require((nn is None or len(nn)==len(pos)) and (cc is None or len(cc)==len(pos)) and len(inds)%3==0 and min(inds)>=0 and max(inds)<len(pos),'GLB mesh indices')
            factor=(1.,1.,1.) if cc else (.7,.7,.7)
            if 'material'in p:
                factor=vector(j['materials'][p['material']].get('pbrMetallicRoughness',{}).get('baseColorFactor',[1,1,1,1])[:3])
            for k in range(0,len(inds),3):
                ii=inds[k:k+3];colors=[tuple(a*b for a,b in zip(cc[q],factor)) if cc else factor for q in ii]
                mm.triangle([pos[q] for q in ii],[nn[q] for q in ii] if nn else None,colors,transform)
    def visit(i,parent,active):
        require(0<=i<len(j.get('nodes',[])) and i not in active and len(active)<64,'GLB node hierarchy')
        n=j['nodes'][i]; require('skin' not in n and 'weights' not in n,'static mesh only')
        m=matrix_colmajor(n['matrix']) if 'matrix'in n else matmul(translate(vector(n.get('translation',[0,0,0]))),matmul(quat(n.get('rotation',[0,0,0,1])),scale(vector(n.get('scale',[1,1,1])))))
        world=matmul(parent,m)
        if 'mesh'in n:mesh(n['mesh'],world)
        for k in n.get('children',[]):visit(k,world,active|{i})
    if j.get('nodes'):
        if 'scenes' in j:
            scene=j['scenes'][j.get('scene',0)];roots=scene['nodes']
        else:
            children={i for n in j['nodes'] for i in n.get('children',[])};roots=[i for i in range(len(j['nodes'])) if i not in children]
        for root in roots:visit(root,IDENT,set())
    else:
        for i in range(len(j.get('meshes',[]))):mesh(i,IDENT)
    require(mm.indices,'no triangles in GLB');return mm.vertices,mm.indices
def parse_dae(path):
    raw=capfile(path,96*1024*1024)
    require(b'<!DOCTYPE' not in raw.upper() and b'<!ENTITY' not in raw.upper(),'DOCTYPE/entities forbidden')
    root=ET.fromstring(raw);n={'c':root.tag[1:].split('}')[0]} if root.tag.startswith('{') else {'c':''}
    q=lambda e,p:e.findall(p,n)
    unitstr=root.find('c:asset/c:unit',n);measure=float(unitstr.get('meter','1')) if unitstr is not None else 1.0; require(math.isfinite(measure) and .000001<=measure<=1000,'bad COLLADA unit')
    up=root.findtext('c:asset/c:up_axis','Y_UP',n)
    rotation={'Y_UP':IDENT,'Z_UP':[1,0,0,0,0,0,1,0,0,-1,0,0,0,0,0,1],'X_UP':[0,-1,0,0,1,0,0,0,0,0,1,0,0,0,0,1]}
    require(up in rotation,'up axis');base=matmul(scale((measure,)*3),rotation[up]);mesh=Mesh()
    geos={e.get('id'):e.find('c:mesh',n) for e in q(root,'.//c:geometry')};sceneids={e.get('id'):e for e in q(root,'.//c:visual_scene')}
    def local(s):require(s.startswith('#') and len(s)>1,'external URI unsupported');return s[1:]
    def emit(id,transform):
        require(id in geos and geos[id] is not None,'missing mesh geometry');g=geos[id];sources={}
        for src in q(g,'c:source'):
            fa=src.find('c:float_array',n);acc=src.find('c:technique_common/c:accessor',n)
            require(fa is not None and acc is not None and local(acc.get('source'))==fa.get('id'),'unsupported source')
            vals=list(map(float,(fa.text or '').split()));stride=int(acc.get('stride','1'));offset=int(acc.get('offset','0'));count=int(acc.get('count'));require(len(vals)==int(fa.get('count')) and finite(vals) and 0<=offset<=len(vals) and 1<=stride<=16 and 0<count<=MAX_VERTS and offset+count*stride<=len(vals),'COLLADA source bounds')
            sources[src.get('id')]=[tuple(vals[offset+i*stride:offset+i*stride+stride]) for i in range(count)]
        vertices={}
        for v in q(g,'c:vertices'):
            inp={i.get('semantic'):local(i.get('source')) for i in q(v,'c:input')}
            require('POSITION' in inp,'missing vertex position');vertices[v.get('id')]=inp
        for p in list(g):
            name=p.tag.split('}')[-1]
            if name in ('polygons','lines','linestrips','tristrips','trifans'):raise FormatError('DAE triangles/polylist only')
            if name not in ('triangles','polylist'):continue
            ins=q(p,'c:input');stride=1+max(int(i.get('offset','0')) for i in ins);require(1<=stride<=12,'DAE index stride')
            attrs={}
            for i in ins:
                if i.get('set','0')!='0':continue
                sem=i.get('semantic');source=local(i.get('source'));idx=int(i.get('offset','0'))
                if sem=='VERTEX':
                    attrs.update({k:(sources[z],idx) for k,z in vertices[source].items() if k in ('POSITION','NORMAL','COLOR')})
                elif sem in ('POSITION','NORMAL','COLOR'):attrs[sem]=(sources[source],idx)
            require('POSITION'in attrs,'DAE position')
            data=list(map(int,' '.join(x.text or '' for x in q(p,'c:p')).split()));count=int(p.get('count'));counts=[3]*count if name=='triangles' else list(map(int,p.findtext('c:vcount','',n).split()))
            require(count==len(counts) and all(3<=k<=1024 for k in counts) and len(data)==sum(counts)*stride and len(data)<=MAX_INDEX*12,'DAE index size')
            off=0
            for cnt in counts:
                rr=[data[off+i*stride:off+(i+1)*stride] for i in range(cnt)];off+=cnt*stride
                def attrib(k,default=None):
                    if k not in attrs:return default
                    values,ix=attrs[k];require(all(0<=row[ix]<len(values) and len(values[row[ix]])>=3 for row in rr),'DAE index bounds')
                    return [vector(values[row[ix]][:3]) for row in rr]
                P=attrib('POSITION');N=attrib('NORMAL');C=attrib('COLOR',[(.7,.7,.7)]*cnt)
                for a,b,c in triangles_poly(P,list(range(cnt))):
                    inds=(a,b,c);mesh.triangle([P[i] for i in inds],[N[i] for i in inds] if N else None,[C[i] for i in inds],transform)
    def visit(node,parent,depth):
        require(depth<64,'COLLADA hierarchy depth');m=IDENT[:]
        for e in list(node):
            tag=e.tag.split('}')[-1]
            if tag in ('lookat','skew','instance_controller','instance_node'):raise FormatError('unsupported COLLADA transform/controller/instancing')
            if tag not in ('translate','rotate','scale','matrix'):continue
            nums=list(map(float,(e.text or '').split()))
            t=translate(vector(nums)) if tag=='translate' else scale(vector(nums)) if tag=='scale' else axisangle(vector(nums,4)) if tag=='rotate' else matrix_colmajor(nums)
            m=matmul(m,t)
        full=matmul(parent,m)
        for g in q(node,'c:instance_geometry'):emit(local(g.get('url')),full)
        for child in q(node,'c:node'):visit(child,full,depth+1)
    vs=root.find('c:scene/c:instance_visual_scene',n)
    if vs is not None:
        ss=sceneids[local(vs.get('url'))]
        for node in q(ss,'c:node'):visit(node,base,0)
    elif sceneids:
        ss=next(iter(sceneids.values()))
        for node in q(ss,'c:node'):visit(node,base,0)
    else:
        for id in geos:emit(id,base)
    require(mesh.indices,'no triangles in DAE');return mesh.vertices,mesh.indices
def bind(verts,rig):
    ps=[vector(n['pos']) for n in rig['nodes']]
    out=[]
    for row in verts:
        p,n,c=row[:3]
        # Procedurally tagged panels bind to their own node island. Body cannot
        # stretch into detached nodes. Generic imported meshes keep nearest node binding.
        candidates=[(i,q) for i,q in enumerate(ps) if len(row)==3 or (rig['nodes'][i]['zone']==4)==bool(row[3])]
        dd=[(dot(vsub(p,q),vsub(p,q)),i) for i,q in candidates]
        near=sorted(dd)[:min(4,len(ps))]
        require(near,'rig has no nodes')
        # Inverse-distance-squared with centimetre regularization; exact node -> exact bind.
        if near[0][0]<1e-10:near=[near[0]]
        v=[1/max(.0001,d) for d,i in near];tot=sum(v)
        ii=[i for d,i in near]; ww=[q/tot for q in v];while_missing=4-len(ii)
        out.append((vector(p),normalized(vector(n)),vector(c),tuple(ii+[ii[0]]*while_missing),tuple(ww+[0.0]*while_missing)))
    return out
def binary(rig,verts,inds):
    require(rig.get('version')==VERSION and 1<=len(rig['nodes'])<=MAX_NODES and len(rig['beams'])<=MAX_BEAMS and len(rig['wheels'])<=MAX_WHEELS and 1<=len(verts)<=MAX_VERTS and 3<=len(inds)<=MAX_INDEX and len(inds)%3==0,'rig counts/version')
    n=len(rig['nodes']);out=bytearray(HEADER.pack(b'SCAR',VERSION,n,len(rig['beams']),len(rig['wheels']),len(verts),len(inds)))
    for a in rig['nodes']:
        mass=float(a['mass']);zone=int(a['zone']);require(math.isfinite(mass) and .001<=mass<=10000 and 0<=zone<=4,'rig node')
        out.extend(FORMATS['nodes'].pack(*vector(a['pos']),mass,zone))
    for b in rig['beams']:
        a,z=int(b['a']),int(b['b']);vals=tuple(float(b[x]) for x in ('spring','damping','yield','strength'))
        require(0<=a<n and 0<=z<n and a!=z and finite(vals) and 0<vals[0]<=1e9 and 0<=vals[1]<=1e7 and .001<=vals[2]<vals[3]<=8 and dot(vsub(rig['nodes'][a]['pos'],rig['nodes'][z]['pos']),vsub(rig['nodes'][a]['pos'],rig['nodes'][z]['pos']))>1e-9,'rig beam')
        out.extend(FORMATS['beams'].pack(a,z,*vals))
    for w in rig['wheels']:
        vals=tuple(float(w[x]) for x in ('radius','width','spring','damping'));anchor=int(w['anchor']); flags=int(bool(w['steer']))|int(bool(w['drive']))*2
        require(0<=anchor<n and finite(vals) and .01<=vals[0]<=10 and .01<=vals[1]<=10 and 1<=vals[2]<=1e8 and 0<=vals[3]<=1e7,'wheel')
        out.extend(FORMATS['wheels'].pack(anchor,*vector(w['offset']),*vals,flags))
    for p,nm,c,nn,ww in verts:
        require(all(0<=i<n for i in nn) and all(0<=w<=1 for w in ww) and abs(sum(ww)-1)<1e-4 and all(0<=f<=1 for f in c),'skin weights/colors')
        out.extend(FORMATS['verts'].pack(*p,*nm,*c,*nn,*ww))
    require(all(isinstance(i,int) and 0<=i<len(verts) for i in inds),'bad triangle index')
    out.extend(struct.pack('<'+'I'*len(inds),*inds))
    return bytes(out)
def generated_paths(base):
    return base/'assets_raw/test_rig.json',base/'app/src/main/assets/testcar.carbin',base/'src/assets/embedded_rig.inc'
def generate(base):
    cfg,out,inc=generated_paths(base);rig=procedural_rig();verts,inds=procedural_mesh();blob=binary(rig,bind(verts,rig),inds)
    for p in (cfg,out,inc):p.parent.mkdir(parents=True,exist_ok=True)
    cfg.write_text(json.dumps(rig,indent=2),encoding='utf-8')
    out.write_bytes(blob)
    lines=[','.join('0x%02x'%x for x in blob[i:i+24])+',' for i in range(0,len(blob),24)]
    inc.write_text('// Generated by tools/carbin.py generate; do not edit.\n'+'\n'.join(lines)+'\n',encoding='ascii')
    print(f'{len(rig["nodes"])} nodes, {len(rig["beams"])} beams, {len(rig["wheels"])} wheels, {len(verts)} vertices / {len(inds)//3} triangles, {len(blob)} bytes SCAR v1')
def main():
    parser=argparse.ArgumentParser(description=__doc__);cmd=parser.add_subparsers(dest='cmd',required=True)
    gen=cmd.add_parser('generate');gen.add_argument('--root',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1])
    con=cmd.add_parser('convert');con.add_argument('mesh',type=pathlib.Path);con.add_argument('rig',type=pathlib.Path);con.add_argument('output',type=pathlib.Path);con.add_argument('--fit-rig',action='store_true');con.add_argument('--scale',type=float,default=1.0)
    opt=parser.parse_args()
    if opt.cmd=='generate':generate(opt.root);return
    rig=json.loads(capfile(opt.rig,32*1024*1024).decode('utf-8-sig'));source=opt.mesh.suffix.lower();require(source in ('.glb','.obj','.dae'),'supported mesh formats: GLB, OBJ, DAE')
    verts,inds={'.glb':parse_glb,'.obj':parse_obj,'.dae':parse_dae}[source](opt.mesh)
    require(math.isfinite(opt.scale) and .00001<=opt.scale<=10000,'scale')
    if opt.fit_rig:
        size=[max(v[0][k] for v in verts)-min(v[0][k] for v in verts) for k in range(3)]
        target=[1.80,.99,4.14];fact=min(b/a for a,b in zip(size,target) if a>1e-7)*opt.scale
        lo=[min(v[0][k] for v in verts) for k in range(3)];hi=[max(v[0][k] for v in verts) for k in range(3)];center=[(a+b)/2 for a,b in zip(lo,hi)];center[1]=lo[1]
        verts=[(tuple((p[k]-center[k])*fact+(.23 if k==1 else 0) for k in range(3)),n,c) for p,n,c in verts]
    elif opt.scale!=1:
        verts=[(tuple(x*opt.scale for x in p),n,c) for p,n,c in verts]
    raw=binary(rig,bind(verts,rig),inds);opt.output.parent.mkdir(exist_ok=True,parents=True);opt.output.write_bytes(raw)
    print(f'{len(verts)} vertices / {len(inds)//3} triangles, {len(raw)} bytes -> {opt.output.name}')
if __name__=='__main__':
    try:main()
    except (FormatError,struct.error,UnicodeError,ET.ParseError,TypeError,KeyError,IndexError,ValueError,AttributeError,OSError) as exc:print('Conversion rejected:',exc,file=sys.stderr);sys.exit(2)
