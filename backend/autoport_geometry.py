"""AutoPort's bounded static geometry adapter. Only local source data is read."""
from __future__ import annotations
from dataclasses import dataclass
import collections,math,os,pathlib,re,struct,subprocess
import numpy as np
from web_archive import open_data
from lxml import etree as ET
from PIL import Image,ImageFile
from carbin import parse_obj,parse_glb,triangles_poly,axisangle
Image.MAX_IMAGE_PIXELS=64*1024*1024
RAW_TRI_LIMIT=2_000_000
RAW_VERTEX_LIMIT=900_000
class GeometryError(ValueError): pass
@dataclass
class Mesh:
    name:str
    part:str
    material:str
    P:np.ndarray
    N:np.ndarray
    C:np.ndarray
    I:np.ndarray
    wheel:bool=False
def need(test,msg):
    if not test:raise GeometryError(msg)
def finite(a):
    return np.isfinite(a).all() and (not len(a) or float(np.max(np.abs(a)))<1e6)
def unit_norm(n):
    n=np.asarray(n,dtype='f4');l=np.linalg.norm(n,axis=1)
    n=n/np.maximum(l,1e-10)[:,None];n[l<1e-8]=[0,1,0];return n
def transform(P,N,M):
    A=M[:3,:3]
    need(abs(np.linalg.det(A))>1e-12,'singular DAE transform')
    Q=P@A.T+M[:3,3]
    Q=Q.astype('f4')
    NN=unit_norm(N@np.linalg.inv(A)) if N is not None else None
    return Q,NN
def normals(P,I):
    tri=P[I];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    out=np.zeros_like(P)
    for k in range(3):np.add.at(out,I[:,k],n)
    return unit_norm(out)
def clean_mesh(P,N,C,I):
    I=np.asarray(I,dtype='u4').reshape(-1,3)
    need(len(P) and len(I) and len(P)==len(C) and finite(P) and finite(C),'invalid geometry arrays')
    need(int(I.max())<len(P),'indices out of bounds')
    tri=P[I]
    ok=(I[:,0]!=I[:,1])&(I[:,1]!=I[:,2])&(I[:,2]!=I[:,0])
    ok &= np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)>1e-10
    I=I[ok]
    if not len(I):return None
    if N is None:N=normals(P,I)
    need(len(P)==len(N) and finite(N),'invalid normals')
    used,inv=np.unique(I,return_inverse=True)
    return (P[used].astype('f4'),unit_norm(N[used]),C[used].clip(0,1).astype('f4'),inv.reshape(-1,3).astype('u4'))
def coord_key(P,N,C):return np.column_stack((P.round(5),N.round(3),C.round(3)))
def weld(P,N,C,I):
    _,keep,inv=np.unique(coord_key(P,N,C),axis=0,return_index=True,return_inverse=True)
    return clean_mesh(P[keep],N[keep],C[keep],inv[I])
def paint_material(material):
    return any(k in material.lower() for k in ('paint','body_color','bodycolour'))


def weld_source(P,N,C,I,U=None,*,textured=False,smooth=False,lamp_uv_out=None):
    """Weld exporter splits by exact spatial position and retained UV seams.
    Only average source normals within a coherent smoothing cluster; hard
    creases/opposite faces stay split. Unlike spatial LOD clustering, vertex
    positions stay on their original source points."""
    P=np.asarray(P,dtype='f4');N=unit_norm(np.asarray(N,dtype='f4')) if N is not None else normals(P,I)
    C=np.asarray(C,dtype='f4');I=np.asarray(I,dtype='u4').reshape(-1,3)
    keys=[P.round(5)]
    if textured and U is not None:
        U=np.asarray(U,dtype='f4');need(len(U)==len(P) and finite(U),'invalid UV seam data')
        keys.append(U.round(5))
    _,_,base=np.unique(np.column_stack(keys),axis=0,return_index=True,return_inverse=True)
    count=int(base.max())+1
    nsum=np.column_stack([np.bincount(base,weights=N[:,j],minlength=count) for j in range(3)])
    av=unit_norm(nsum)
    agreement=np.sum(N*av[base],axis=1);low=np.ones(count,'f4');np.minimum.at(low,base,agreement)
    # Split only groups whose source normals disagree. Avoid arbitrary
    # quantization of every exported smooth normal.
    split=low[base] < (.55 if smooth else .78)
    nk=np.where(split[:,None],np.rint(N*4),0).astype('i4')
    _,chosen,rev=np.unique(np.column_stack((base,nk)),axis=0,return_index=True,return_inverse=True)
    tot=len(chosen);occ=np.bincount(rev,minlength=tot)
    Nsum=np.column_stack([np.bincount(rev,weights=N[:,j],minlength=tot) for j in range(3)])
    NN=unit_norm(Nsum);bad=np.linalg.norm(Nsum,axis=1)<1e-8;NN[bad]=N[chosen[bad]]
    CC=np.column_stack([np.bincount(rev,weights=C[:,j],minlength=tot)/occ for j in range(3)]).astype('f4')
    rr=clean_mesh(P[chosen],NN,CC,rev[I])
    if lamp_uv_out is not None and rr is not None and U is not None:
        Q=P[chosen];T=rev[I];pts=Q[T];keep=(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,2]!=T[:,0]);keep &= np.linalg.norm(np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]),axis=1)>1e-10
        used=np.unique(T[keep]);need(np.array_equal(Q[used].astype('f4'),rr[0]),'Lamp UV inconsistent with source weld')
        lamp_uv_out.append(U[chosen[used]].astype('f4'))
        lamp_uv_out.append(U[I[keep]].astype('f4'))  # independent face-corner sidecar; no render/rig re-weld
    return rr

from autoport_materials import MaterialPalette,safe_texture_ref
def read_dae(path,selected,palette,seen,notes,body_wheels,flex_references=None,explicit_mounts=None):
    # Stream and retain only source geometry selected by the original exact
    # node/geometry identifiers. Material libraries and scene transforms survive.
    from dae_stream import selected_root
    root,_=selected_root(path,selected,seen);ns=('{'+root.nsmap.get(None)+'}') if root.nsmap.get(None) else ''
    need(root.tag.split('}')[-1]=='COLLADA','not COLLADA')
    palette.register_dae_materials(root,ns,path)
    up=root.findtext(ns+'asset/'+ns+'up_axis') or 'Y_UP';unit=root.find(ns+'asset/'+ns+'unit')
    meter=float(unit.get('meter','1')) if unit is not None else 1.
    need(math.isfinite(meter) and .000001<=meter<=1000,'bad DAE asset unit')
    # BeamNG uses Z-up metres with +Y toward rear. Adopt SteelSpring Y-up -Z nose.
    matrices={'Z_UP':np.array([[-1,0,0],[0,0,1],[0,1,0]],'f8'),'Y_UP':np.eye(3),'X_UP':np.array([[0,-1,0],[1,0,0],[0,0,1]],'f8')}
    need(up in matrices,'unsupported DAE up axis')
    basis=np.eye(4);basis[:3,:3]=matrices[up]*meter
    geos={e.get('id'):e for e in root.findall('.//'+ns+'geometry')}
    need(len(geos)<=20000,'DAE geometry count cap')
    materials={e.get('id'):e.get('name') or e.get('id') for e in root.findall('.//'+ns+'library_materials/'+ns+'material')}
    effects={e.get('id'):e for e in root.findall('.//'+ns+'library_effects/'+ns+'effect')}
    default={}
    for e in root.findall('.//'+ns+'library_materials/'+ns+'material'):
        q=e.find(ns+'instance_effect')
        if q is None:continue
        ef=effects.get((q.get('url') or '')[1:])
        if ef is not None:
            c=ef.findtext('.//'+ns+'diffuse/'+ns+'color')
            if c is not None:
                x=np.fromstring(c,sep=' ',dtype='f4')
                if len(x)>=3 and finite(x):default[e.get('name') or e.get('id')]=x[:3].clip(0,1)
    def local(s):
        need(isinstance(s,str) and s.startswith('#') and len(s)>1,'external DAE references unsupported')
        return s[1:]
    def matrix(node):
        m=np.eye(4)
        for e in node:
            key=e.tag.split('}')[-1] if isinstance(e.tag,str) else ''
            if key not in ('translate','rotate','scale','matrix'):continue
            a=np.fromstring(e.text or '',sep=' ',dtype='f8')
            need(finite(a),'invalid COLLADA transform')
            t=np.eye(4)
            if key=='translate':need(len(a)==3,'bad translate');t[:3,3]=a
            elif key=='scale':need(len(a)==3,'bad scale');t[:3,:3]=np.diag(a)
            elif key=='rotate':need(len(a)==4,'bad rotate');t=np.array(axisangle(a.tolist())).reshape(4,4)
            elif key=='matrix':
                need(len(a)==16,'bad matrix');t=a.reshape(4,4)
                # Source exporter uses row-major affine matrices. Accept the
                # transposed affine variant only when row-major clearly invalid.
                if not np.allclose(t[3],[0,0,0,1],atol=1e-6):t=t.T
                need(np.allclose(t[3],[0,0,0,1],atol=1e-6),'non-affine COLLADA matrix')
            m=m@t
        return m
    output=[];tris_total=0;mesh_count=0;corrections=[];polygon_repairs=collections.Counter();flex_references=flex_references or {};explicit_mounts=explicit_mounts or {}
    def emit(node,inst,M,name,part,wheel):
        nonlocal tris_total,mesh_count
        g=geos.get(local(inst.get('url')))
        need(g is not None,'missing DAE geometry')
        mesh=g.find(ns+'mesh')
        if mesh is None:return
        src={}
        for s in mesh.findall(ns+'source'):
            fa=s.find(ns+'float_array')
            acc=s.find(ns+'technique_common/'+ns+'accessor')
            if fa is None or acc is None:continue
            stride=int(acc.get('stride','1'));offset=int(acc.get('offset','0'));count=int(acc.get('count','0'))
            need(1<=stride<=16 and 0<count<=RAW_VERTEX_LIMIT and offset>=0,'DAE source bounds')
            d=np.fromstring(fa.text or '',sep=' ',dtype='f4')
            need(offset+count*stride<=len(d) and finite(d),'DAE source buffer invalid')
            src[s.get('id')]=d[offset:offset+count*stride].reshape(-1,stride)
        vv={}
        for v in mesh.findall(ns+'vertices'):
            vmap={e.get('semantic'):local(e.get('source')) for e in v.findall(ns+'input')}
            vv[v.get('id')]=vmap
        if not wheel and name in flex_references:
            # Choose ONCE for all material blocks within this geometry, so
            # paint, trim and seam positions remain coherent.
            from autoport_flex_transform import choose_flex_matrix,mount_matrix
            ps=[src[x][:,:3] for x in dict.fromkeys(v.get('POSITION') for v in vv.values()) if x in src]
            if ps:
                before=M;M,fixed=choose_flex_matrix(ps[0] if len(ps)==1 else np.vstack(ps),M,flex_references[name],mount_matrix(basis,explicit_mounts.get(name),M))
                if fixed:
                    corrections.append({'mesh':name,'display_offset_m':before[:3,3].tolist(),'rest_offset_m':M[:3,3].tolist(),'selected_pose':fixed,'witness_nodes':len(flex_references[name])})
                    notes.add('Named flexbody display translation corrected using literal source JBeam group: '+name)
        matmap={e.get('symbol'):materials.get(local(e.get('target')),local(e.get('target'))) for e in inst.findall('.//'+ns+'instance_material')}
        for tr in mesh:
            kind=tr.tag.split('}')[-1] if isinstance(tr.tag,str) else ''
            if kind not in ('triangles','polylist','polygons','tristrips','trifans'):
                if kind in ('lines','linestrips'):notes.add('Unsupported non-triangle COLLADA primitive omitted')
                continue
            ins=tr.findall(ns+'input')
            if not ins:continue
            stride=1+max(int(e.get('offset','0')) for e in ins)
            need(1<=stride<=16,'bad DAE stride')
            attrs={}
            for e in ins:
                if e.get('set','0')!='0':continue
                role=e.get('semantic');source=local(e.get('source'));ix=int(e.get('offset','0'))
                if role=='VERTEX':
                    attrs.update({sem:(src[s],ix) for sem,s in vv[source].items() if sem in ('POSITION','NORMAL','TEXCOORD')})
                elif role in ('POSITION','NORMAL','TEXCOORD'):attrs[role]=(src[source],ix)
            need('POSITION' in attrs,'missing DAE positions')
            PP,idp=attrs['POSITION']
            if kind=='triangles':
                d=np.fromstring(tr.findtext(ns+'p') or '',sep=' ',dtype='i4')
                need(len(d)%stride==0 and len(d)//stride%3==0,'bad DAE triangle indices')
                d=d.reshape(-1,stride)
            elif kind in ('tristrips','trifans'):
                blocks=[];extra=0
                for element in tr.findall(ns+'p'):
                    raw=np.fromstring(element.text or '',sep=' ',dtype='i4')
                    need(len(raw)%stride==0,'bad DAE strip/fan attributes');rows=raw.reshape(-1,stride);n=len(rows)-2
                    need(n>=1 and tris_total+extra+n<=RAW_TRI_LIMIT,'DAE strip/fan triangle cap')
                    t=np.arange(n);extra+=n
                    order=(np.stack((t+(t%2),t+1-(t%2),t+2),axis=1) if kind=='tristrips' else np.stack((np.zeros(n,dtype='i4'),t+1,t+2),axis=1))
                    blocks.append(rows[order.reshape(-1)])
                if not blocks:continue
                d=np.concatenate(blocks)
            else:
                arrs=[np.fromstring(e.text or '',sep=' ',dtype='i4').reshape(-1,stride) for e in tr.findall(ns+'p')]
                if kind=='polylist':
                    counts=np.fromstring(tr.findtext(ns+'vcount') or '',sep=' ',dtype='i4')
                    joined=np.concatenate(arrs)
                    need((counts>=3).all() and (counts<=256).all() and sum(counts)==len(joined),'bad polygon lengths')
                    arrs=np.split(joined,np.cumsum(counts)[:-1])
                tri=[]
                for rr in arrs:
                    need(3<=len(rr)<=256,'polygon size cap')
                    need(rr[:,idp].min()>=0 and rr[:,idp].max()<len(PP),'polygon indices')
                    from polygon_fix import source_polygon
                    try:ts,recovery=source_polygon(PP[rr[:,idp],:3])
                    except ValueError as exc:
                        unique=len(np.unique(PP[rr[:,idp],:3],axis=0))
                        raise GeometryError(f'{name} geometry={g.get("id")} material={tr.get("material")} polygon_corners={len(rr)} exact_unique={unique}: {exc}') from exc
                    if recovery:polygon_repairs[recovery]+=1
                    for a,b,c in ts:tri.append(rr[[a,b,c]])
                if not tri:continue
                d=np.concatenate(tri)
            if not len(d):continue
            tris_total+=len(d)//3;need(tris_total<=RAW_TRI_LIMIT,'raw selected DAE triangle cap')
            nn,idn=attrs.get('NORMAL',(None,None));uu,idu=attrs.get('TEXCOORD',(None,None))
            for arr,ix in ((PP,idp),(nn,idn),(uu,idu)):
                if arr is not None:need(d[:,ix].min()>=0 and d[:,ix].max()<len(arr),'DAE attribute index bounds')
            keys=np.column_stack((d[:,idp],d[:,idn] if nn is not None else np.zeros(len(d),'i4'),d[:,idu] if uu is not None else np.zeros(len(d),'i4')))
            unique,inv=np.unique(keys,axis=0,return_inverse=True);inv=inv.reshape(-1,3).astype('u4')
            P,N=transform(PP[unique[:,0],:3],nn[unique[:,1],:3] if nn is not None else None,M)
            U=uu[unique[:,2],:2] if uu is not None else None
            if np.linalg.det(M[:3,:3])<0:inv=inv[:,[0,2,1]]
            mat=matmap.get(tr.get('material'),tr.get('material') or name)
            mat,model=str(mat),name.lower()
            # SCAR has no alpha/transmission. Only omit an explicit transparent
            # lamp cover when the corresponding underlying source mesh exists.
            counterpart=re.sub(r'([_.-](?:glass|cover))(?=[_.-]|$)','',name,flags=re.I)
            paired=counterpart!=name and counterpart in selected
            if paired and palette.should_omit_surface(mat,name):
                notes.add('Paired transparent lamp cover omitted for underlying source reflector; SCAR v1 has no alpha')
                continue
            # Source alphaTest can mark real cutouts. Remove only triangles
            # whose vertices, midpoints and centroid all sample clear and
            # whose UV footprint is small enough not to alias a large mask.
            if U is not None:
                vis=palette.alpha_visibility(mat,U)
                if vis is not None and not np.all(vis):
                    UV=U[inv];candidate=np.flatnonzero(~vis[inv].any(1)&(np.ptp(UV,axis=1).max(1)<=.05))
                    if len(candidate):
                        T=UV[candidate];mid=np.stack(((T[:,0]+T[:,1])*.5,(T[:,1]+T[:,2])*.5,(T[:,2]+T[:,0])*.5,T.mean(1)),axis=1)
                        probe=palette.alpha_visibility(mat,mid.reshape(-1,2))
                        gone=candidate[~probe.reshape(-1,4).any(1)] if probe is not None else []
                        if 0<len(gone)<len(inv):
                            keep=np.ones(len(inv),dtype=bool);keep[gone]=False;inv=inv[keep]
                            notes.add('Fully transparent source alpha-test microfaces omitted conservatively')
            C=palette.colors(mat,U,name,default.get(mat,[.58,.58,.58]),len(P))
            textured=bool(U is not None and (palette.has_texture(mat) if hasattr(palette,'has_texture') else len(C)>0 and float(np.max(np.ptp(C,axis=0)))>.012))
            smooth=paint_material(mat) or 'glass' in mat.lower() or wheel
            # A broad painted panel needs the actual authored shading. The
            # old relaxed directional merge averaged up to 56-degree corner
            # normals; this produced facets on formerly smooth doors/quarters.
            lamp_uv=[] if name in ('svg70_headlight_L','svg70_headlight_R') and part==name and mat in ('headlight_frame_1','headlight_frame_2') else None
            if mat.casefold() in getattr(palette,'lamp_aliases',()) and not wheel:
                lamp_uv=[]
            if paint_material(mat) and not wheel:
                res=weld(P,N if N is not None else normals(P,inv),C,inv)
            else:
                res=weld_source(P,N,C,inv,U,textured=textured,smooth=smooth,lamp_uv_out=lamp_uv)
            if res:
                m=Mesh(name,part,mat,*res,wheel)
                if lamp_uv:m.source_lamp_uv=lamp_uv[0];m.lamp_corner_uv=lamp_uv[1]
                output.append(m);mesh_count+=1
    visual=root.find(ns+'scene/'+ns+'instance_visual_scene')
    scenes=root.findall('.//'+ns+'visual_scene')
    if visual is not None:scenes=[q for q in scenes if q.get('id')==local(visual.get('url'))]
    visited=0
    def walk(node,parent,depth):
        nonlocal visited
        visited+=1;need(visited<=20000 and depth<64,'COLLADA scene size/depth cap')
        M=parent@matrix(node)
        name=node.get('name') or node.get('id') or ''
        # A visual node is authoritative for JBeam flexbody naming.
        names=[name,node.get('id') or '']
        emitted=set();instances=set()
        for inst in node.findall(ns+'instance_geometry'):
            g=geos.get(local(inst.get('url')))
            key=next((x for x in names+[g.get('name') or '',g.get('id') or ''] if x in selected),None) if g is not None else None
            if selected and key is None:continue
            if g is None:raise GeometryError('Missing selected DAE geometry reference')
            stamp=(key,inst.get('url'))
            if key in seen or stamp in instances:continue
            if key is None:key=name or g.get('name') or g.get('id')
            part=selected.get(key,'')
            if key in body_wheels:wheel=True
            else:wheel=False
            emit(node,inst,M,key,part,wheel);emitted.add(key);instances.add(stamp)
        seen.update(emitted)
        for child in node.findall(ns+'node'):walk(child,M,depth+1)
    if scenes:
        for scene in scenes:
            for node in scene.findall(ns+'node'):walk(node,basis,0)
    elif not selected:
        # Without a visual scene, select geometry identifiers as static geometry.
        for key,g in geos.items():
            dummy=ET.Element(ns+'node');inst=ET.Element(ns+'instance_geometry',url='#'+key)
            emit(dummy,inst,basis,g.get('name') or key,'',False)
    if polygon_repairs:notes.add(f'{path.name}: recovered/ignored source zero-length or collinear/tiny polygon artifacts only, original boundary/area preserved: {dict(polygon_repairs)}')
    return collapse_opaque_glass(output,notes),{'file':path.name,'source_up_axis':up,'unit_meter':meter,'selected_raw_triangles':tris_total,'material_blocks':mesh_count,'flexbody_display_offsets_corrected':corrections,'polygon_recovery':dict(polygon_repairs)}
def collapse_opaque_glass(meshes,notes):
    """SCAR has opaque RGB, and the renderer is double-sided. Remove only
    exact coincident interior glass/trim faces inside the same source mesh.
    No tolerance beyond the source weld grid (10 um); no broad mesh removal.
    """
    def cabin(m):
        l=(m.name+' '+m.material).lower()
        return any(k in l for k in ('glass','windshield','windscreen','backlight','roof')) and not any(k in l for k in ('headlight','taillight','lamp','led','drl','mirror'))
    def glass_key(m):
        n=m.material.lower()
        base=re.sub(r'([_.-](?:int|interior|inside|inner))$','',n)
        return base if 'glass' in n else n
    def keys(m):
        q=np.rint(m.P[m.I]*100000).astype('i8')
        # Sort the actual 3D corner vectors, not individual XYZ columns.
        return [tuple(x for v in sorted(t.tolist()) for x in v) for t in q]
    def interior(m):
        return bool(re.search(r'[_.-](?:int|interior|inside|inner)$',m.material.lower()))
    result=list(meshes);groups=collections.defaultdict(list);removed=0
    for i,m in enumerate(meshes):
        if cabin(m):groups[(m.name,m.part,glass_key(m))].append(i)
    for ids in groups.values():
        # Exterior first; if two different materials have no literal matching
        # inner/outer suffix they are separate groups and never merged.
        visited=set()
        for i in sorted(ids,key=lambda i:(interior(meshes[i]),i)):
            m=meshes[i];keep=[]
            for j,k in enumerate(keys(m)):
                if k in visited:removed+=1
                else:visited.add(k);keep.append(j)
            if len(keep)==len(m.I):continue
            if keep:
                rr=clean_mesh(m.P,m.N,m.C,m.I[np.asarray(keep,dtype='i4')])
                result[i]=Mesh(m.name,m.part,m.material,*rr,m.wheel) if rr else None
            else:result[i]=None
    if removed:notes.add(f'{removed} coincident cabin glass/trim triangles omitted for opaque double-sided SCAR')
    return [m for m in result if m is not None]

def fallback_geometry(path,notes):
    # GLB/OBJ parser supports bounded static triangles and single embedded GLB
    # buffer. It flattens node ownership; this is explicitly a fallback, not
    # selected flexbody conversion. DAE uses the full named static adapter.
    notes.add(f'{path.suffix.upper()} fallback imported as a static grouped body; flexbody names/material maps may not be retained')
    rows,idx=(parse_glb(path) if path.suffix.lower()=='.glb' else parse_obj(path))
    P=np.asarray([a[0] for a in rows],'f4');N=np.asarray([a[1] for a in rows],'f4');C=np.asarray([a[2] for a in rows],'f4');I=np.asarray(idx,'u4').reshape(-1,3)
    r=weld(P,N,C,I)
    need(r is not None,'empty static fallback')
    return [Mesh(path.stem,'','static',*r)]
def simplify_meshes(meshes,budget,script,notes,report=None):
    from autoport_lod import simplify
    return simplify(meshes,budget,script,notes,report)

