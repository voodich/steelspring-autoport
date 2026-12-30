"""Conservative source-topology LOD. No spatial vertex clustering, no random triangle deletion."""
from __future__ import annotations
import collections,math,os,pathlib,shutil,struct,subprocess
import numpy as np
import sys,hashlib
BROWSER=sys.platform=="emscripten"
_JOB_CACHE=collections.OrderedDict();_JOB_BYTES=0
MAX_JOB_CACHE=32*1024*1024
def clear_job_cache():
    global _JOB_BYTES
    _JOB_CACHE.clear();_JOB_BYTES=0
def binary_job(node,path,data,timeout):
    global _JOB_BYTES
    key=(path.name,hashlib.sha256(data).digest())
    if key in _JOB_CACHE:
        _JOB_CACHE.move_to_end(key);return _JOB_CACHE[key]
    if BROWSER:
        from pyodide.ffi import to_js
        from js import steelBinaryJob
        try:result=bytes(steelBinaryJob(path.name,to_js(memoryview(data))).to_py())
        except Exception as exc:raise ValueError("Browser topology job failed: "+str(exc)) from exc
    else:result=subprocess.run([node,str(path)],input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout,check=True).stdout
    # Exact position/index/goal/tolerance bytes only; authored paint/material
    # or topology changes produce different keys, never approximate reuse.
    if len(result)<=MAX_JOB_CACHE:
        _JOB_CACHE[key]=result;_JOB_BYTES+=len(result)
        while _JOB_BYTES>MAX_JOB_CACHE or len(_JOB_CACHE)>128:
            _,old=_JOB_CACHE.popitem(last=False);_JOB_BYTES-=len(old)
    return result

def category(mesh):
    n=mesh.name.lower();m=mesh.material.lower()
    if mesh.wheel:return 1,.006,.42
    # Structural exterior shell gets low error and a higher floor of detail,
    # including glass and thin overlays. Distinguish technical interior before
    # matching the word "body" (e.g. underbody).
    if any(k in m for k in ('roof_ambient','interior_ambient','stitch','leather','carpet')) or any(k in n for k in ('underbody','undertray','subframe','exhaust','muffler','transmission','differential','halfshaft','strut','spring','swaybar','tierod','engine','interior','seatframe','seat_','seats_','chassis','lowerarm','upperarm','hub_','suspension','fueltank','doorpanel','trunk_interior','dash')):
        return 0,.034,.07
    if any(k in m for k in ('paint','body_color','bodycolour')) or any(k in n for k in ('windscreen','windshield','doorglass','backlight','glass','roof','hood','bonnet','fender','quarterpanel','clamshell','nose','tail','body','door','trunk','bumper','sideskirt')):
        if any(k in m for k in ('glass','mirror')):return 2,.0025,.90
        if any(k in m for k in ('paint','body_color','bodycolour')):return 2,.004,.60
        return 2,.0055,.40
    if any(k in n for k in ('headlight','taillight','light','lamp','grille','badge','logo','mirror')):
        return 1,.008,.24
    return 1,.010,.25

def keep_paint_topology(mesh, cls):
    from autoport_geometry import paint_material
    return not mesh.wheel and cls[0] == 2 and paint_material(mesh.material)


def budget_goals(meshes,budget,classes=None):
    # Budget is a requested target, never a reason to destroy valid geometry.
    # Per-block level-of-detail ratio floors keep clear glass and broad paint
    # surfaces substantially more detailed than hidden mechanical parts.
    cls=classes if classes is not None else [category(m) for m in meshes]
    counts=np.array([len(m.I) for m in meshes],dtype='i8')
    base=np.array([min(n,max(24,round(n*q[2]))) for n,q in zip(counts,cls)],dtype='i8')
    # Position-only decimation silently changes interpolation of authored
    # smooth normals on wide body panels. Fix paint topology and redistribute
    # the budget to other detail; fail closed if mobile caps cannot be met.
    fixed=(counts<=128)|np.array([keep_paint_topology(m,c) for m,c in zip(meshes,cls)],dtype=bool)
    base[fixed]=counts[fixed]
    if base.sum()>budget and (~fixed).any():
        room=max(0,budget-int(counts[fixed].sum()))
        f=max(.48,room/max(1,base[~fixed].sum()))
        base[~fixed]=np.maximum(24,np.rint(base[~fixed]*f)).astype('i8')
    return np.minimum(counts,base),cls

def simplify(meshes,budget,script,notes,report=None):
    from autoport_geometry import Mesh,clean_mesh,need,weld_source
    total=sum(len(m.I) for m in meshes)
    if total<=budget:return list(meshes)
    # Hidden technical/interior surfaces need less per-corner shading than
    # transparent or painted exterior. Weld only coincident source positions,
    # never nearby positions; preserve each mesh/material block and its shape.
    # This intentionally approximates nonvisible UV/normal seams, reported.
    node='wasm' if BROWSER else (os.environ.get('NODE_BIN') or shutil.which('node'))
    if not node:
        notes.add('Topology-aware LOD unavailable (Node.js missing); source surfaces retained; mobile caps still enforced')
        return list(meshes)
    lod=pathlib.Path(__file__).with_name('autoport_lod.cjs')
    classes=[category(m) for m in meshes]
    exposure=[None]*len(meshes)
    # A high-precision exterior-depth test identifies hidden source layers
    # without model-specific names. Small disconnected parts and explicit
    # paint/glass are never downgraded just because they miss pixels.
    if len(meshes)>1 and not all(m.wheel for m in meshes):
        jobs=[]
        for m in meshes:
            P=np.ascontiguousarray(m.P,dtype='<f4');I=np.ascontiguousarray(m.I.reshape(-1),dtype='<u4')
            jobs.append(struct.pack('<II',len(P),len(I))+P.tobytes()+I.tobytes())
        try:
            q=binary_job(node,lod.with_name('autoport_exposure.cjs'),b''.join(jobs),60)
            if len(q)!=4*len(meshes):raise ValueError('exposure output shape')
            exposure=np.frombuffer(q,dtype='<u4').tolist()
        except (OSError,ValueError,subprocess.SubprocessError):
            notes.add('Source exposure test unavailable; using semantic detail priorities only')
    demoted=0
    for i,(m,e,c) in enumerate(zip(meshes,exposure,classes)):
        protected=any(x in m.material.lower() for x in ('paint','glass','body_color','bodycolour')) or any(x in m.name.lower() for x in ('hood','bonnet','bumper','fender','grille','headlight','taillight','badge','mirror'))
        if e==0 and c[0]>0 and len(m.I)>=500 and not protected:
            classes[i]=(0,.034,.07);demoted+=1
    if demoted:notes.add(f'{demoted} source material blocks have no exposed pixels in 14 depth views; reduced hidden detail, not deleted')
    compact=[];hidden_welds=0
    for m,c in zip(meshes,classes):
        if c[0]==0 and len(m.P)>128:
            rr=weld_source(m.P,m.N,m.C,m.I,None,textured=False,smooth=True)
            if rr is not None:
                hidden_welds+=len(m.P)-len(rr[0]);m=Mesh(m.name,m.part,m.material,*rr,m.wheel)
        compact.append(m)
    meshes=compact
    if hidden_welds:notes.add(f'{hidden_welds} coincident hidden-interior/technical attribute seams compacted; material and source geometry preserved, shading approximate')
    goals,classes=budget_goals(meshes,budget,classes)
    kept_paint=[len(m.I) for m,c in zip(meshes,classes) if keep_paint_topology(m,c)]
    if kept_paint:notes.add(f'{sum(kept_paint)} original painted triangles retained across {len(kept_paint)} material blocks; source paint normals preserved')
    jobs=[]
    for m,g,c in zip(meshes,goals,classes):
        kind,eps,_=c
        P=np.ascontiguousarray(m.P,dtype='<f4');I=np.ascontiguousarray(m.I.reshape(-1),dtype='<u4')
        jobs.append(struct.pack('<IIIIf',len(P),len(I),int(g)*3,kind,eps)+P.tobytes()+I.tobytes())
    try:
        data=binary_job(node,lod,b''.join(jobs),140)
    except (OSError,ValueError,subprocess.SubprocessError) as err:
        notes.add('Topology-aware LOD failed; source surfaces retained, no lossy clustering fallback')
        return list(meshes)
    off=0;output=[];rows=[]
    for m,c,e in zip(meshes,classes,exposure):
        need(off+28<=len(data),'Invalid topology-aware LOD response')
        n,retained,tries,err,holes,depth,coverage=struct.unpack_from('<III4f',data,off);off+=28
        need(n>=3 and n%3==0 and n<=m.I.size and off+4*n<=len(data),'Invalid topology-aware LOD index count')
        I=np.frombuffer(data,dtype='<u4',offset=off,count=n).reshape(-1,3);off+=4*n
        need(int(I.max())<len(m.P),'LOD index outside source geometry')
        rr=clean_mesh(m.P,m.N,m.C,I)
        need(rr is not None,'LOD must not remove a source material block')
        output.append(Mesh(m.name,m.part,m.material,*rr,m.wheel))
        rows.append({'mesh':m.name,'material':m.material,'category':c[0],'source_exposed_pixels':e,'source':int(len(m.I)),'triangles':int(len(rr[3])),
                     'vertices':int(len(rr[0])),'source_retained':bool(retained),'attempts':int(tries),'error':float(err),
                     'interior_loss':float(holes),'depth_mismatch':float(depth),'coverage_change':float(coverage)})
    need(off==len(data),'LOD stream unexpected suffix')
    achieved=sum(len(m.I) for m in output);kept=sum(r['source_retained'] for r in rows)
    notes.add(f'Topology-aware LOD: {total} to {achieved} triangles, {kept}/{len(meshes)} source material blocks kept, 3-axis depth/coverage gate')
    if achieved>budget*1.12:notes.add('LOD target exceeded to preserve silhouette and surface coverage')
    if report is not None:
        report.extend(rows)
    return output






def shading_preserving_relief(meshes,notes,report,ratio=.65):
    """Last resort after source-protecting ordinary LOD exceeded mobile caps.
    Keep original vertices/attributes, and accept a candidate only if its
    source screen-space depth, coverage, normals and colors pass strict gates.
    """
    from autoport_geometry import Mesh,clean_mesh,need
    ratio=float(np.clip(ratio,.30,.82))
    node='wasm' if BROWSER else (os.environ.get('NODE_BIN') or shutil.which('node'))
    if not node:return list(meshes)
    job=pathlib.Path(__file__).with_name('autoport_normal_lod.js')
    jobs=[];candidate=[];out=list(meshes)
    for i,m in enumerate(meshes):
        if len(m.I)<256:continue
        kind=max(1,category(m)[0]);eps=.006 if kind==2 else .009
        P=np.ascontiguousarray(m.P,dtype='<f4');N=np.ascontiguousarray(m.N,dtype='<f4');C=np.ascontiguousarray(m.C,dtype='<f4');I=np.ascontiguousarray(m.I.reshape(-1),dtype='<u4')
        goal=min(len(I),max(3*128,3*round(len(m.I)*ratio)))
        if goal>=len(I):continue
        jobs.append(struct.pack('<IIIIf',len(P),len(I),goal,kind,eps)+P.tobytes()+N.tobytes()+C.tobytes()+I.tobytes())
        candidate.append((i,m,kind))
    if not jobs:return out
    try:data=binary_job(node,job,b''.join(jobs),180)
    except (OSError,ValueError,subprocess.SubprocessError) as err:
        notes.add('Attribute-aware emergency LOD unavailable; source retained rather than reducing shading quality: '+str(err)[:160]);return out
    offset=0;rows=[]
    for i,m,kind in candidate:
        need(offset+40<=len(data),'Attribute LOD response header')
        n,retained,tries,error,holes,depth,coverage,angle,bad_normal,bad_color=struct.unpack_from('<III7f',data,offset);offset+=40
        need(n>=3 and n%3==0 and n<=m.I.size and offset+4*n<=len(data),'Attribute LOD response index count')
        idx=np.frombuffer(data,dtype='<u4',offset=offset,count=n).reshape(-1,3);offset+=4*n
        need(int(idx.max())<len(m.P),'Attribute LOD index outside source geometry')
        rr=clean_mesh(m.P,m.N,m.C,idx);need(rr is not None,'Attribute LOD cannot erase a source material block')
        out[i]=Mesh(m.name,m.part,m.material,*rr,m.wheel)
        rows.append({'mesh':m.name,'material':m.material,'category':kind,'source':len(m.I),'triangles':len(rr[3]),'vertices':len(rr[0]),
                     'source_retained':bool(retained),'attempts':int(tries),'error':float(error),'interior_loss':float(holes),'depth_mismatch':float(depth),'coverage_change':float(coverage),
                     'shading_refinement':True,'normal_mean_degrees_max_view':float(angle),'normal_gt12deg_fraction_max_view':float(bad_normal),'color_delta_gt08_fraction_max_view':float(bad_color)})
    need(offset==len(data),'Attribute LOD response suffix')
    reduction=sum(len(m.I) for m in meshes)-sum(len(m.I) for m in out)
    notes.add(f'Capacity fallback removed {reduction} additional triangles using original positions/normals/colors and strict 3-axis depth, silhouette and interpolated-normal/color gates; no material block deleted')
    report.extend(rows)
    return out
