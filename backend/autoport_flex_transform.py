"""Match named flexbody display transforms against literal JBeam group geometry.
BeamNG mods may lay out alternative parts away from the vehicle in COLLADA;
static flexbody coordinates stay in place when mounted. Infer only when a
named group provides real witness points. No vehicle-name exceptions.
"""
import math,re,collections
import numpy as np
def is_nonrotating_hub_mesh(name):
    t=name.casefold()
    return any(s in t for s in ('caliper','brake_cal','brakecal','knuckle','upright','hubcarrier','hub_carrier','dustshield','dust_shield','brakeshield','brake_shield'))
def group_side(group):
    m=re.search(r'(?:wheelhub|wheel|tire|tyre)_([FR][LR])(?:[12])?(?:$|[_\.])',group,re.I)
    return m.group(1).upper() if m else None

def flex_reference_points(parts,config,source=None):
    if source is None:
        from autoport_rig import read_source
        source,_,_=read_source(parts,config,1,np.zeros(3),'beamng',[])
    groups={}
    for node in source.values():
        group=node['raw'].get('group')
        for s in group if isinstance(group,list) else [group]:
            if isinstance(s,str) and s:groups.setdefault(s,[]).append(node['pos'])
    refs={}
    for p in parts.values():
        for row in p.get('flexbodies',[]):
            if not isinstance(row,list) or len(row)<2 or not isinstance(row[0],str):continue
            gg=row[1] if isinstance(row[1],list) else [row[1]]
            hit=[q for s in gg if isinstance(s,str) for q in groups.get(s,())]
            if hit:refs.setdefault(row[0],[]).extend(hit)
    return {k:np.array(v,'f4') for k,v in refs.items()}

def inactive_flex_names(all_parts,selected_parts):
    """Meshes bound exclusively to groups of known but inactive parts.

    Group existence comes from authored node rows even if their coordinates
    are dynamic. Never omit unknown/base-game or generated wheel groups;
    never omit a reused mesh when any one of its rows can still bind.
    """
    from autoport_profile import table
    def names(parts):
        out=set()
        for part in parts.values():
            for row in table(part.get('nodes',[])):
                if not isinstance(row.get('id'),str):continue
                g=row.get('group')
                for t in (g if isinstance(g,list) else [g]):
                    if isinstance(t,str) and t:out.add(t)
        return out
    active=names(selected_parts);inactive=names(all_parts)-active
    references=collections.defaultdict(list)
    for p in selected_parts.values():
        for row in p.get('flexbodies',[]):
            if not isinstance(row,list) or len(row)<2 or not isinstance(row[0],str):continue
            if row[0].casefold() in ('mesh','meshname'):continue
            gg=row[1] if isinstance(row[1],list) else [row[1]]
            references[row[0]].append(gg)
    result={}
    for mesh,rows in references.items():
        valid=True;groups=set()
        for row in rows:
            if not row or any(not isinstance(g,str) or not g or g not in inactive or group_side(g) or re.search(r'(?:wheel|tire|tyre|hub)',g,re.I) for g in row):
                valid=False;break
            groups.update(row)
        if valid and groups:result[mesh]=sorted(groups)
    return result

def flex_mounts(parts):
    """Literal per-flexbody transform options; never guess expressions, and
    never choose one mount for a reused mesh with differing positions."""
    values=collections.defaultdict(list);sides=collections.defaultdict(set)
    def vector(v,default):
        if v is None:return (default,)*3
        if not isinstance(v,dict):return None
        a=tuple(v.get(k,default) for k in ('x','y','z'))
        return a if all(type(x) in (float,int) and math.isfinite(x) for x in a) else None
    for p in parts.values():
        defaults={}
        for row in p.get('flexbodies',[]):
            if isinstance(row,dict):defaults.update(row);continue
            if not isinstance(row,list) or len(row)<2 or not isinstance(row[0],str):continue
            name=row[0]
            if name.casefold() in ('mesh','meshname'):continue
            gg=row[1] if isinstance(row[1],list) else [row[1]]
            sides[name].update(x for g in gg if isinstance(g,str) and (x:=group_side(g)))
            opts=dict(defaults)
            for x in row[2:]:
                if isinstance(x,dict):opts.update(x)
            if not any(k in opts for k in ('pos','rot','scale')):continue
            pos=vector(opts.get('pos'),0);rot=vector(opts.get('rot'),0);scale=vector(opts.get('scale'),1)
            if pos is None or rot is None or scale is None:continue
            if max(abs(x) for x in pos)>30 or any(not .01<=abs(x)<=100 for x in scale):continue
            # Official flexbody rot uses intrinsic +Z +X +Y (not the props convention).
            values[name].append((pos,rot,scale))
    return {k:v[0] for k,v in values.items() if all(x==v[0] for x in v)}, {k:next(iter(v)) for k,v in sides.items() if len(v)==1}

def mount_matrix(basis,mount,scene=None):
    if not mount:return None
    pos,rot,scale=mount;x,y,z=(math.radians(v) for v in rot)
    sx,cx=math.sin(x),math.cos(x);sy,cy=math.sin(y),math.cos(y);sz,cz=math.sin(z),math.cos(z)
    rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]],'f8')
    ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]],'f8')
    rz=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]],'f8')
    A=np.array([[-1,0,0],[0,0,1],[0,1,0]],'f8')
    # A COLLADA node can carry its author's cm -> m scale even if
    # asset/unit says 1. Preserve it when replacing the editor pose with
    # the selected literal mount; never use a sheared/ambiguous transform.
    unit_factor=1.
    if scene is not None:
        sv=np.linalg.svd(scene[:3,:3]@np.linalg.inv(basis[:3,:3]),compute_uv=False)
        if sv.min()<1e-8 or sv.max()/sv.min()>1.025:return None
        unit_factor=float(np.mean(sv))
        if abs(unit_factor-1)<.00001:unit_factor=1.
    out=np.eye(4);out[:3,:3]=A@(rz@rx@ry)@np.diag(scale)@A.T@basis[:3,:3]*unit_factor;out[:3,3]=A@np.asarray(pos,'f8')
    return out

def choose_flex_matrix(P,m,reference,mount=None):
    """Choose original DAE scene matrix, local-rest matrix or explicit
    unambiguous JBeam transform only when literal physical group positions
    strongly prefer it. Return matrix and an evidence label."""
    if reference is None or len(reference)<2 or len(P)<3:return m,False
    motion=np.array(m[:3,3])
    if not np.isfinite(motion).all() or not np.isfinite(P).all() or not np.isfinite(reference).all():return m,False
    if np.linalg.norm(motion)<.20 and mount is None:return m,False
    q=np.asarray(reference,'f8');mid=np.median(q,axis=0);raw=np.asarray(P,'f8')
    group_span=np.ptp(q,axis=0);mesh_span=np.ptp(raw@m[:3,:3].T,axis=0)
    small=bool(np.max(mesh_span)<=1.05 and len(q)>=4 and np.any((group_span>=.6)&(mesh_span<.38*group_span)))
    def score(mat,nearest=False):
        transformed=raw@mat[:3,:3].T+mat[:3,3]
        a=transformed.min(0);b=transformed.max(0)
        dist=np.linalg.norm(np.maximum(0,np.maximum(a-q,q-b)),axis=1)
        if nearest and small:
            # A small left/right feature attached to one broad fascia group
            # should use nearby group points, not unrelated opposite-side nodes.
            k=max(2,int(math.ceil(len(q)*.34)))
            near=np.argsort(dist)[:k]
            return float(np.mean(dist[near])+.15*np.linalg.norm(np.median(q[near],axis=0)-(a+b)*.5))
        return float(np.mean(dist)+.30*np.linalg.norm(mid-(a+b)*.5))
    candidates=[]
    if np.linalg.norm(motion)>=.2:
        local=m.copy();local[:3,3]=0;candidates.append((local,'local-rest'))
    if mount is not None and np.isfinite(mount).all():candidates.append((mount,'explicit-JBeam-mount'))
    if candidates:
        # Keep the original validated full-group comparison. The additional
        # nearest witness rule is only a fallback for small fascia details;
        # it must not invalidate an unambiguous earlier full-group correction.
        for nearest in (False,True) if small else (False,):
            world=score(m,nearest);value,best,label=min(((score(mat,nearest),mat,name) for mat,name in candidates),key=lambda x:x[0])
            if world-value>.20 and value<.64*world and (not nearest or value<.35):return best,label
    return m,False
