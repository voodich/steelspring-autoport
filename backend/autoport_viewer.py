"""Source-group mapping for the exported mesh and explicit local edits for one configuration.
No default changes to geometry. Never infer control semantics from an unverified label.
"""
import math
import numpy as np
ROLES={'FL','FR','RL','RR','glass','body','hide'}
def valid_edits(rows):
    if not isinstance(rows,(list,tuple)) or len(rows)>128:raise ValueError('Invalid viewer override count')
    result={}
    for e in rows:
        if not isinstance(e,dict) or set(e)!={'name','part','material','role'}:raise ValueError('Invalid viewer override fields')
        k=tuple(e[x] for x in ('name','part','material'))
        if not all(isinstance(s,str) and len(s)<=512 for s in k) or k in result or e['role'] not in ROLES:raise ValueError('Invalid or duplicate viewer source override')
        result[k]=e['role']
    return result
def opts(options):
    data=options.get('viewer_edits',{})
    if not isinstance(data,dict) or len(data)>128:raise ValueError('Invalid viewer configurations')
    for k,v in data.items():
        if not isinstance(k,str) or not k or len(k)>512:raise ValueError('Invalid edit config')
        valid_edits(v)
    for k,cap in [('track_delta_m',.12),('clearance_delta_m',.06)]:
        v=options.get(k,0)
        if type(v) not in (int,float) or not math.isfinite(v) or abs(v)>cap:raise ValueError('Adjustment out of range: '+k)
    if options.get('quality_policy','strict')=='strict' and (any(data.values()) or options.get('track_delta_m',0) or options.get('clearance_delta_m',0)):raise ValueError('Manual adjustments require compatibility mode')
    return data
def source_groups(meshes,mask):
    rows=[];p=0;t=0
    for m in meshes:
        n=len(m.I);ok=int(mask[p:p+n].sum());p+=n
        if ok:rows.append([m.name,m.part,m.material,t,ok]);t+=ok
    if len(rows)>8192:return []  # Optional browser provenance must never block a valid package.
    return rows
def remove_hidden(body,edits):
    if not edits:return body
    ids={(m.name,m.part,m.material) for m in body}
    missing=set(edits)-ids
    if missing:raise ValueError('Viewer source surface no longer exists: '+repr(sorted(missing)[0]))
    out=[m for m in body if edits.get((m.name,m.part,m.material))!='hide']
    if not out:raise ValueError('Cannot hide all exterior geometry')
    return out
def manual_lamps(groups,inds,vertices,lists,extra,edits):
    changes=[(r[3],r[4],edits.get(tuple(r[:3]))) for r in groups if tuple(r[:3]) in edits]
    if not changes:return
    # A verified BMW identity must never be knowingly emitted with conflicting tags.
    verified=any(str(g[0]).startswith('svg70_') for g in groups)
    ii=np.asarray(inds,dtype=np.int32).reshape(-1,3)
    labels=np.full(len(ii),-1,dtype='i1')
    for k,l in enumerate(lists):labels[np.asarray(l,dtype=np.int32)]=k
    tags={'FL':0,'FR':1,'RL':2,'RR':3};mask=np.zeros(len(ii),dtype=bool)
    original=labels.copy()
    for first,n,role in changes:
        dest=tags.get(role,-1);scope=np.arange(first,first+n)
        if dest>=0:
            # One source material may span both sides: permit only matching actual faces.
            ids=ii[scope];points=np.asarray([v[0] for v in vertices],dtype='f4')[ids]
            side=1 if dest%2 else -1;end=1 if dest>=2 else -1
            keep=np.all(points[:,:,0]*side>0,axis=1)&np.all(points[:,:,2]*end>0,axis=1)
            if not np.any(keep):raise ValueError('Manual light does not match chosen vehicle side/end')
            scope=scope[keep]
        labels[scope]=dest;mask[scope]=True
    mask&=(labels!=original)
    if not mask.any():return
    if verified:raise ValueError('Verified BMW optical geometry cannot be manually relabelled; reset this override')
    if len(extra.get('uv',[])) and np.any(mask):
        # Keep every untouched original UV face intact. If a changed range intersects
        # a partial UV domain, fail closed rather than erase the other headlight's pattern.
        uv=extra['uv'];idx=np.asarray([v[0] for v in uv],dtype=np.int32)
        masked=np.isin(ii[:,0],idx);bad=masked&mask
        if np.any(bad):
            remove=np.unique(ii[bad]);used=np.unique(ii[masked&~bad])
            if np.intersect1d(remove,used).size:raise ValueError('Manual edit crosses a shared textured optical surface; choose a different surface')
            rem=set(map(int,remove));extra['uv']=[row for row in uv if int(row[0]) not in rem]
            if not len(extra['uv']):extra.clear()
    lists[:]=[np.flatnonzero(labels==k).astype(int).tolist() for k in range(4)]
