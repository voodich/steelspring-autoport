"""Bounded JBeam slot-frame resolution and four independent wheel roles; no mod-name rules."""
import math,re
from collections import defaultdict
import numpy as np
from autoport_profile import table,num,canonical_wheel

_TRANSFORM=re.compile(r'node(Rotate|Offset|Move)([1-9]?)\Z')
_AXES=('x','y','z')
def _ops(row):
    return {k:v for k,v in row.items() if isinstance(k,str) and _TRANSFORM.fullmatch(k)}

def part_frames(parts,config):
    """Same key replaces on a child slot; distinct suffixes compose in order.
    Ref: documentation.beamng.com/modding/vehicle/sections/slots/#commonly-passed-arguments
    A child can explicitly reset an inherited transform to an all-zero object.
    """
    children=set();edges=defaultdict(list);sel=config.get('parts',{})
    if not isinstance(sel,dict):sel={}
    for name,p in parts.items():
        for key in ('slots','slots2'):
            for r in table(p.get(key)):
                slot=r.get('type',r.get('name',r.get('slotType')))
                child=sel.get(slot,r.get('default'))
                if isinstance(child,str) and child in parts and name!=child:
                    children.add(child);edges[name].append((child,_ops(r)))
    out={}
    def visit(name,frame,depth):
        if depth>64:raise ValueError('Selected slot transform depth > 64')
        if name in out:
            if frame!=out[name]:raise ValueError('Ambiguous instances of a selected JBeam part use different transforms: '+name)
            return
        out[name]=frame
        for child,local in edges.get(name,()):visit(child,{**frame,**local},depth+1)
    for name in parts:
        if name not in children:visit(name,{},0)
    for name in parts:
        if name not in out:visit(name,{},0)
    return out

def apply_node_frame(p,frame,row,var):
    """Compose the literal transformations in the intrinsic local frame."""
    local=_ops(row)
    if not frame and not local:return p
    effective={**frame,**local}; R=None;t=np.zeros(3);original=p
    def val(d,k):
        x=num(d.get(k,0),var)
        if x is None:raise ValueError('Unresolved node transform '+k+': '+str(d.get(k))[:80])
        return x
    # Intrinsic transformations: compose T=T*local; final p' = T*p.
    for slot in range(10):
        suffix=str(slot) if slot else ''
        for kind in ('Rotate','Offset','Move'):
            d=effective.get('node'+kind+suffix)
            if d is None or d is False or d=='':continue
            if type(d)!=dict:raise ValueError('Invalid JBeam node '+kind+' transform')
            v=np.array([val(d,k) for k in _AXES],dtype=float)
            if kind=='Offset':v[0]*=np.sign(original[0])
            if kind!='Rotate':
                t+=v if R is None else R@v
                continue
            if not np.any(v):continue
            if np.count_nonzero(v)>1:raise ValueError('Compound Euler nodeRotate is ambiguous; use individually ordered transforms')
            axis=int(np.nonzero(v)[0][0]);A=np.eye(3);a,b=(axis+1)%3,(axis+2)%3
            angle=math.radians(v[axis]);co,si=math.cos(angle),math.sin(angle)
            A[a,a]=A[b,b]=co;A[a,b]=-si;A[b,a]=si
            pivot=np.array([val(d,'p'+k) for k in _AXES]);dv=pivot-A@pivot
            t+=dv if R is None else R@dv;R=A if R is None else R@A
    return (p if R is None else R@p)+t

def bind_wheel_roles(parts,source,notes):
    """Resolve unlabelled supports from actual referenced hub points, never a body AABB.
    Known side tags act as independent consistency checks. Shared dual tires stay one hub.
    Values are rewritten only in our isolated selected-graph copy.
    """
    bypair=defaultdict(list);byname=defaultdict(set);grouproles=defaultdict(set)
    for p in parts.values():
        for key in ('pressureWheels','hubWheels','wheels'):
            for r in table(p.get(key)):
                n,a,b=r.get('name'),r.get('node1:',r.get('node1')),r.get('node2:',r.get('node2'))
                if all(isinstance(s,str) and s for s in (n,a,b)) and a!=b:
                    pair=tuple(sorted((a,b)));bypair[pair].append(r);byname[n].add(pair)
    if not bypair:return {}
    if any(len(s)>1 for s in byname.values()):raise ValueError('A source wheel name refers to conflicting physical hubs')
    missing=any(not canonical_wheel(n) for n in byname)
    if len(bypair)>4:raise ValueError('Selected rig has more than four independent physical supports')
    aliases={n:canonical_wheel(n) for n in byname}
    if missing:
        if len(bypair)!=4 or any(n not in source for pair in bypair for n in pair):
            raise ValueError('Cannot identify nonstandard wheel groups without four complete source hub pairs')
        points={pair:np.mean([source[id]['pos'] for id in pair],axis=0) for pair in bypair}
        z=sorted(points,key=lambda k:points[k][2]);front,rear=z[:2],z[2:]
        wheelbase=np.mean([points[k][2] for k in rear])-np.mean([points[k][2] for k in front])
        if wheelbase<.65:raise ValueError('Ambiguous longitudinal axle separation')
        for axle,pair in (('F',front),('R',rear)):
            l,r=sorted(pair,key=lambda k:points[k][0]);track=points[r][0]-points[l][0]
            if track<.45 or abs(points[r][2]-points[l][2])>min(.35,.15*wheelbase) or abs(points[r][1]-points[l][1])>.35:raise ValueError('Ambiguous or crossed wheel axis, refusing to guess')
            for k,side in ((l,axle+'L'),(r,axle+'R')):
                for row in bypair[k]:
                    n=row['name']
                    if aliases[n] and aliases[n]!=side:raise ValueError('Wheel name and physical hub geometry disagree: '+n)
                    aliases[n]=side
        for p in parts.values():
            for section in ('pressureWheels','hubWheels','wheels'):
                rows=p.get(section)
                if not isinstance(rows,list):continue
                head=next((x for x in rows if isinstance(x,list)),[])
                if 'name' not in head:continue
                idx=head.index('name')
                for row in rows:
                    if row is head or not isinstance(row,list) or len(row)<=idx:continue
                    n=row[idx]
                    if isinstance(n,str) and n in aliases and not canonical_wheel(n):row[idx]=aliases[n]
            # Powertrain can name the source wheel in a named row property
            # or in a same-name auxiliary definition.
            def visit(o):
                if isinstance(o,list):
                    for v in o:visit(v)
                elif isinstance(o,dict):
                    n=o.get('connectedWheel')
                    if isinstance(n,str) and n in aliases:o['connectedWheel']=aliases[n]
                    for v in o.values():
                        if isinstance(v,(list,dict)):visit(v)
            visit(p.get('powertrain'))
            for v in p.values():
                if isinstance(v,dict) and isinstance(v.get('connectedWheel'),str) and v['connectedWheel'] in aliases:v['connectedWheel']=aliases[v['connectedWheel']]
        notes.add('Nonstandard wheel roles resolved from four selected source spindle pairs: '+', '.join(k+'='+v for k,v in sorted(aliases.items())))
    for rows in bypair.values():
        for row in rows:
            side=aliases[row['name']]
            for field in ('group','hubGroup'):
                group=row.get(field)
                if isinstance(group,str) and group and side:grouproles[group].add(side)
    return {g:next(iter(v)) for g,v in grouproles.items() if len(v)==1}

def apply_wheel_adjustments(rig,track_delta_m=0,clearance_delta_m=0):
    """Optional explicit owner adjustments. Offsets rotate with the car, not the camera."""
    for v,lim in ((track_delta_m,.12),(clearance_delta_m,.06)):
        if type(v) not in (int,float) or not math.isfinite(v) or abs(v)>lim:raise ValueError('Track or clearance adjustment outside supported range')
    if not track_delta_m and not clearance_delta_m:return
    wheels=rig['wheels']
    if len(wheels)!=4:raise ValueError('Tuning requires 4 unambiguous wheels')
    center=lambda w:np.asarray(rig['nodes'][w['anchor']]['pos'])+np.asarray(w['offset'])
    ordered=sorted(wheels,key=lambda w:center(w)[2])
    if center(ordered[2])[2]-center(ordered[1])[2]<.65:raise ValueError('Ambiguous wheel axles')
    for axle in (ordered[:2],ordered[2:]):
        l,r=sorted(axle,key=lambda w:center(w)[0])
        if center(r)[0]-center(l)[0]+track_delta_m<.45:raise ValueError('Track tuning would invert axle')
        for w,sign in ((l,-1),(r,1)):
            w['offset'][0]+=sign*track_delta_m*.5;w['offset'][1]-=clearance_delta_m
    rig.setdefault('autoport_report',{})['manual_wheel_offsets_m']={'track_delta_m':track_delta_m,'clearance_delta_m':clearance_delta_m}


def wheel_axis_view(blocks,nominal):
    """Only align an off-axis template with a measured cylindrical envelope.
    Keep already-valid X-axis source data byte-for-byte; never reorient the body.
    For an ambiguous mesh return None so the caller can report a neutral fallback.
    """
    if not blocks:return None
    target_r=(nominal or {}).get('radius');target_w=(nominal or {}).get('width')
    points=np.vstack([m.P for m in blocks]);lo=points.min(0);hi=points.max(0);sp=hi-lo
    def shape(s):
        return min(s[1:])>=.2 and max(s[1:])/min(s[1:])<=1.13 and .03<=s[0] and s[0]<.86*min(s[1:])
    if shape(sp):return np.eye(3),((lo+hi)*.5),sp
    if len(points)<12:return None
    sample=points[::max(1,len(points)//25000)];sample=np.unique(sample,axis=0).astype(float)
    if len(sample)<12:return None
    axis=np.linalg.eigh(np.cov(sample,rowvar=False))[1][:,0]
    # Prefer authored cardinal axes when a DCC export simply swapped axes.
    axes=[np.eye(3)[i] for i in np.argsort(sp) if i!=0]+[axis];valid=[]
    for a in axes:
        a=a.copy();a*=1 if a[np.argmax(np.abs(a))]>=0 else -1
        up=np.array([0.,1.,0.]) if abs(a[1])<.9 else np.array([0.,0.,1.])
        y=up-a*np.dot(a,up);y/=np.linalg.norm(y);R=np.array([a,y,np.cross(a,y)])
        q=points@R.T;ql=q.min(0);qh=q.max(0);s=qh-ql;qc=(qh+ql)*.5
        if not shape(s):continue
        rad=float(max(s[1:])*.5)
        if target_r and not .74<=rad/target_r<=1.12:continue
        if target_w and not .57<=s[0]/target_w<=1.50:continue
        v=q-qc;rr=np.linalg.norm(v[:,1:],axis=1)
        outer=v[rr>.88*rad]
        if len(outer)<12:continue
        bins=np.floor((np.arctan2(outer[:,1],outer[:,2])+np.pi)*(16/(2*np.pi))).astype(int)%16
        if len(np.unique(bins))<15:continue
        score=abs(s[1]-s[2])/rad+(abs(1-rad/target_r) if target_r else 0)+(abs(1-s[0]/target_w) if target_w else 0)
        valid.append((score,R,qc@R,s))
    if not valid:return None
    valid.sort(key=lambda t:t[0])
    if len(valid)>1 and valid[1][0]-valid[0][0]<.10 and abs(np.dot(valid[1][1][0],valid[0][1][0]))<.94:return None
    _,R,c,s=valid[0];return R,c,s

def identify_tire_names(blocks,nominal):
    """For unnamed wheel groups require source nominal dimensions and one uniquely
    matching exterior cylinder; a tiny disc or steering column cannot stand in.
    """
    if not nominal or not nominal.get('radius') or not nominal.get('width'):return set()
    groups=defaultdict(list)
    for m in blocks:groups[m.name].append(m)
    possible=set()
    for name,group in groups.items():
        view=wheel_axis_view(group,nominal)
        if view is None:continue
        rot,c,sp=view
        if not (.96<=.5*max(sp[1:])/nominal['radius']<=1.04 and .68<=sp[0]/nominal['width']<=1.25):continue
        q=(np.vstack([m.P for m in group])-c)@rot.T
        rr=np.linalg.norm(q[:,1:],axis=1);radius=.5*max(sp[1:])
        if rr.max()>1.10*radius:continue
        skin=q[rr>.90*radius]
        if len(skin)<15:continue
        bins=np.floor((np.arctan2(skin[:,1],skin[:,2])+np.pi)*(16/(2*np.pi))).astype(int)%16
        if len(np.unique(bins))>=15:possible.add(name)
    return possible if len(possible)==1 else set()
