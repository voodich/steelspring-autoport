"""Source pane semantics -> finite local perimeter beams and exact final CARB triangle ordinals.
Opt-in for SteelSpring 0.4.4. Never mutates the physical rig or original CARB/skin.
"""
import collections, hashlib, re, struct
import numpy as np
# The stored threshold is IEEE binary32; use the same exact legal endpoints as the C++ loader (.01f, .45f).
WIRE_MIN_THRESHOLD, WIRE_MAX_THRESHOLD = struct.unpack('<2f', struct.pack('<2f', .01, .45))
KINDS=('general','windshield','door','quarter','roof','rear')
EXCLUDE=('headlight','taillight','headlamp','taillamp','brakelight','foglamp','foglight','lightglass','glasslight','reflector','3rdbrake','thirdbrake','indicator','lamp','signal','flare','mirror','dash','gauge','instrument','broken','damage','_dmg','wiper','stickynote','decal','gasket','trim','seal','button','handle','regulator','channel','visor')
def simple(s):return re.sub(r'[^a-z0-9]+','',str(s).lower())
def tint_token(raw):
    # Split separators and CamelCase before matching. "flatintake" is not "tint".
    raw = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(raw))
    raw = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", raw)
    return bool(re.search(r"(?:^|[^a-z0-9])tint(?:ed)?(?:$|[^a-z0-9]|[0-9])",raw,re.I))

def edit(m,overrides):
    return overrides.get((m.name,m.part,m.material),overrides.get('|'.join((m.name,m.part,m.material)),overrides.get(m.name+'|'+m.material,overrides.get(m.name))))
def position_kind(m,bounds):
    # Anonymous *translucent* panes only. Demand shape, outward normal and cabin
    # height/lateral position together; spatial overlap alone is not evidence.
    if bounds is None or len(m.P)<4:return None
    lo,hi=bounds;span=hi-lo
    if np.min(span)<.15:return None
    P=m.P;mid=P.mean(0);local=(mid-lo)/span;extent=np.ptp(P,axis=0)
    if local[1]<.56 or not (.10<local[2]<.94):return None
    def flat(p):
        if len(p)<4:return None
        e,v=np.linalg.eigh(np.cov(p.T));return abs(v[:,0]) if np.isfinite(e).all() and e[1]>.005 and e[0]<.045*e[1] else None
    n=flat(P)
    if n is not None and local[1]>.77 and n[1]>.81 and extent[0]>.24*span[0] and extent[2]>.18 and abs(local[0]-.5)<.2:return 4
    if local[2]<.57:return None
    for side in (-1,1):
        ids=(P[:,0]-(lo[0]+hi[0])*.5)*side>.30*span[0];closed=P[ids]
        if len(closed)<4:continue
        ns=flat(closed);ext=np.ptp(closed,axis=0)
        if ns is not None and ns[0]>.78 and ext[1]>.17 and ext[2]>.24 and ext[1]*ext[2]>.1 and np.mean(np.abs(P[:,0]-(lo[0]+hi[0])*.5))>.32*span[0]:return 3
    return None

def kind_of(m,palette,overrides,bounds=None):
    n,mn,own=map(simple,(m.name,m.material,m.part))
    override=edit(m,overrides)
    if override in ('body','hide','hidden') or any(k in n+' '+mn+' '+own for k in EXCLUDE if k!='_dmg') or any('dmg' in x for x in (n,mn)):return None
    labels=' '.join((n,own));a=(n+' '+mn).lower()
    # Light lenses/LED panels, reflectors and chassis accessories are not cabin panes.
    if any(v in n+' '+mn+' '+own for v in ('ledglass','ambilight','brakelight','glassredtail','bloom','bumper','chassis','lightcover','leuchte','fender','cracks','glassinvisible')):return None
    if 'light' in n and 'backlight' not in n:return None
    if (m.name,m.part) in getattr(palette,'source_rear_optical_assemblies',set()) and override!='glass':return None
    if 'sideskirt' in n and override!='glass':return None
    glass_name=any(s in n for s in ('glass','window','windscreen','windshield','backlight','panoramic','sunroof','moonroof','opera'))
    glass_mat=any(s in mn for s in ('glass','window','windscreen','windshield','backlight','glazing')) or tint_token(m.material)
    # Never label frames, panels, motors, trim or a sticker that happens to be in a window mesh.
    if any(v in mn for v in ('metal','plastic','chrome','rubber','paint','cloth','leather','frame','bodycolor','blackout')) and override!='glass':return None
    if not glass_mat and override!='glass':
        mat,stage=palette.matdef(m.material) if palette else ({},{})
        def scalar(v):
            try:return float(v)
            except (TypeError,ValueError):return 1.
        color=stage.get('baseColorFactor',stage.get('diffuseColor',[]))
        alpha=min(scalar(stage.get('opacityFactor',1)),scalar(color[3]) if isinstance(color,(tuple,list)) and len(color)==4 else 1.)
        transparent=.015<alpha<.95 or bool(mat.get('translucent') and not mat.get('alphaTest'))
        if not (transparent or (glass_name and mn in ('default','material',''))):return None
        # Transparency alone is not proof: door LEDs, radiators, grille and trim can be translucent. Unknown materials require an explicit source-pane group, else a manual override.
        if not glass_name:return position_kind(m,bounds) if transparent and not any(s in labels for s in ('door','dashboard','seat','engine','radiator','badge','grille','interior')) else None
        if not glass_name and not glass_mat:
            # Unknown transparent material must have pane-like proportions in the cabin region.
            P=m.P;ext=np.linalg.eigvalsh(np.cov(P.T));bb=np.ptp(P,axis=0)
            if not np.all(np.isfinite(ext)) or ext[2]<.006 or ext[1]<.002 or ext[0]>.12*ext[1] or max(bb)<.22:return None
    # A generic boot/hatch mesh can reuse a glass material for a badge or
    # the tiny brake-strip cover. With no source window group, a sliver is
    # not proof of rear glazing. Never drop its visible geometry.
    if not glass_name and glass_mat and override!='glass' and any(x in labels for x in ('tailgate','trunk','hatch')):
        points=m.P[np.unique(m.I)]
        if len(points)<3:return None
        e=np.linalg.eigvalsh(np.cov(points.T))
        if not np.all(np.isfinite(e)) or e[1] < .00010:return None
        span=np.ptp(points,axis=0)
        if span[0]<.16 and span[1]<.12:return None
    if 'quarter' in labels or 'cargo' in labels or 'opera' in labels or 'rearside' in labels:return 3
    if any(x in labels for x in ('roof','panoram','moonroof','sunroof')):return 4
    if 'door' in labels:return 2
    if 'windscreen' in a or 'windshield' in a:return 1
    if any(x in labels for x in ('tailgate','trunk','hatch','backlight','backglass','rearwindow','rearglass','rearwind')):return 5
    if 'sideglass' in labels:return 3
    # Some sources embed a real panoramic pane as a glass-only primitive in
    # the main body mesh. Reuse the existing cabin/planarity/size/normal proof
    # after all explicit semantic checks; never promote an interior accessory.
    if glass_mat and not glass_name and not any(k in labels for k in ('interior','dash','seat','engine','accessory')) and position_kind(m,bounds)==4:
        q=m.P[np.unique(m.I)];ext=np.ptp(q,axis=0);lo,hi=bounds
        if (ext[0]>.25*(hi[0]-lo[0]) and ext[2]>.35 and ext[1]<.16*min(ext[0],ext[2]) and np.median(q[:,1])>lo[1]+.86*(hi[1]-lo[1]) and abs(np.median(q[:,0])-(hi[0]+lo[0])*.5)<.10*(hi[0]-lo[0]) and np.median(np.abs(m.N[:,1]))>.94):return 4
    return 0
def groups(meshes,rig,I,valid,palette=None,overrides=None):
    overrides=overrides or {};F=np.asarray(I,dtype=np.int64);S=np.asarray(valid,bool);off=0;entry=[];P=np.array([n['pos'] for n in rig['nodes']]);Z=np.array([n['zone'] for n in rig['nodes']])
    midx=.5*(P[:,0].max()+P[:,0].min());yc=P[:,1].min()+.44*np.ptp(P[:,1])
    raw=[];tag=[];index={}
    for m in meshes:
        kind=kind_of(m,palette,overrides,(P.min(0),P.max(0)));tags=np.full(len(m.I),-1,dtype='i4')
        if kind is not None:
            owner=rig.get('mesh_groups',{}).get(m.name)
            # Original JBeam glass on a tailgate is sometimes an accessory part (not a panel itself).
            if owner is None and kind in (2,5):
                part=simple(m.part)
                candidate=[g for g in rig.get('part_groups',{}) if simple(g.split(':')[0]).replace('door','door') in part or (('tailgateglass' in part or 'hatchglass' in part) and 'tailgate' in simple(g.split(':')[0]))]
                if len(candidate)==1:owner=candidate[0]
            ismanual=edit(m,overrides)=='glass'
            geom=m.P[m.I];cent=geom.mean(1);mkey=re.sub(r'(?i)(?:_int(?:erior)?|_inside|_outer|_inner|_ext(?:erior)?)$','',m.name)
            # Corresponding inside/outside shells with the same semantic owner must break as one.
            side_axis=kind in (2,3) or kind==0 and np.ptp(m.P[:,0])>1.0 and np.mean(abs(m.P[:,0]-midx))>.45
            for side in (-1,1) if side_axis else (0,):
                mask=(cent[:,0]>=midx) if side>0 else (cent[:,0]<midx) if side<0 else np.ones(len(cent),bool)
                if not np.any(mask):continue
                if kind==0 and not ismanual and not any(s in simple(m.name)+simple(m.material) for s in ('glass','window','wind','glazing')) and not (tint_token(m.name) or tint_token(m.material)):
                    mask &= cent[:,1]>yc
                if not np.any(mask):continue
                key=(kind,owner,mkey,side)
                if key not in index:index[key]=len(entry);entry.append({'id':mkey+(':'+str(side) if side else ''),'kind':kind,'owner':owner,'side':side,'pos':[],'meshes':set()})
                j=index[key];entry[j]['pos'].append(geom[mask].reshape(-1,3));entry[j]['meshes'].add(m.name+'|'+m.material);tags[mask]=j
        raw.append(tags);off+=len(m.I)
    labels=np.concatenate(raw)[S];assert len(labels)==len(F)
    beams=np.array([(b['a'],b['b']) for b in rig['beams']],dtype='i4')
    out=[];warnings=[]
    for i,e in enumerate(entry):
        tri=np.flatnonzero(labels==i);owner=e['owner']
        if not len(tri):continue
        pos=np.unique(np.vstack(e['pos']),axis=0)
        if len(pos)<3:continue
        loose=e['kind']==2 and owner is None
        panel=rig.get('part_groups',{}).get(owner,[])
        if loose:
            # Disconnected doors must never acquire a glass binding to a roof pillar.
            # Only choose a real door group after a unique physical fit, or report unsupported.
            candidates=[]
            for g,d in rig.get('part_groups',{}).items():
                if 'door' not in simple(g):continue
                gp=P[d];dist=np.linalg.norm(gp-pos.mean(0),axis=1)
                if e['side'] and np.mean((gp[:,0]-midx)*e['side'])<.1:continue
                candidates.append((np.mean(np.sort(dist)[:min(4,len(dist))]),g,d))
            candidates.sort()
            if candidates and candidates[0][0]<.95 and (len(candidates)==1 or candidates[1][0]>candidates[0][0]+.15):
                _,owner,panel=candidates[0]
            else:warnings.append(e['id']+': unresolved door ownership');continue
        pool=np.asarray(panel if panel else np.flatnonzero(Z!=4),dtype='i4')
        if e['side']:pool=pool[(P[pool,0]-midx)*e['side']>-.03]
        if len(pool)<3: warnings.append(e['id']+': insufficient support');continue
        center=pos.mean(0);q=pos-center;_,_,basis=np.linalg.svd(q,full_matrices=False)
        # Intersect 16 tangents with actual authored glass outline before searching nearby supports.
        a=np.arange(16)*2*np.pi/16;dirs=np.cos(a)[:,None]*basis[0]+np.sin(a)[:,None]*basis[1];corners=np.unique(np.argmax(q@dirs.T,axis=0))
        anchors=np.vstack((pos[corners],(pos[corners]+center)*.5))
        d=np.linalg.norm(P[pool,None]-anchors,axis=2)
        nids=set(map(int,pool[np.argmin(d,axis=0)]))
        near=pool[np.argsort(d.min(1),kind='stable')[:min(16,len(pool))]]
        # Include shortest local perimeter links in the reduced graph, not mounts across parts.
        rank={int(k):float(d[j].min()) for j,k in enumerate(pool)}
        active=set(near)|nids
        bid=[j for j,(u,v) in enumerate(beams) if u in active and v in active and max(rank[u],rank[v])<max(.65,min(1.05,np.linalg.norm(np.ptp(pos,axis=0))*.55)) and (u in nids or v in nids)]
        bid.sort(key=lambda j:((Z[beams[j,0]]==0 and Z[beams[j,1]]==0),max(rank[beams[j,0]],rank[beams[j,1]]),np.linalg.norm(P[beams[j,0]]-P[beams[j,1]]),j))
        bid=bid[:min(18,max(4,len(nids)*2))]
        # The safety cell is projected to a rigid shape by the mobile solver.
        # Its cell->cell links can never register pane strain. Retain the local
        # aperture nodes for visual binding, but also listen to actual racking
        # members running FROM that rim into a nearby pillar. Never use a door
        # hinge/mount or an unrelated underbody break as a substitute.
        if not panel and not any(Z[u]!=0 or Z[v]!=0 for u,v in beams[bid]):
            near_rim=max(.30,min(.50,np.linalg.norm(np.ptp(pos,axis=0))*.30))
            near_pillar=max(.60,min(1.05,np.linalg.norm(np.ptp(pos,axis=0))*.70))
            brace=[]
            for j,(u,v) in enumerate(beams):
                if u not in rank or v not in rank or (Z[u]==0)==(Z[v]==0):continue
                if min(rank[u],rank[v])>near_rim or max(rank[u],rank[v])>near_pillar:continue
                if abs(P[u,1]-P[v,1])>.85 or np.linalg.norm(P[u]-P[v])>1.5:continue
                brace.append((max(rank[u],rank[v]),min(rank[u],rank[v]),j))
            brace.sort()
            if brace:bid.extend(j for _,_,j in brace[:8])
            else:warnings.append(e['id']+': rigid cage only; no nearby deformable perimeter brace')
        bid=sorted(set(bid));support=sorted(set(map(int,beams[bid].ravel())))
        if len(support)<3 or not bid or np.linalg.matrix_rank(P[support]-P[support].mean(0),tol=.015)<2:
            warnings.append(e['id']+': no local noncollinear perimeter');continue
        out.append(dict(id=e['id'],kind=e['kind'],meshes=sorted(e['meshes']),owner=owner,nodes=support,beams=bid,tri=tri.tolist(),threshold=float(.055 if e['kind'] in (3,4) else .07)))
    return out,warnings
def source_rules(panes,selected,lamp_lists,notes):
    """Use literal per-flexbody glass deformation triggers only when uniquely identified.
    Reused BeamNG group names are looked up in the owning selected part, never globally."""
    from autoport_profile import table
    trigger={};conflict=set()
    for part,obj in selected.items():
        by_group=collections.defaultdict(list)
        for b in table(obj.get('beams')):
            name=b.get('deformGroup');v=b.get('deformationTriggerRatio')
            if isinstance(name,str) and name and isinstance(v,(float,int)) and not isinstance(v,bool) and .01<=v<=.45:
                by_group[name].append(float(v))
        for f in table(obj.get('flexbodies')):
            n=f.get('mesh');g=f.get('deformGroup')
            if not isinstance(n,str) or not isinstance(g,str) or not g:continue
            val=set(by_group.get(g,[]))
            if len(val)==1:
                v=val.pop()
                if n in trigger and trigger[n]!=v:conflict.add(n)
                trigger[n]=v
    protected=set(x for slot in lamp_lists for x in slot)
    result=[]
    for p in panes:
        names={x.split('|',1)[0] for x in p['meshes']}
        t={trigger[n] for n in names if n in trigger and n not in conflict}
        if len(t)==1:p['threshold']=t.pop();p['threshold_source']='source JBeam deformationTriggerRatio'
        else:p['threshold_source']='local visual perimeter fallback'
        if protected.intersection(p['tri']):
            p['tri']=[v for v in p['tri'] if v not in protected];notes.add('Excluded sourced light lens faces from pane '+p['id'])
        if p['tri']:result.append(p)
    return result

def pack(car,panes):
    t=struct.unpack_from('<I',car,24)[0]//3;data=bytearray(struct.pack('<II32sI',1,t,hashlib.sha256(car).digest(),len(panes)))
    for p in panes:
        data+=struct.pack('<IIIfI',p['kind'],len(p['nodes']),len(p['beams']),p['threshold'],len(p['tri']))
        for key in ('nodes','beams','tri'):data+=np.asarray(p[key],dtype='<u4').tobytes()
    validate(car,data);return bytes(data)
def validate(car,b):
    if len(b)<44:raise ValueError('short GLAS')
    N,B,W,V,I=struct.unpack_from('<5I',car,8);v,t,h,n=struct.unpack_from('<II32sI',b)
    if v!=1 or t!=I//3 or h!=hashlib.sha256(car).digest() or not 1<=n<=min(t,2048):raise ValueError('invalid GLAS header')
    seen=set();o=44;total_sensors=0
    for _ in range(n):
        if o+20>len(b):raise ValueError('truncated GLAS pane')
        k,c,d,y,f=struct.unpack_from('<IIIfI',b,o);o+=20
        if k>5 or not 3<=c<=min(N,128) or not 1<=d<=min(B,256) or not WIRE_MIN_THRESHOLD<=y<=WIRE_MAX_THRESHOLD or not 1<=f<=t or o+4*(c+d+f)>len(b):raise ValueError('invalid GLAS counts')
        total_sensors+=d
        if total_sensors>32768:raise ValueError("GLAS sensor budget exceeded")
        arrays=[]
        for l,cap in ((c,N),(d,B),(f,t)):
            ids=np.frombuffer(b,dtype='<u4',count=l,offset=o);o+=l*4
            if (np.diff(ids.astype('i8'))<=0).any() or ids[-1]>=cap:raise ValueError('invalid GLAS list')
            arrays.append(set(map(int,ids)))
        nodes,links,faces=arrays
        for link in links:
            if not set(struct.unpack_from('<II',car,28+20*N+24*link))<=nodes:raise ValueError('GLAS beam not on pane perimeter')
        if seen&faces:raise ValueError('overlapping GLAS faces')
        seen|=faces
    if o!=len(b):raise ValueError('trailing GLAS bytes')

