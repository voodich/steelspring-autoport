"""Mobile reduced node-beam rig from selected, statically parsed JBeam and normalized DAE meshes.
No Lua, scripts, external paths, Python eval or runtime BeamNG interpretation.
"""
import math
import re
from collections import defaultdict
import numpy as np
from autoport_profile import num,clip,variables,table,canonical_wheel,infer_profile,pack_powertrain,wheel_setup,fuel_mass_estimate,named_tire_dimensions

def scalar(v,var,default=0):
    q=num(v,var)
    if q is not None:return q
    # Deliberately only one literal +/- constant for common mirrored wheel slot offsets.
    if isinstance(v,str):
        m=re.fullmatch(r'\$=\s*(\$[A-Za-z0-9_]+)\s*([+-])\s*(\d+(?:\.\d+)?)\s*',v)
        if m and m[1] in var:return var[m[1]]+float(m[3])*(1 if m[2]=='+' else -1)
    return default

from autoport_wheel_frame import part_frames,apply_node_frame

def samples(p,limit=35000):
    a=np.asarray(p,dtype=float)
    if a.ndim!=2 or a.shape[1]!=3 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Invalid normalized geometry coordinates')
    return a[::max(1,math.ceil(len(a)/limit))]

def mesh_records(geometry):
    rec=[]
    for m in geometry.get('meshes',[]):
        if not isinstance(m,dict):continue
        pos=samples(m.get('positions'))
        rec.append({'name':str(m.get('name','')), 'part':str(m.get('part','')), 'pos':pos,'center':np.mean(pos,axis=0),'extents':np.ptp(pos,axis=0)})
    return rec

def reduce_points(points,target):
    # Deterministic farthest-point medoids retain extremes and real source locations.
    # raw weighted nodes are subsequently assigned back to selected representatives.
    p=np.asarray(points,dtype=float)
    if len(p)<=target:return np.arange(len(p),dtype=int)
    start=int(np.argmin(np.sum((p-p.mean(axis=0))**2,axis=1)))
    picked=[start];dist=np.sum((p-p[start])**2,axis=1)
    for _ in range(target-1):
        j=int(np.argmax(dist))
        if dist[j]<1e-8:break
        picked.append(j);dist=np.minimum(dist,np.sum((p-p[j])**2,axis=1))
    return np.array(picked,dtype=int)

def read_source(parts,config,scale,offset,source_axes,warnings):
    var=variables(parts,config);frames=part_frames(parts,config)
    byid={};links=[];bad=0;dup=0
    for part,obj in parts.items():
        frame=frames.get(part,{})
        for r in table(obj.get('nodes')):
            ident=r.get('id');xyz=[num(r.get(k),var) for k in ('posX','posY','posZ')]
            if not isinstance(ident,str) or not ident or any(q is None for q in xyz):
                bad+=1;continue
            if len(byid)>=20000:raise ValueError('Selected static node budget exceeds 20k')
            p=np.array(xyz)
            # BeamNG slot offset x is mirrored on the two vehicle sides.
            p=apply_node_frame(p,frame,r,var)
            if source_axes=='beamng':p=np.array([-p[0],p[2],p[1]])
            p=p*scale+offset
            mass=num(r.get('nodeWeight'),var)
            if mass is not None:mass=clip(mass,.05,400)
            if ident in byid:dup+=1
            byid[ident]={'id':ident,'pos':p,'mass':mass,'part':part,'raw':r}
        for r in table(obj.get('beams')):
            a=r.get('id1:',r.get('id1'));b=r.get('id2:',r.get('id2'))
            if not isinstance(a,str) or not isinstance(b,str) or a==b:continue
            if len(links)>=150000:raise ValueError('Selected static beam budget exceeds 150k')
            links.append((a,b,r))
    if bad:warnings.append(f'{bad} invalid/dynamic node coordinate rows omitted')
    if dup:warnings.append(f'{dup} repeated selected node ids merged')
    return byid,links,var

def panel_kind(s):
    s=s.lower()
    if any(w in s for w in ('glass','window','handle','trim','mirror','hinge','latch','badge','light','vent','spoiler','grille','grill','liner','gasket','reflector','logo','chrome','plate','chassis','subframe','frame','body','doorpanel','door_panel','support','reinforcement','pillar','sill','interior','trunkbin','trunk_bin','engine_covers')):return None
    if 'bumper' in s:return 'bumper'
    if any(w in s for w in ('hood','bonnet','clamshell','frunk','nosecone')) or re.search(r'(?:^|[_-])nose(?:$|[_-])',s):return 'hood'
    if any(w in s for w in ('trunk','tailgate','decklid','bootlid','hatch','engine_cover','enginecover')) or re.search(r'(?:^|[_-])tail(?:$|[_-])',s):return 'trunk'
    if 'door' in s:return 'door'
    if 'fender' in s or 'wing' in s:return 'fender'
    return None

def semantic_panel_roles(parts):
    # Source-authored slot/name is useful on mods where part IDs and all mesh IDs
    # are opaque. Do not assign arbitrary geometry by position or by all child slots.
    result={}
    for part,obj in parts.items():
        labels=[obj.get('slotType'),(obj.get('information') or {}).get('name') if isinstance(obj.get('information'),dict) else None]
        roles={panel_kind(str(x)) for x in labels if isinstance(x,str)}-{None}
        if len(roles)==1 and not panel_kind(part) and not any(k in part.lower() for k in ('doorpanel','handle','trim','glass','hinge','latch','mirror','body','frame','gasket','liner','window','lock','badge','skin','molding','cover')):
            result[part]=roles.pop()
    return result

def panel_groups(rec,semantic=None):
    out={};mapping={};owners=defaultdict(list)
    for m in rec:
        owner_kind=panel_kind(m['part']) or (semantic or {}).get(m['part']);mesh_kind=panel_kind(m['name'])
        kind=owner_kind or mesh_kind
        if not kind or max(m['extents'])<.32 or len(m['pos'])<10:continue
        # A symmetric multi-door/fender owner is split by actual visible side.
        side='L' if m['center'][0]<0 else 'R'
        end='F' if m['center'][2]<0 else 'R'
        # A broad body/subframe owner is never itself a detachable panel.
        # Only the individually identified closure mesh may acquire that group.
        key=m['part'] if owner_kind else 'mesh:'+m['name']
        if kind in ('door','fender'):key+=f':{end}{side}'
        if kind=='bumper':key+=f':{end}'
        g=out.setdefault(key,{'kind':kind,'owner':m['part'] if owner_kind else '', 'meshes':[]})
        g['meshes'].append(m)
        mapping[m['name']]=key
        if owner_kind:owners[m['part']].append(key)
    # Bind same-owner child mesh to the nearest actual panel, not unrelated parts.
    for m in rec:
        if m['name'] in mapping:continue
        poss=list(dict.fromkeys(owners.get(m['part'],[])))
        if poss:
            key=min(poss,key=lambda k:np.linalg.norm(m['center']-np.mean([a['center'] for a in out[k]['meshes']],axis=0)))
            mapping[m['name']]=key;out[key]['meshes'].append(m)
    return out,mapping

def _wheel_rows(parts,var):
    wraw={};hub_rows={};opts={'F':{},'R':{}}
    propkeys=('radius','tireRadius','tireWidth','wheelWidth','hubWidth','wheelOffset')
    for part,obj in parts.items():
        for t in ('pressureWheels','wheels','hubWheels'):
            # Rim and tire parts often contain only property dictionaries; their
            # spindle rows were declared separately by suspension. Resolve the
            # axle from their selected slot and merge literal tire/rim dimensions.
            tab=obj.get(t,[])
            if isinstance(tab,list):
                slot=str(obj.get('slotType',''))+'_'+part
                m=re.search(r'(?:^|_)([FR])(?:_|$)',slot,re.I)
                if m:
                    for entry in tab:
                        if isinstance(entry,dict):
                            opts[m[1].upper()].update({k:v for k,v in entry.items() if k in propkeys})
            for r in table(tab):
                name=canonical_wheel(r.get('name'))
                if not name:continue
                x=wraw.setdefault(name,{})
                endpoints=(r.get('node1:',r.get('node1')),r.get('node2:',r.get('node2')))
                if all(isinstance(a,str) for a in endpoints):
                    hub_rows.setdefault(name,{})[str(r.get('name'))]=(tuple(sorted(endpoints)),num(r.get('wheelOffset'),var,0))
                for k,v in r.items():
                    if v is not None:x[k]=v
                opts[name[0]].update({k:v for k,v in r.items() if k in ('radius','tireRadius','tireWidth','wheelWidth','hubWidth','wheelOffset')})
    return wraw,opts,hub_rows

def literal_wheel_centers(parts,config,raw,var=None):
    """Authoritative wheel hub locations; only actual literal source hubs,
    without visual DAE editor placement or floor snapping. Input raw is
    already in desired output coordinates from read_source.
    """
    var=variables(parts,config) if var is None else var
    wraw,opts,hub_rows=_wheel_rows(parts,var)
    out={};named_sizes=named_tire_dimensions(config)
    for name in ('FL','FR','RL','RR'):
        r=wraw.get(name,{})
        opt={**r,**opts[name[0]]}
        ids=[opt.get('node1:',opt.get('node1')),opt.get('node2:',opt.get('node2'))]
        if not all(x in raw for x in ids):continue
        ra=next((x for x in (num(opt.get('radius'),var),num(opt.get('tireRadius'),var)) if x is not None and .15<=x<=1.2),None)
        wi=next((x for x in (num(opt.get('tireWidth'),var),num(opt.get('wheelWidth'),var),num(opt.get('hubWidth'),var)) if x is not None and .07<=x<=.8),None)
        # Missing stock tire dimensions may be encoded directly in the .pc part name.
        radius_origin='literal wheel/tire radius' if ra is not None else 'unavailable'
        if name[0] in named_sizes:
            nominal_radius,nominal_width,source_name=named_sizes[name[0]]
            if ra is None:ra=nominal_radius;radius_origin='nominal tire size from selected part code '+source_name
            if wi is None:wi=nominal_width
        pt=np.mean([raw[x]['pos'] for x in ids],axis=0)
        dual=list(hub_rows.get(name,{}).values())
        wo=num(opt.get('wheelOffset'),var,0)
        if len(dual)>1:
            if len({a[0] for a in dual})!=1:raise ValueError(f'{name}: multiple distinct physical hubs, unsupported by four-wheel solver')
            wo=float(np.mean([a[1] for a in dual]))
            if wi is not None:
                shifts=[a[1] for a in dual];wi=min(.8,wi+max(shifts)-min(shifts))
        pt[0]-=np.sign(pt[0])*wo
        if not np.isfinite(pt).all():continue
        out[name]={'name':name,'center':pt.tolist(),'radius':ra,'width':wi,
                   'dual_count':max(1,len(dual)), 'provenance':'literal source hub/slot offset','radius_provenance':radius_origin}
    return out


def missing_axle_mounts(parts,config,var):
    """Partial axes of absent stock wheel slots. Never claim an exact spindle
    or track: x is relative to the missing stock wheel's two local hub nodes.
    Restrict to simple frames and conventional paired wheel slots only.
    """
    active=config.get('parts',{})
    if not isinstance(active,dict):return {}
    frames=part_frames(parts,config);planes=defaultdict(set)
    for part,obj in parts.items():
        for section in ('slots2','slots'):
            for r in table(obj.get(section)):
                slot=r.get('name',r.get('type',r.get('slotType')))
                match=re.fullmatch(r'wheel_([FR])(?:_[0-9]+)?',slot or '',re.I) if isinstance(slot,str) else None
                if not match:continue
                child=active.get(slot,r.get('default'))
                if not isinstance(child,str) or not child or child in parts:continue
                frame={**frames.get(part,{}),**{k:v for k,v in r.items() if isinstance(k,str) and re.fullmatch(r'node(?:Rotate|Move|Offset)[0-9]?',k)}}
                if set(frame)!={'nodeOffset'} or not isinstance(frame['nodeOffset'],dict):continue
                off=frame['nodeOffset'];y=num(off.get('y'),var);z=num(off.get('z'),var)
                if y is None or z is None:continue
                planes[match[1].upper()].add((y,z))
    return {ax:next(iter(ps)) for ax,ps in planes.items() if len(ps)==1}


def estimated_arch_tracks(meshes,mount,offset,scale,nominal,width):
    """Estimate tire lateral centres from both visible outer wheel-arch lips
    only when OEM wheel JBeam is absent. Never label this an OEM hub or rim."""
    shell=[]
    for m in meshes:
        key=str(m.get('name',''))+'_'+str(m.get('part',''))
        if not re.search(r'(?:^|[_./-])(?:body|unibody|fender|quarter)(?:$|[_./-])',key,re.I):continue
        p=np.asarray(m.get('positions',[]),dtype=float)
        if p.ndim==2 and p.shape[1]==3 and len(p):shell.append(p)
    if not shell:return {}
    pts=np.vstack(shell);out={}
    for ax,(z,y) in mount.items():
        size=nominal.get(ax)
        if not size:continue
        radius,w,_=size;center_z=z*scale+offset[2];center_y=y*scale+offset[1]
        r=np.hypot(pts[:,1]-center_y,pts[:,2]-center_z)
        angles=np.degrees(np.arctan2(pts[:,1]-center_y,pts[:,2]-center_z))
        pair={}
        for side,sign in (('L',-1),('R',1)):
            lateral=sign*(pts[:,0]-offset[0])
            region=(lateral>width*.33)&(lateral<width*.52)&(r>radius*.63)&(r<radius*1.35)
            lips=[]
            for a in range(24,157,12):
                take=region&(np.abs(angles-a)<7)
                if np.any(take):
                    edge=float(r[take].min())
                    lip=float(np.max(lateral[take&(r<=edge+.009)]))
                    lips.append((a,lip))
            if len(lips)<6 or lips[-1][0]-lips[0][0]<90:continue
            val=np.array([v for _,v in lips])
            if np.quantile(val,.85)-np.quantile(val,.15)>.09:continue
            halftrack=float(np.median(val))-w*.5
            if width*.29<halftrack<width*.49:pair[side]=halftrack
        if len(pair)==2 and abs(pair['L']-pair['R'])<=.06:
            # Preserve authored body asymmetry; no unverified toe or offset.
            for side,sign in (('L',-1),('R',1)):out[ax+side]=offset[0]+sign*pair[side]
    return out


def wheels_from_source(parts,raw,var,geometry,lo,hi,warnings,config=None):
    wraw,opts,hub_rows=_wheel_rows(parts,var)
    # Assembled geometry remains fallback if no credible literal hub is present.
    literal_centers=literal_wheel_centers(parts,config or {},raw,var)
    specs={}
    for w in geometry.get('wheels',[]) or []:
        name=canonical_wheel(w.get('side_axle',w.get('name',w.get('id'))))
        if not name:
            name=canonical_wheel(str(w.get('axle',''))+str(w.get('side','')))
        if name:
            q=np.asarray(w.get('center',[]),dtype=float)
            if q.shape==(3,) and np.isfinite(q).all():specs[name]={'center':q,'radius':num(w.get('radius')),'width':num(w.get('width')),'provenance':'assembled geometry'}
    height=hi[1]-lo[1];width=hi[0]-lo[0];length=hi[2]-lo[2]
    est_radius=clip(height*.24,.24,.55)
    mount=missing_axle_mounts(parts,config or {},var) if geometry.get('beamng_wheel_mounts') else {}
    off=np.asarray(geometry.get('offset',[0,0,0]),dtype=float);scale=geometry.get('scale',1.0)
    # Reject conflicting front/rear/y-up conventions; if one side has no
    # physical wheel declaration there is no evidence for a paired axle.
    if not (set(mount)=={'F','R'} and all(n in wraw for n in ('FL','FR','RL','RR')) and
            length*.32<(mount['R'][0]-mount['F'][0])*scale<length*.92):mount={}
    tracks=estimated_arch_tracks(geometry.get('meshes',[]),mount,off,scale,named_tire_dimensions(config or {}),width) if mount else {}
    for name in ('FL','FR','RL','RR'):
        r=wraw.get(name,{})
        opt={**r,**opts[name[0]]}
        ra=next((x for x in (num(opt.get('radius'),var),num(opt.get('tireRadius'),var)) if x is not None and .15<=x<=1.2),None)
        wi=next((x for x in (num(opt.get('tireWidth'),var),num(opt.get('wheelWidth'),var),num(opt.get('hubWidth'),var)) if x is not None and .07<=x<=.8),None)
        q=specs.get(name);literal=literal_centers.get(name)
        if literal is not None:
            pt=np.asarray(literal['center'],dtype=float)
            if lo[2]-.10<=pt[2]<=hi[2]+.10 and abs(pt[0])>width*.15 and pt[1]>.08:
                if q is not None and np.linalg.norm(q['center']-pt)>.15:
                    warnings.append(f'{name}: DAE visual wheel display differs from physical source hub; source hub used')
                radius=literal['radius'] or ra
                if 'nominal tire size' in literal.get('radius_provenance',''):
                    warnings.append(f'{name}: '+literal['radius_provenance'])
                if radius is None:
                    fallback=num(geometry.get('fallback_wheel_radii',{}).get(name))
                    if fallback is not None and .15<=fallback<=1.2:
                        radius=fallback;warnings.append(f'{name}: estimated radius from available geometry or authored hub ground')
                    elif q is not None and q.get('radius') is not None and .15<=q['radius']<=1.2:
                        radius=q['radius'];warnings.append(f'{name}: nominal radius estimated from source wheel geometry')
                q={'center':pt,'radius':radius,'width':literal['width'] or wi,'provenance':'literal source hub/slot offset'}
        if not q:
            q={'center':np.array([(-1 if name[1]=='L' else 1)*width*.42,est_radius,lo[2]+length*.22 if name[0]=='F' else hi[2]-length*.22]),'radius':ra,'width':wi,'provenance':'estimated from bounds'}
            if name[0] in mount:
                lon,up=mount[name[0]];z=lon*scale+off[2];y=up*scale+off[1]
                if lo[2]-.1<z<hi[2]+.1 and .08<y<1.6:
                    q['center'][1:]=[y,z]
                    q['provenance']='selected wheel mounting plane (longitudinal/height); lateral track estimated, stock spindle unavailable'
                    if name in tracks:
                        q['center'][0]=tracks[name]
                        q['provenance']='selected wheel mounting plane (longitudinal/height); lateral track estimated from visible wheel-arch lips and nominal tire width'
                    warnings.append(f'{name}: '+q['provenance'])
        radius=q.get('radius');radius=radius if radius is not None and .15<=radius<=1.2 else ra or est_radius
        wwidth=q.get('width');wwidth=wwidth if wwidth is not None and .07<=wwidth<=.8 else wi or clip(width*.13,.14,.40)
        c=q['center'].copy()
        # Align ground to actual tire; source slot center may differ a few centimeters.
        if abs(c[1]-radius)<=.15:c[1]=radius
        if not lo[2]-.20<=c[2]<=hi[2]+.20 or c[1]>.9+radius:
            raise ValueError(f'Wheel {name} has impossible normalized position')
        q.update(radius=float(radius),width=float(wwidth),center=c)
        q['steer']=bool(r.get('steerAxisUp:') or r.get('steerAxisDown:') or name[0]=='F')
        specs[name]=q
    if any(q['provenance']=='estimated from bounds' for q in specs.values()):
        warnings.append('Missing assembled/hub position; one or more wheel layouts estimated from body bounds')
    # Preserve real asymmetric wheel centers, but reject malformed crossed/overlapping axes.
    f=np.mean([specs[n]['center'][2] for n in ('FL','FR')]);r=np.mean([specs[n]['center'][2] for n in ('RL','RR')])
    if r-f<length*.32 or r-f>length*.92:raise ValueError('Implausible wheelbase after static selection')
    for ax in ('F','R'):
        if specs[ax+'R']['center'][0]-specs[ax+'L']['center'][0]<width*.38:
            raise ValueError('Implausible wheel track/handedness')
    return specs

def source_mass_or_estimate(literal,generated_mass,fuel_mass,geometry_mass,warnings):
    """Preserve valid source weight for the validated four-hub envelope.
    Do not silently turn a heavy truck into an unrelated light car.
    """
    source_mass=sum(literal)
    if len(literal)>=20 and source_mass>=450:
        total=source_mass+generated_mass+fuel_mass
        if total>8500:raise ValueError(f'Source-derived mass {total:.0f} kg exceeds verified 8500 kg four-hub runtime envelope')
        return max(520.,total),'sum of literal selected node weights + estimated generated wheels and fuel'
    warnings.append('Mass estimated; incomplete/implausible literal node weights')
    return geometry_mass,'estimated from normalized dimensions'

"""User-selected mobile damage calibration. Applies only to structure, never closures, hubs or safety-cell internals."""
def apply_crush_profile(rig,profile="source"):
    if not isinstance(profile,str) or profile not in ("source","hard","realistic","soft"):
        raise ValueError("Invalid crush_profile: expected source, hard, realistic or soft")
    if profile=="source":return None
    # Our reduction may join several source links or add connectivity braces. Set normalized strain,
    # not a misleading BeamNG-2000-Hz force multiplier. Yield of closures and wheel mounts is untouched.
    end,side={"hard":(1.15,1.08),"realistic":(.55,.82),"soft":(.30,.64)}[profile]
    nodes=rig["nodes"];beams=rig["beams"]
    counts=rig["autoport_report"]["adaptation_counts"]
    eligible=len(beams)-int(counts["panel_edges_and_mounts"])-int(counts["wheel_anchor_edges_added"])
    if not 0<=eligible<=len(beams):raise ValueError("Invalid reduced chassis beam range")
    changed=0
    for b in beams[:eligible]:
        a=nodes[b["a"]]["zone"];c=nodes[b["b"]]["zone"]
        if max(a,c)>3 or a==c==0:continue
        side_hit=a==3 or c==3
        k=side if side_hit else end
        if a==0 or c==0:k=.5*(1+k)   # transition into the reinforced passenger cell
        old=b["yield"];new=max(.012,min(b["strength"]-.035,old*k))
        if new!=old:b["yield"]=new;changed+=1
    return {"profile":profile,"changed_structural_yields":changed,"body_beams":eligible,
            "end_yield_scale":end,"sill_yield_scale":side,"type":"opt-in reduced-rig calibration, not measured crash safety",
            "protected":["rigid passenger cell","closures","wheel anchors","spring/damping","break thresholds"]}




def height_at(tris,x,z):
    if not len(tris):return None
    a=tris[:,0];u=tris[:,1]-a;v=tris[:,2]-a
    den=u[:,0]*v[:,2]-u[:,2]*v[:,0]
    den=np.where(abs(den)>1e-10,den,np.nan)
    b=((x-a[:,0])*v[:,2]-(z-a[:,2])*v[:,0])/den
    c=(u[:,0]*(z-a[:,2])-u[:,2]*(x-a[:,0]))/den
    ys=(a[:,1]+b*u[:,1]+c*v[:,1])[(b>=-1e-6)&(c>=-1e-6)&(b+c<=1.+1e-6)]
    return float(ys.max()) if len(ys) else None

def add_skin_sites(group,selected,raw,meshes):
    # No projected rectangles: both vertical rays must hit real source faces.
    from autoport_collision import hull_faces
    hood={(m['name'],m['part']) for m in group['meshes'] if panel_kind(m['name'])=='hood'}
    sheet=[m.P[m.I] for m in meshes if (m.name,m.part) in hood and len(m.I)]
    if not sheet:return [],[]
    sheet=np.concatenate(sheet)
    engines={}
    for x in raw.values():
        k=x['raw'].get('engineGroup')
        if not isinstance(k,(str,list)):continue
        if not any(isinstance(i,str) and i.lower() in ('engine_block','engineblock') for i in ([k] if isinstance(k,str) else k)):continue
        engines.setdefault(x['part'],[]).append(x['pos'])
    added=[];log=[]
    for owner,points in sorted(engines.items()):
        block=np.unique(np.array(points,dtype=float),axis=0);faces=hull_faces(block)
        if not faces:continue
        cap=block[np.array(faces,dtype=int)]
        # A real engine node cage may be rear-mounted or not even below this hood.
        lo,hi=block.min(0),block.max(0);span=hi-lo
        if min(span[0],span[2])<.15:continue
        for fx,fz in ((.5,.5),(.34,.21),(.66,.79)):
            x=lo[0]+fx*span[0];z=lo[2]+fz*span[2]
            top=height_at(cap,x,z);skin=height_at(sheet,x,z)
            if top is None or skin is None or not .014<skin-top<.42:continue
            # A depth/stiffener node below the motor is NOT an exterior sheet sample.
            close=False
            for q in list(selected)+added:
                if np.hypot(q[0]-x,q[2]-z)>min(.18,.30*min(span[0],span[2])):continue
                qtop=height_at(cap,q[0],q[2])
                if qtop is not None and q[1]-qtop>.012 and abs(q[1]-skin)<.065:
                    close=True;break
            if close:continue
            p=np.array((x,skin,z))
            if min(np.linalg.norm(p-q) for q in list(selected)+added)<.032:continue
            added.append(p);log.append({'source':owner,'method':'hood DAE triangle above authored engine_block JBeam hull','rest_gap_m':round(skin-top,5),'position':p.tolist()})
            if len(added)>=3:return added,log
    return added,log


def build_rig(selected_parts,config,geometry,*,source_axes='beamng',mass_regularization=.5,reference_mass_kg=None,mass_calibration_delta=None,mass_reference_source=None,collision_semantics=False):
    if source_axes not in ('beamng','normalized'):raise ValueError('Unsupported source axes')
    mass_regularization=num(mass_regularization)
    if mass_regularization is None or not 0<=mass_regularization<=1:raise ValueError('mass_regularization must be finite in [0,1]')
    warnings=[];rec=mesh_records(geometry)
    lo,hi=np.asarray(geometry['bounds'],dtype=float)
    if lo.shape!=(3,) or not np.isfinite([lo,hi]).all() or np.any(hi<=lo):raise ValueError('Invalid normalized vehicle bounds')
    width,height,length=hi-lo
    if not (1.05<=width<=3.5 and .5<=height<=4 and 2.3<=length<=9):raise ValueError('Unsupported vehicle dimensions for four-wheel car solver')
    scale=num(geometry.get('scale'),default=1);offset=np.asarray(geometry.get('offset',[0,0,0]),dtype=float)
    if not .1<=scale<=10 or offset.shape!=(3,) or not np.isfinite(offset).all():raise ValueError('Invalid shared normalization')
    raw,source_links,var=read_source(selected_parts,config,scale,offset,source_axes,warnings)
    wheels=wheels_from_source(selected_parts,raw,var,{**geometry,'beamng_wheel_mounts':source_axes=='beamng'},lo,hi,warnings,config)
    front=np.mean([wheels[n]['center'][2] for n in ('FL','FR')]);rear=np.mean([wheels[n]['center'][2] for n in ('RL','RR')])
    wb=rear-front;za=front+wb*.18;zb=rear-wb*.18
    groups,mesh_groups=panel_groups(rec,semantic_panel_roles(selected_parts) if collision_semantics else None)
    # Limit tiny/duplicate panel fragments and keep complete closures.
    group_keys=sorted(groups,key=lambda k:-sum(len(m['pos']) for m in groups[k]['meshes']))[:12]
    groups={k:groups[k] for k in group_keys};mesh_groups={k:v for k,v in mesh_groups.items() if v in groups}
    records=[];source_map={};part_groups={};anchors=[];beams=[];edge_set=set()
    def zone(p):
        return 1 if p[2]<za else 2 if p[2]>zb else 3 if abs(p[0]-(lo[0]+hi[0])*.5)>width*.43 and p[1]<lo[1]+height*.52 else 0
    def add(p,z,name,weight=1):
        p=np.asarray(p,dtype=float)
        if not np.isfinite(p).all():raise ValueError('Nonfinite reduced node')
        i=len(records);records.append({'pos':p.tolist(),'zone':z,'mass':float(max(.05,weight)),'name':name});return i
    # Source mass: only explicit nodeWeight entries, not generated BeamNG tire rays.
    literal=[n['mass'] for n in raw.values() if n['mass'] is not None]
    tuning=wheel_setup(selected_parts,config,list(wheels),raw,warnings)
    for n,q in wheels.items():
        tune=tuning[n]
        # Authored tire dimensions define contact/rolling radius. A visible
        # model can be slightly different due to static mesh scaling.
        for dst,src,lo_lim,hi_lim in (('radius','radius',.15,1.2),('width','tireWidth',.07,.8)):
            val=tune.get(src)
            if val is not None and lo_lim<=val<=hi_lim:
                if abs(q[dst]-val)>.04:warnings.append(f'{n}: source tire {src} differs from visual geometry; physical value selected')
                q[dst]=val
        if abs(q['center'][1]-q['radius'])<.2:q['center'][1]=q['radius']
    generated_mass=sum(tuning[n]['generated_mass'] or 17+15*q['radius'] for n,q in wheels.items())
    fuel_mass=fuel_mass_estimate(selected_parts,config)
    geom_mass=clip(width*height*length*96,650,2900)
    # Static mass is a lower bound if generated wheels/motor subcomponents are absent.
    mass,mass_origin=source_mass_or_estimate(literal,generated_mass,fuel_mass,geom_mass,warnings)
    static_mass=float(mass);mass_calibration=None
    if reference_mass_kg is not None or mass_calibration_delta is not None:
        if reference_mass_kg is not None and mass_calibration_delta is not None:raise ValueError('Choose a reference mass or a family delta, not both')
        value=reference_mass_kg if reference_mass_kg is not None else mass_calibration_delta
        if type(value) not in (int,float) or not math.isfinite(value):raise ValueError('Invalid mass reference')
        mass=float(reference_mass_kg) if reference_mass_kg is not None else static_mass+float(mass_calibration_delta)
        if not 520<=mass<=8500:raise ValueError('Calibrated mass outside supported 520..8500 kg envelope')
        mass_calibration=dict(static_estimate_kg=static_mass,target_kg=mass,delta_kg=mass-static_mass,source=mass_reference_source or 'explicit external reference; not a BeamNG measurement')
        warnings.append(f'Mass calibrated explicitly: static estimate {static_mass:.1f} kg -> {mass:.1f} kg ({mass_calibration["source"]}); reduced solver and source coefficients retained')
    # Keep structural nodes within actual visible geometry. Exclude wheelhub/local machinery nodes.
    raw_zone=defaultdict(list);raw_panel=defaultdict(list);audit=defaultdict(int);source_edge_audit=defaultdict(int)
    for n in raw.values():
        p=n['pos']
        if np.any(p<lo-.18) or np.any(p>hi+.18):audit['source_nodes_outside_visible_envelope']+=1;continue
        groupstr=str(n['raw'].get('group','')).lower()
        if 'wheelhub' in groupstr or 'tire_' in groupstr or 'tyre_' in groupstr:audit['source_nodes_represented_by_wheel_model']+=1;continue
        own=[k for k,g in groups.items() if g['owner'] and n['part']==g['owner']]
        if own:
            k=min(own,key=lambda k:np.linalg.norm(p-np.mean([m['center'] for m in groups[k]['meshes']],axis=0)))
            raw_panel[k].append(n);continue
        raw_zone[zone(p)].append(n)
    # Supplemental structural box space frame only where source lacks 3D coverage.
    for z,bounds,count in ((0,(za,zb),65),(1,(lo[2]+.07,za),38),(2,(zb,hi[2]-.07),38),(3,(za,zb),24)):
        ns=raw_zone[z];pts=[n['pos'] for n in ns];supp=[]
        z0,z1=bounds;mid=(lo[0]+hi[0])*.5
        xs=[mid-width*.37,mid,mid+width*.37] if z!=3 else [mid-width*.455,mid+width*.455]
        low=max(lo[1]+.12,.19);top=lo[1]+height*(.84 if z==0 else .54 if z!=3 else .49)
        # Sparse anchored scaffold improves absent source span without faking a panel.
        if len(pts)<12 or (len(pts)>0 and np.linalg.matrix_rank(np.asarray(pts)-np.mean(pts,axis=0))<3):
            for x in xs:
                for y in (low,top):
                    for zp in (z0,(z0+z1)*.5,z1):
                        supp.append(np.array([x,y,zp]))
            warnings.append(f'Zone {z}: sparse source; supplementary structural scaffold')
        allp=pts+supp
        if not allp:continue
        pick=reduce_points(allp,count)
        audit['body_source_candidates']+=len(ns);audit['body_source_positions_kept']+=sum(int(i)<len(ns) for i in pick);audit['body_support_positions_added']+=sum(int(i)>=len(ns) for i in pick)
        ids=[add(allp[int(i)],z,ns[int(i)]['id'] if int(i)<len(ns) else f'frame_{z}_{i}',(.70 if int(i)>=len(ns) else ns[int(i)]['mass'] or 1.0)) for i in pick]
        for n in ns:
            j=int(np.argmin(np.sum((np.asarray([records[i]['pos'] for i in ids])-n['pos'])**2,axis=1)))
            source_map[n['id']]=ids[j]
    body=list(range(len(records)))
    cell=[i for i in body if records[i]['zone']==0]
    if len(cell)<8 or np.linalg.matrix_rank(np.asarray([records[i]['pos'] for i in cell])-np.mean([records[i]['pos'] for i in cell],axis=0))<3:raise ValueError('Safety cell lacks 3D structure')
    def edge(a,b,k,c,y,s):
        if a==b:return False
        a,b=sorted((int(a),int(b)))
        if (a,b) in edge_set:return False
        d=np.linalg.norm(np.asarray(records[a]['pos'])-records[b]['pos'])
        if d<.025 or d>4.5:return False
        edge_set.add((a,b));beams.append(dict(a=a,b=b,spring=float(k),damping=float(c),yield_=float(y),strength=float(s)))
        return True
    def body_coeff(a,b,r=None):
        za,zb=records[a]['zone'],records[b]['zone']
        nearcell=za==0 and zb==0
        if nearcell:return 3.8e6,6200,.38,1.35
        d=np.linalg.norm(np.asarray(records[a]['pos'])-records[b]['pos'])
        source_k=num(r.get('beamSpring'),var) if r else None
        # Effective mobile spring coalesces many links, bounded to stable calibrated envelope.
        longitudinal=abs(records[a]['pos'][2]-records[b]['pos'][2])>d*.63 and (za in (1,2) or zb in (1,2))
        k=(.88e6 if longitudinal else 1.55e6) if source_k is None else clip(source_k*.30,.40e6,1.65e6)
        k=min(k,1.05e6) if longitudinal else max(k,.82e6)
        y=.065 if longitudinal else .115;s=.69 if longitudinal else .98
        if r:
            fy=num(r.get('beamDeform'),var);fs=num(r.get('beamStrength'),var)
            if fy and source_k and d>.025:y=clip(fy/(source_k*d),.045,.16 if longitudinal else .24)
            if fs and source_k and d>.025:s=clip(fs/(source_k*d),max(.48,y*2.7),1.22)
        return k,clip(4700*(k/1e6)**.5,2200,6200),y,s
    for a,b,r in source_links:
        if a not in source_map or b not in source_map:
            source_edge_audit['outside_body_or_separate_component']+=1;continue
        i,j=source_map[a],source_map[b]
        if i==j:source_edge_audit['collapsed_endpoints']+=1
        elif i in body and j in body:
            duplicate=tuple(sorted((i,j))) in edge_set
            accepted=edge(i,j,*body_coeff(i,j,r))
            source_edge_audit['accepted_body_edges' if accepted else ('coincident_body_edge' if duplicate else 'outside_length_range')]+=1
    original_body_edges=len(beams)
    def connect(ids,degree,coeff,maxdist):
        P=np.asarray([records[i]['pos'] for i in ids]);D=np.linalg.norm(P[:,None,:]-P[None,:,:],axis=2)
        for ii,a in enumerate(ids):
            chosen=0
            for jj in np.argsort(D[ii]):
                b=ids[int(jj)]
                if a==b or D[ii,jj]<.025 or D[ii,jj]>maxdist:continue
                if tuple(sorted((a,b))) in edge_set:chosen+=1
                elif edge(a,b,*coeff(a,b)):chosen+=1
                if chosen>=degree:break
        # Bridge components deterministically along shortest valid nonduplicate edges.
        parent={x:x for x in ids}
        def find(x):
            while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
            return x
        for a,b in edge_set:
            if a in parent and b in parent:parent[find(a)]=find(b)
        for ii,jj in sorted(((i,j) for i in range(len(ids)) for j in range(i+1,len(ids)) if .025<=D[i,j]<=maxdist),key=lambda q:D[q]):
            a,b=ids[ii],ids[jj]
            if find(a)!=find(b):
                edge(a,b,*coeff(a,b));parent[find(a)]=find(b)
        if len({find(x) for x in ids})>1:raise ValueError('Disconnected structural graph')
    connect(body,6,body_coeff,max(1.05,length*.32))
    connect(cell,8,body_coeff,max(1.1,length*.45))
    audit['extra_body_connectivity_edges']=len(beams)-original_body_edges;panel_start=len(beams)
    # Add independently connected visual closures with genuinely breakable mount groups.
    for key,g in groups.items():
        ns=raw_panel[key];meshpoints=np.vstack([m['pos'] for m in g['meshes']])
        meshpoints=meshpoints[::max(1,math.ceil(len(meshpoints)/9000))]
        allp=[n['pos'] for n in ns]+list(meshpoints)
        allp=np.asarray(allp)
        chosen=reduce_points(allp,16 if g['kind']=='bumper' else 14)
        audit['panel_source_candidates']+=len(ns)
        ids=[]
        for i in chosen:
            # Farthest points may coincide with structural points; keep physical skin actual positions.
            p=allp[int(i)]
            if not ids or min(np.linalg.norm(p-np.asarray(records[j]['pos'])) for j in ids)>.026:
                audit['panel_source_positions_kept' if int(i)<len(ns) else 'positions_from_visual_panels']+=1
                ids.append(add(p,4,f'{key}:{len(ids)}',1))
        if len(ids)<4:
            # No meaningful plate shape; don't claim it can detach.
            raise ValueError(f'Panel {key} has insufficient distinct points')
        part_groups[key]=ids
        for n in ns:
            source_map[n['id']]=min(ids,key=lambda i:np.linalg.norm(n['pos']-records[i]['pos']))
        def pc(a,b):return 1.55e6,4800,.075,1.10
        connect(ids,min(6,len(ids)-1),pc,max(1.2,length*.46))
        # Source links guide mount endpoints; absent source links estimate nearby separated clips.
        candidates=[]
        for a,b,r in source_links:
            i,j=source_map.get(a),source_map.get(b)
            if i in ids and j in body or j in ids and i in body:
                if j in ids:i,j=j,i
                candidates.append((np.linalg.norm(np.asarray(records[i]['pos'])-records[j]['pos']),i,j,True))
        for i in ids:
            for j in body:
                d=np.linalg.norm(np.asarray(records[i]['pos'])-records[j]['pos'])
                if .035<=d<=max(.85,length*.21):candidates.append((d,i,j,False))
        used_i=set();used_j=set();count=0;source_count=0
        for d,i,j,src in sorted(candidates,key=lambda x:(not x[3],x[0])):
            if not .035<=d<=max(1.05,length*.25) or i in used_i or j in used_j:continue
            kind=g['kind'];k=7.0e5 if kind=='bumper' else 1.35e6
            fy=11000 if kind=='bumper' else 19000;fs=22000 if kind=='bumper' else 42000
            yy=clip(fy/(k*d),.035,.25);ss=clip(fs/(k*d),yy*2.15,1.30)
            if edge(i,j,k,4200,yy,ss):used_i.add(i);used_j.add(j);count+=1;source_count+=src
            if count>= (6 if kind=='bumper' else 4):break
        if count<3:raise ValueError(f'Panel {key} cannot be mounted to structural frame')
        if not source_count:warnings.append(f'{key}: breakable mounts estimated from visible panel/frame')
    audit['panel_edges_and_mounts']=len(beams)-panel_start;wheel_start=len(beams)
    # Wheel suspension is a per-wheel spring/damper, not translated BeamNG suspension topology.
    profile=infer_profile(selected_parts,config,mass,width,height,set(wheels),warnings)
    if any(v['provenance'] for v in tuning.values()):profile['wheel_tune']=[tuning[n] for n in wheels]
    driven=set(profile['driven_wheels']) or {'RL','RR'}
    wdefs=[]
    for n,q in wheels.items():
        c=q['center'];travel=clip(q['radius']*.56,.13,.28)
        a=add(c+[0,travel,0],3,'wheel_'+n.lower(),max(6,mass*.006));anchors.append(a)
        near=sorted(body,key=lambda i:np.linalg.norm(np.asarray(records[i]['pos'])-records[a]['pos']))
        count=0
        for b in near:
            d=np.linalg.norm(np.asarray(records[a]['pos'])-records[b]['pos'])
            if .055<d<max(1.05,length*.24) and edge(a,b,1.45e6,4800,.15,.82):count+=1
            if count>=7:break
        if count<3:raise ValueError(f'Wheel {n} lacks structural attachment')
        heavy=mass>6500
        spring=tuning[n]['spring'] or clip(mass*9.81/(4*clip(q['radius']*.30,.078,.145)),18000,200000 if heavy else 120000)
        damper=tuning[n]['damping'] or clip(.62*2*math.sqrt(spring*mass*.25),2200,24000 if heavy else 9000)
        if heavy and (not tuning[n]['spring'] or not tuning[n]['damping']):
            warnings.append(f'{n}: suspension fallback scaled to source-derived heavy mass (validated four-hub limit 8500kg)')
        wdefs.append(dict(anchor=a,offset=[0,-float(travel),0],radius=q['radius'],width=q['width'],spring=float(spring),damping=float(damper),steer=q['steer'],drive=n in driven))
    audit['wheel_anchors_added']=len(anchors);audit['wheel_anchor_edges_added']=len(beams)-wheel_start
    # Preserve weighted source mass distribution while ensuring a rigid safety cell.
    panelids=[i for l in part_groups.values() for i in l]
    buckets=[(cell,.57),(list(set(body)-set(cell)),.31),(panelids,.09),(anchors,.03)]
    totalshare=sum(s for ids,s in buckets if ids)
    for ids,s in buckets:
        if not ids:continue
        rawsum=sum(records[i]['mass'] for i in ids)
        for i in ids:records[i]['mass']=max(.1,mass*s/totalshare*records[i]['mass']/rawsum)
    # Static node weights were authored for a much finer network. A medoid
    # represents a region, not merely the one selected original node. Extreme
    # masses on isolated retained points create under-resolved inertia/contact
    # modes. A deterministic calibration parameter blends toward zone mean
    # while preserving zone totals. 0 retains raw reduced weighting; .5 is an
    # initial candidate, not an automatically validated universal value.
    if mass_regularization>0:
        for z in range(5):
            ids=[i for i,n in enumerate(records) if n['zone']==z]
            if ids:
                avg=sum(records[i]['mass'] for i in ids)/len(ids)
                for i in ids:records[i]['mass']=(1-mass_regularization)*records[i]['mass']+mass_regularization*avg
    # All pre-existing nodes, links and mount choices retain their order and parameters.
    # Split the local hood mass budget AFTER zone regularization: other parts keep their masses.
    hood_sites=[]
    if collision_semantics and geometry.get('_hood_surfaces'):
        for key,g in groups.items():
            if g['kind']!='hood':continue
            ids=part_groups[key];original=ids[:];points=np.array([records[i]['pos'] for i in original])
            sites,evidence=add_skin_sites(g,points,raw,geometry['_hood_surfaces'])
            for p,source in zip(sites,evidence):
                delta=points-p;ds=np.linalg.norm(delta,axis=1)
                # Reach in four quadrants of the plate; never attach a new
                # contact sample to a hinge, the engine or the chassis.
                ends={}
                for j in np.argsort(ds):
                    if .032<=ds[j]<=1.05:ends.setdefault((delta[j,0]>=0,delta[j,2]>=0),original[j])
                to=list(ends.values())
                if len(to)<3:continue
                q=sum(records[i]['mass'] for i in to)/len(to)*.63
                if any(records[i]['mass']-q/len(to)<.10 for i in to):continue
                idx=add(p,4,key+':contact:'+str(len(ids)),q)
                for i in to:
                    records[i]['mass']-=q/len(to)
                    if not edge(idx,i,1.55e6,4800,.075,1.10):raise ValueError('Invalid hood probe cross-brace')
                ids.append(idx);hood_sites.append(dict(source,group=key,node=idx,cross_beams=to))
    adj=[[] for _ in records]
    for b in beams:adj[b['a']].append(b['b']);adj[b['b']].append(b['a']);b['yield']=b.pop('yield_')
    seen={0};todo=[0]
    while todo:
        for j in adj[todo.pop()]:
            if j not in seen:seen.add(j);todo.append(j)
    if len(seen)!=len(records) or len(records)>480 or len(beams)>6500:raise ValueError('Mobile reduced rig graph budget/connectivity violation')
    names=[r.pop('name') for r in records]
    report=dict(source_nodes=len(raw),source_beams=len(source_links),reduced_nodes=len(records),reduced_beams=len(beams),mass_provenance=mass_origin,mass_regularization=mass_regularization,mass_kg=sum(r['mass'] for r in records),wheel_provenance={k:v['provenance'] for k,v in wheels.items()},powertrain_source_flags=profile['source_flags'],source_wheel_tuning={n:q['provenance'] for n,q in tuning.items()},generated_wheel_mass_kg=generated_mass,estimated_fuel_mass_kg=fuel_mass,engine_damage_location='generic front-engine approximation; model-specific position not imported')
    report['static_mass_estimate_kg']=static_mass
    report['mass_calibration']=mass_calibration
    if mass_calibration and abs(report['mass_kg']-mass)>1.:raise ValueError('Reduced rig cannot reproduce the requested reference mass within 1 kg')
    if hood_sites:report['hood_contact_sites']=hood_sites
    report['adaptation_counts']={**audit,'source_body_edge_disposition':dict(source_edge_audit)}
    rig=dict(version=1,nodes=records,beams=beams,wheels=wdefs,node_names=names,part_groups=part_groups,bindGroups=part_groups,mesh_groups=mesh_groups,target_mass_kg=report['mass_kg'],source_axes='Y-up,-Z-forward,meters',autoport_report=report)
    pack_powertrain(profile)
    rig['_source_index']=source_map
    return rig,profile,list(dict.fromkeys(warnings))
