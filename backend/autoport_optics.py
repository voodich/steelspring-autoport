"""Transfer only authored optical material surfaces. The v2 atlas is a rest-space
projection of their emission onto the model's real lens (SCAR stores opaque glass).
Geometry, collision, ordinary material assignments and simulation are not replaced.
"""
import collections,re,math
import numpy as np
from PIL import Image
from autoport_materials import _stages

_SIZE=256
_FRONT={'lowbeam','highbeam','lowhighbeam'}
_RUN={'running','runninglights','drl','daytimerunninglights'}
_TURN={'signal_l','signal_r','signal_left_input','signal_right_input','turnsignal_l','turnsignal_r'}
_BRAKE={'brake','brakelight','brakelights'}
_AUX={'signal_l','signal_r','turnsignal_l','turnsignal_r','running','runninglights','parking','parkinglights'}
_BAD=('fog','povorot','indicator','blinker','hazard','reverse','daytime','drl','gabarit','marker','third','chmsl','middle','centre','center','gauge','dashboard','intsym','screen','interior','license','numberplate')
def _compact(s):return ''.join(re.findall('[a-z0-9]+',s.casefold()))
def controls(selected):
    rows=collections.defaultdict(list)
    for part,obj in selected.items():
        g=obj.get('glowMap') if isinstance(obj,dict) else None
        if not isinstance(g,dict):continue
        for key,row in g.items():
            if not isinstance(key,str) or not isinstance(row,dict):continue
            fn=row.get('simpleFunction');on=row.get('on');off=row.get('off',key)
            if isinstance(fn,str):fn={fn:1.}
            valid=isinstance(fn,dict) and fn and not row.get('advancedFunction') and isinstance(on,str) and on and isinstance(off,str) and on.casefold()!=off.casefold()
            keys=set()
            if valid:
                for s,v in fn.items():
                    if not isinstance(s,str) or type(v) not in (int,float) or not math.isfinite(v) or v<0:valid=False;break
                    if v>0:keys.add(s.casefold().removesuffix('_filament'))
            axle=0 if valid and keys and keys<=_FRONT else 1 if valid and keys&_BRAKE and keys<=(_BRAKE|_FRONT|_AUX) else None
            # Evaluate the normal steady output with all indicators OFF.
            # Only the 'on' stage is eligible; a signal-only row, orange
            # override or shared on_intense is not a headlight channel.
            if valid and keys&_RUN and keys<=(_RUN|_TURN|_FRONT):axle=0
            # A full brake request gets the authored intense state when the
            # mod explicitly separates lower tail-light power (e.g. 0.49)
            # from full brake power (1). The tail state's opacity and emission
            # textures may be entirely different from the active brake state.
            intense=row.get('on_intense')
            if axle==1 and isinstance(intense,str) and intense and isinstance(fn,dict):
                brake=max((v for s,v in fn.items() if s.casefold().removesuffix('_filament') in _BRAKE),default=0)
                if brake>=1.:on=intense
            rows[key.casefold()].append((axle,on if isinstance(on,str) else '',tuple(sorted(keys))))
    return {k:v[0] for k,v in rows.items() if v[0][0] is not None and all(x==v[0] for x in v)}

def off_aliases(selected,active):
    # Source glowMap materials are often aliases with no .materials.json definition
    # of their own; their DAE editor colour is not the installed OFF material.
    rows=collections.defaultdict(set)
    physical=set()
    for part,obj in selected.items():
        g=obj.get('glowMap') if isinstance(obj,dict) else None
        if not isinstance(g,dict):continue
        for key,row in g.items():
            if not isinstance(key,str) or not isinstance(row,dict):continue
            k=key.casefold();physical.add(k)
            if k in active and isinstance(row.get('off'),str):rows[k].add(row['off'])
    return {k:next(iter(v)) for k,v in rows.items() if len(v)==1},physical

def lamp_mesh(name):
    s=_compact(name)
    return any(x in s for x in ('headlamp','headlight','taillamp','taillight','brakelight','brakelamp','frontlamp','frontlight','rearlamp','rearlight','bumperlamp','bumperlight','bumperflight','frontbumperlight','bumperfrontlight','daytimerunning'))

def family(name):
    s=_compact(name)
    if any(w in s for w in ('taillight','taillamp','brakelight','brakelamp','rearlight','stoplight','stoplamp','farzad','fonarzad')):return 1
    if any(w in s for w in ('headlight','headlamp','frontlight','frontlamp','lowbeam','highbeam','hlight','fara')):return 0
    return -1

def optic(m,axle):
    ns=[_compact(q) for q in (m.name,m.part,m.material)]
    if any(w in s for s in ns for w in _BAD) or 'turnsignal' in '_'.join(ns):return False
    # Matched literal JBeam->material and lamp assembly, never infer by color or XYZ.
    return family(m.name)==axle or family(m.part)==axle

def forward_light_assembly(m):
    n=_compact(m.name);p=_compact(m.part);k=_compact(m.material)
    if any(x in s for s in (n,p,k) for x in ('interior','gauge','dashboard','license','marker','reverse','indicator','hazard','cockpit')):return False
    return (any(x in n or x in p for x in ('headlamp','headlight','frontlamp','frontlight','bumperflight','frontbumperlight','bumperfrontlight','bumperlamp','bumperlight','daytimerunning','drl')) or
            ('bumper' in (n+p) and any(x in n or x in p for x in ('lamp','light'))))

def white_steady(pal,on,maps):
    c=pal._resolve(on)
    if not c:return False
    for st in _stages(c.mat):
        ef=st.get('emissiveFactor')
        if not isinstance(ef,(list,tuple)) or len(ef)<3:continue
        rgb=np.asarray(ef[:3],dtype=float)
        if not np.isfinite(rgb).all() or rgb.min()<=0 or rgb.min()<.55*rgb.max():continue
        # For a textured DRL also verify the colour of the material's emitting
        # texels, not only its multiplier (amber textures with white tint exist).
        ref=st.get('emissiveMap')
        if ref:
            image=pal.texture(ref,c.file.parent)
            if image is None:return False
            im=image[::max(1,image.shape[0]//128),::max(1,image.shape[1]//128),:3].reshape(-1,3).astype(float)
            lit=im.max(1)>max(25.,float(im.max())*.4)
            if not lit.any():return False
            mean=im[lit].mean(0)*rgb
            if mean.min()<.55*mean.max():return False
        return True
    return False

def dedicated(m):
    s=_compact(m.material)
    if any(k in s for k in ('frame','bake','glass','cover','housing','chrome','plastic','reflector','trim','signal','blinker')):return False
    return any(k in s for k in ('lowbeam','highbeam','headlight','headlamp','brake','stopar','stoplamp','stoplight')) or bool(re.search(r'(?:^|[_-])(low|high|stop)(?:[_-]|$)',m.material.casefold()))

def surface(m):
    s=(m.name+'_'+m.material).casefold()
    return any(w in s for w in ('glass','optika','lens','cover','steklo','glaz'))

def data(pal,on):
    c=pal._resolve(on)
    if c is None:return 'missing',None
    def pos(v):
        return (type(v) in (float,int) and math.isfinite(v) and v>0) or (isinstance(v,(list,tuple)) and any(pos(x) for x in v))
    for st in _stages(c.mat):
        if not (st.get('emissive') is True or st.get('glow') is True or any(pos(st.get(k)) for k in ('emissiveFactor','emissiveIntensityNits','glowFactor'))):continue
        em=st.get('emissiveMap');op=st.get('opacityMap')
        if not em and st.get('emissive') is True:em=st.get('baseColorMap') or st.get('diffuseMap')
        if not em and not op:return 'uniform',None
        arrays=[]
        for ref,alpha in ((em,False),(op,True)):
            if not ref:continue
            img=pal.texture(ref,c.file.parent)
            if img is None:return 'missing',None
            # Preserve authored UV origin/wrapping; linear-light emission/opacity
            # sampled offline. Bound peak temporary memory for high-res source.
            sm=np.asarray(Image.fromarray(img).convert('RGBA').resize((min(1024,img.shape[1]),min(1024,img.shape[0])),Image.Resampling.BOX))
            rgb=sm[:,:,:3].max(2)
            if alpha:
                # A nearly opaque DDS alpha (254/255 is a normal block codec
                # artifact) does not override an authored grayscale opacity map.
                a=sm[:,:,3];arr=a if int(np.ptp(a))>3 or int(np.ptp(rgb))<=3 and int(np.max(a))<251 else rgb
            else:
                x=np.arange(256,dtype='f4')/255
                arr=np.rint(np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)*255).astype('u1')[rgb]
            arrays.append(arr)
        return 'textured',arrays
    return 'inert',None

def sample(maps,uv):
    v=np.full(len(uv),255,dtype='f4')
    for img in maps or []:
        h,w=img.shape;x=np.mod(uv[:,0],1)*w-.5;y=np.mod(1-uv[:,1],1)*h-.5
        a=np.floor(x).astype('i4');b=np.floor(y).astype('i4');fx=x-a;fy=y-b
        z=(1-fy)*((1-fx)*img[b%h,a%w]+fx*img[b%h,(a+1)%w])+fy*((1-fx)*img[(b+1)%h,a%w]+fx*img[(b+1)%h,(a+1)%w])
        v*=z.astype('f4')/255.
    return v

def probes(q):
    return np.stack((q.mean(1),(q[:,0]*2+q[:,1]+q[:,2])*.25,(q[:,1]*2+q[:,2]+q[:,0])*.25,(q[:,2]*2+q[:,0]+q[:,1])*.25,q[:,0]*.8+q[:,1]*.1+q[:,2]*.1,q[:,1]*.8+q[:,0]*.1+q[:,2]*.1,q[:,2]*.8+q[:,0]*.1+q[:,1]*.1),axis=1)

def make_slot(src):
    # Store normalized X/Y mapping with a black border; never stretch the
    # texture onto unrelated bodywork or extrapolate a luminous region.
    pts=np.vstack([m.P[np.unique(m.I[idx])] for m,idx,_,_ in src]);lo=pts.min(0);hi=pts.max(0);span=np.maximum((hi-lo)[:2],.001)
    lo2=lo[:2]-span*.025;scale=(_SIZE-1)/(span*1.05)
    # Bound cost on pathological/high-overdraw assets. Reduce sampling density
    # only if the source itself exceeds the ordinary rasterization budget.
    # Hard cap at the smallest level; never run unbounded triangle/pixel jobs.
    level=_SIZE
    while True:
        work=0
        for mesh,idx,_,_ in src:
            for j in range(0,len(idx),8192):
                q=(mesh.P[mesh.I[idx[j:j+8192]],:2]-lo2)*scale
                work+=int(np.sum(np.prod(np.ceil(q.max(1))-np.floor(q.min(1))+1,axis=1),dtype=np.float64))
            if work>12000000:break
        if work<=12000000:break
        if level<=16:return None
        level//=2;scale=(level-1)/(span*1.05)
    mask=np.zeros((level,level),'u1');depthmin=np.full_like(mask,np.inf,dtype='f4');depthmax=-depthmin.copy()
    for m,idx,maps,ref in src:
        T=m.I[idx];P=m.P[T];q=(P[:,:,:2]-lo2)*scale;z=P[:,:,2];U=getattr(m,'lamp_corner_uv',None)
        mn=np.maximum(np.floor(q.min(1)).astype('i4'),0);mx=np.minimum(np.ceil(q.max(1)).astype('i4'),level-1);wh=mx-mn+1;cnt=np.maximum(wh[:,0],0)*np.maximum(wh[:,1],0)
        # Vectorize barycentrics in bounded batches (including degenerate faces).
        ends=np.cumsum(cnt,dtype='i8');start=0
        while start<len(T):
            end=max(start+1,int(np.searchsorted(ends,(ends[start-1] if start else 0)+120000,side='right')))
            end=min(end,len(T));ct=cnt[start:end];j=np.repeat(np.arange(start,end),ct);start=end
            if not len(j):continue
            n=np.arange(len(j))-np.repeat(np.cumsum(ct)-ct,ct);x=mn[j,0]+n%wh[j,0];y=mn[j,1]+n//wh[j,0];A=q[j,0];B=q[j,1]-A;C=q[j,2]-A;D=np.column_stack((x,y))-A
            det=B[:,0]*C[:,1]-B[:,1]*C[:,0];s=np.where(np.abs(det)>1.e-8,det,1.)
            u=(D[:,0]*C[:,1]-D[:,1]*C[:,0])/s;v=(B[:,0]*D[:,1]-B[:,1]*D[:,0])/s;w=1-u-v
            good=(np.abs(det)>1.e-8)&(u>=-1.e-5)&(v>=-1.e-5)&(w>=-1.e-5)
            if not good.any():continue
            x,y,j=x[good],y[good],j[good];bw=np.stack((w[good],u[good],v[good]),1);zz=np.sum(z[j]*bw,axis=1)
            lum=sample(maps,(U[idx[j]]*bw[:,:,None]).sum(1)) if maps and U is not None else np.full(len(j),255)
            np.maximum.at(mask,(y,x),np.rint(lum).astype('u1'));np.minimum.at(depthmin,(y,x),zz);np.maximum.at(depthmax,(y,x),zz)
    if level!=_SIZE:
        ix=np.rint(np.linspace(0,level-1,_SIZE)).astype('i4')
        mask=mask[np.ix_(ix,ix)];depthmin=depthmin[np.ix_(ix,ix)];depthmax=depthmax[np.ix_(ix,ix)]
        scale=(_SIZE-1)/(span*1.05)
    return dict(lo=lo2,scale=scale,mask=mask,near=depthmin,far=depthmax,src={(m.name,m.part,m.material) for m,_,_,_ in src},owners={m.part for m,_,_,_ in src},materials=sorted({m.material for m,_,_,_ in src}),modes=sorted({r for *_,r in src}))

def prop_domains(selected):
    """Selected, data-only source light controls and optical flexbody groups.
    Do not merge a shadowed JBeam definition, or use runtime scripts or flares."""
    from autoport_profile import table
    refs={row.get('id') for o in selected.values() if isinstance(o,dict) for row in table(o.get('nodes')) if isinstance(row.get('id'),str)}
    active={};rear=set()
    for part,obj in selected.items():
        if not isinstance(obj,dict):continue
        blocks=list(table(obj.get('flexbodies')))
        owned={r.get('mesh') for r in blocks if isinstance(r.get('mesh'),str)}
        for row in table(obj.get('props')):
            fn=row.get('func');kind=row.get('mesh')
            if not isinstance(fn,str) or not isinstance(kind,str) or kind.casefold()!='spotlight':continue
            anchor=[row.get(k) for k in ('idRef:','idX:','idY:')]
            if not all(isinstance(n,str) and n in refs for n in anchor) or len(set(anchor))!=3:continue
            role=0 if fn.casefold() in _FRONT else 1 if fn.casefold() in _BRAKE else -1
            if role<0 or family(part)!=role:continue
            owned_role={m for m in owned if family(m)==role}
            # Require physical left/right isolation, not two conceptual bulbs on one unknown part.
            if role==0 and not re.search(r'(?:[_ .-](?:left|right|l|r)$|^(?:left|right)[_ .-])',part,re.I):continue
            for m in owned_role:active[part,m]=role
        # A true tail assembly can contain turn/reverse segments. Compatibility
        # only; require author-authored paired, side-tagged *damage* groups.
        sides={}
        for row in blocks:
            mesh=row.get('mesh');group=row.get('deformGroup')
            if not (isinstance(mesh,str) and isinstance(group,str) and family(part)==family(mesh)==family(group)==1):continue
            side=re.search(r'(?:^|[_ .-])(left|right|l|r)(?:$|[_ .-])',group,re.I)
            other=re.search(r'(?:^|[_ .-])(left|right|l|r)(?:$|[_ .-])',mesh,re.I)
            if side and other and side[1].lower()[0]==other[1].lower()[0]:sides[mesh]=side[1].lower()[0]
        if set(sides.values())=={'l','r'}:rear.update((part,m) for m in sides)
    return active,rear

def optic_atlas(name):
    s=_compact(name)
    return any(t in s for t in ('optik','optic','optique','headlamp','headlight','taillamp','taillight','brakelight','brakelamp')) and not any(t in s for t in _BAD+('frame','housing','plastic','chrome','reflector','glass','damage','dmg','amber','turn','signal'))

def prop_atlas_sources(meshes,pal,controls_by_material):
    # A SPOTLIGHT proves the function but has no physical emissive surface.
    # Transfer only the matching authored colour from the real UV lens/atlas
    # onto its original assembly. Do not draw a fake disc or synthesize optics.
    active,rear=getattr(pal,'prop_lamp_domains',({},set()));maps={}
    if not active:return
    for m in meshes:
        key=(m.part,m.name);role=active.get(key)
        inferred=False
        if role is None and key in rear and 0 in active.values():
            role=1;inferred=True
        if role is None or m.wheel or not optic_atlas(m.material) or not optic(m,role) or m.material.casefold() in controls_by_material:continue
        if getattr(m,'lamp_corner_uv',None) is None:continue
        c=pal._resolve(m.material)
        if c is None:continue
        key2=(m.material,role)
        if key2 not in maps:
            maps[key2]=None
            for st in _stages(c.mat):
                ref=st.get('baseColorMap') or st.get('diffuseMap')
                if not isinstance(ref,str):continue
                img=pal.texture(ref,c.file.parent)
                if img is None:continue
                im=np.asarray(Image.fromarray(img).convert('RGB').resize((min(1024,img.shape[1]),min(1024,img.shape[0])),Image.Resampling.BOX),dtype='f4')/255.
                r,g,b=im.transpose(2,0,1);mx=im.max(2);mn=im.min(2)
                if role==0: # achromatic lit reflector; reject orange indicators/red cells
                    mask=(mn>=.62*mx)&(mn>.13)
                    strength=mn
                else: # red only, never white reverse or amber turn sections
                    mask=(r>.18)&(g<r*.36)&(b<r*.68)&((g-b)<.14*r)
                    strength=r
                t=np.where(mask,np.clip((strength-.1)/.70,0,1)*255.,0).astype('u1')
                if np.any(t>=12):maps[key2]=[t];break
        field=maps[key2]
        if field is None:continue
        q=m.P[m.I];end=np.all(q[:,:,2]*(1 if role else -1)>0,1)
        for side in range(2):
            ix=np.flatnonzero(end & np.all(q[:,:,0]*(1 if side else -1)>.035,1));i=2*role+side
            if not len(ix):continue
            yield i,(m,ix,field,'compat: red lens of selected paired taillight; brake role inferred, no selected brake prop' if inferred else 'compat: selected source SPOTLIGHT + physical lens diffuse UV; emission pattern inferred')

def prepare(meshes,selected,pal):
    from autoport_profile import table
    # Some models mount the tail-lamp strip in a fascia named only 'fascia'.
    # Preserve the selected physical mesh + explicit tail-lamp break group.
    covers=set()
    for part,obj in selected.items():
        if not isinstance(obj,dict):continue
        for row in table(obj.get('flexbodies')):
            group=row.get('deformGroup');mesh=row.get('mesh')
            if isinstance(mesh,str) and isinstance(group,str) and family(group)==1:covers.add((mesh,part))
    pal.source_rear_optical_assemblies=covers
    c=controls(selected);cached={};s=[[] for _ in range(4)]
    for m in meshes:
        key=m.material.casefold()
        if key not in c:continue
        axle,on,keys=c[key]
        steady=bool(set(keys)&_RUN)
        named_rear = axle==1 and (m.name,m.part) in covers and family(m.material)==1 and dedicated(m)
        if not optic(m,axle) and not named_rear and not (steady and axle==0 and forward_light_assembly(m)):continue
        if on not in cached:cached[on]=data(pal,on)
        kind,maps=cached[on]
        if kind=='inert' or (steady and (kind=='missing' or not white_steady(pal,on,maps))):continue
        if kind=='missing' and not dedicated(m):continue
        if kind=='textured' and getattr(m,'lamp_corner_uv',None) is None:
            if not dedicated(m):continue
            kind,maps='missing-uv',None
        emit=m.P[m.I];end=np.all(emit[:,:,2]*(1 if axle else -1)>0,1)
        for side in range(2):
            idx=np.flatnonzero(end & np.all(emit[:,:,0]*(1 if side else -1)>.035,1))
            if len(idx):s[axle*2+side].append((m,idx,maps,kind))
    if getattr(pal,'prop_lamp_domains',None):
        empty={idx for idx,x in enumerate(s) if not x}
        for idx,row in prop_atlas_sources(meshes,pal,c):
            if idx in empty:s[idx].append(row)
    out=[make_slot(a) if a else None for a in s]
    for v in out[2:]:
        if v is not None:v['source_rear_covers']=covers
    return [v if v is not None and np.max(v['mask'])>=8 else None for v in out]

def slot_faces(m,slots,want_uv):
    q=m.P[m.I];labels=np.full(len(q),-1,'i1');k=(m.name,m.part,m.material)
    for i,slot in enumerate(slots):
        if slot is None:continue
        direct=k in slot['src']
        companion=i<2 and forward_light_assembly(m) and surface(m)
        companion=companion or (i>=2 and (m.name,m.part) in slot.get('source_rear_covers',()) and surface(m))
        if not direct and not optic(m,i//2) and not companion:continue
        if not direct and not surface(m):continue
        # Fuzzy names never create an emitter. Only real glass overlapping the
        # source emission in the same lamp and at the same end may carry it.
        if not direct and not companion and m.part not in slot['owners'] and family(m.name)!=i//2:continue
        ix=np.flatnonzero(np.all(q[:,:,0]*(1 if i&1 else -1)>.035,1)&np.all(q[:,:,2]*(1 if i>=2 else -1)>0,1))
        if not len(ix):continue
        xyz=q[ix];xy=(xyz[:,:,:2]-slot['lo'])*slot['scale']
        # Front atlas is sampled per fragment, so include even coarse glass
        # triangles covering tiny source shapes, but not remote physical parts.
        if i<2 and want_uv:
            overlap=np.all(xy.max(1)>=0,1)&np.all(xy.min(1)<=_SIZE-1,1)
            z=slot['near'][np.isfinite(slot['near'])];ok=overlap&(xyz[:,:,2].max(1)>=z.min()-.16)&(xyz[:,:,2].min(1)<=z.max()+.035)
        else:
            samples=probes(xyz);px=np.rint((samples[:,:,:2]-slot['lo'])*slot['scale']).astype('i4')
            x=px[:,:,0].clip(0,_SIZE-1);y=px[:,:,1].clip(0,_SIZE-1)
            mask=slot['mask'][y,x];near=slot['near'][y,x];far=slot['far'][y,x];z=samples[:,:,2]
            vis=(mask>=12)&(z>=near-(.035 if i>=2 else .16))&(z<=far+(.16 if i>=2 else .035))
            # Rear v1 can't represent per-pixel UV; take only triangles whose
            # sampled interior is majority authored light, not the whole cover.
            ok=vis.sum(1)>=4
        labels[ix[ok]]=i
    return labels

def bake_cover_backing(meshes,pal,notes):
    """SCAR 1 has no real transmission. Bake the OFF-state visible backing
    onto existing clear optical cover vertices only, along the lamp's main
    viewing direction. Preserve source shape/normals/material blocks, no
    renderer-only or fabricated third-party light geometry.
    """
    from autoport_materials import srgb_to_linear,linear_to_srgb
    def props(m):
        off=getattr(pal,'lamp_off_sources',{}).get(m.material.casefold())
        mat,st=pal.matdef(off if off and pal._resolve(off) else m.material)
        try:a=float(st.get('opacityFactor',1))
        except (TypeError,ValueError):a=1.
        return mat,np.clip(a,0,1)
    outs=[]
    for m in meshes:
        if not lamp_mesh(m.name) or not any(x in _compact(m.name) for x in ('glass','cover','lens','steklo')):continue
        material,opacity=props(m)
        if material.get('translucent') and opacity<.5:outs.append((m,opacity))
    jobs=0;hits=0
    for m,op in outs:
        # Transparent overlays in unrelated assemblies are never repaint sources.
        rear=family(m.name)==1 or family(m.part)==1
        if not rear and not (family(m.name)==0 or forward_light_assembly(m)):continue
        sign=1 if rear else -1
        lo=m.P.min(0);hi=m.P.max(0)
        q=[];colors=[];alphas=[]
        for n in meshes:
            if n is m or n.wheel or not lamp_mesh(n.name):continue
            if (n.P.max(0)<lo-np.array([.006,.006,.22])).any() or (n.P.min(0)>hi+np.array([.006,.006,.22])).any():continue
            if n.material.casefold().endswith(('_2','_intense')) and 'signal' in n.material.casefold():continue
            # Source invisible switch stage stays in geometry, never becomes a
            # gray opaque backing for other lenses in the rest-state bake.
            if n.material.casefold() in getattr(pal,'off_invisible',set()):continue
            mat,alpha=props(n)
            T=n.I;a=n.P[T];ok=(a[:,:,:2].max(1)>=lo[:2]-.001).all(1)&(a[:,:,:2].min(1)<=hi[:2]+.001).all(1)
            if not ok.any():continue
            q.append(a[ok]);colors.append(n.C[T[ok]]);alphas.append(np.full(ok.sum(),alpha if mat.get('translucent') else 1.,dtype='f4'))
        if not q:continue
        T=np.concatenate(q);cols=np.concatenate(colors);alpha=np.concatenate(alphas)
        if len(T)*len(m.P)>30000000:continue
        A=T[:,0,:2];U=T[:,1,:2]-A;V=T[:,2,:2]-A;den=U[:,0]*V[:,1]-V[:,0]*U[:,1];good=np.abs(den)>1e-10
        den=np.where(good,den,1);out=m.C.copy();got=0
        for start in range(0,len(m.P),32):
            pt=m.P[start:start+32];X=pt[:,None,:2]-A
            b=(X[:,:,0]*V[:,1]-X[:,:,1]*V[:,0])/den;c=(U[:,0]*X[:,:,1]-U[:,1]*X[:,:,0])/den;a=1-b-c
            z=(a*T[:,0,2]+b*T[:,1,2]+c*T[:,2,2]);dist=(pt[:,2,None]-z)*sign
            ok=good&(a>=-.001)&(b>=-.001)&(c>=-.001)&(dist>=-.0005)&(dist<=.22)
            for k in np.flatnonzero(ok.any(1)):
                idx=np.flatnonzero(ok[k]);idx=idx[np.argsort(dist[k,idx],kind='stable')]
                lum=np.zeros(3);trans=1.;last=-1.
                for j in idx[:36]:
                    if abs(dist[k,j]-last)<.00015:continue
                    last=dist[k,j]
                    col=np.clip(a[k,j]*cols[j,0]+b[k,j]*cols[j,1]+c[k,j]*cols[j,2],0,1)
                    # Screen-like mixing of front pigment with deeper reflector.
                    aa=alpha[j];lum+=trans*aa*srgb_to_linear(col);trans*=1-aa
                    if trans<.015:break
                orig=srgb_to_linear(m.C[start+k]);lum+=trans*orig
                out[start+k]=linear_to_srgb((1-op)*lum+op*orig);got+=1
        if got:m.C=out;jobs+=1;hits+=got
    if hits:notes.add(f'Baked off-state backing from real intersected optical surfaces on {hits} vertices in {jobs} clear covers (opaque SCAR approximation)')

def _rear_field(xyz,s):
    p=np.rint((xyz[...,:2]-s['lo'])*s['scale']).astype('i4')
    x=p[...,0].clip(0,_SIZE-1);y=p[...,1].clip(0,_SIZE-1)
    return (s['mask'][y,x]>=12)&(xyz[...,2]>=s['near'][y,x]-.035)&(xyz[...,2]<=s['far'][y,x]+.16)

def refine_rear(meshes,slots):
    """The shipped decoder supports sparse UV only on the front two lamps.
    Subdivide the actual rear source lens sheets near the sampled light mask
    boundary. Do NOT expand/replace the surface, and never touch beams or rig.
    Split shared edges throughout their owning mesh (no interior T junctions).
    """
    from autoport_geometry import Mesh,unit_norm
    if not slots or not any(slots[2:]):return meshes
    out=list(meshes);remaining=min(4800,max(0,194000-sum(len(m.I) for m in meshes)))
    # Reserve for both sides. Outer physical covers have priority over internal
    # emitter faces (particularly important on thick red vertical tail lenses).
    for i,slot in enumerate(slots[2:],2):
        if not slot:continue
        quota=remaining//max(1,4-i)
        ids=[j for j,m in enumerate(meshes) if optic(m,1) and (surface(m) or (m.name,m.part,m.material) in slot['src'])]
        ids.sort(key=lambda j: ('glass' not in meshes[j].name.lower() and 'cover' not in meshes[j].name.lower(),j))
        for j in ids:
            m=out[j];P,N,C,I=m.P,m.N,m.C,m.I
            if len(I)>12000 or not np.any(P[:,0]*(1 if i&1 else -1)>.035):continue
            for depth in range(5):
                if quota<18:break
                q=P[I];xy=(q[:,:,:2]-slot['lo'])*slot['scale']
                overlap=np.all(xy.max(1)>=0,1)&np.all(xy.min(1)<=_SIZE-1,1)&np.all(q[:,:,0]*(1 if i&1 else -1)>.035,1)
                ids2=np.flatnonzero(overlap)
                if not len(ids2):break
                a=q[ids2];samples=np.concatenate((a,(a+np.roll(a,-1,axis=1))*.5,probes(a)),axis=1)
                vis=_rear_field(samples,slot);span=np.ptp(a[:,:,:2],axis=1).max(1)
                need=(vis.any(1)&~vis.all(1)&(span>.009))
                # Coarse cover triangles may miss an entire narrow LED with sparse samples.
                if depth<2:need |= (span>.045) & (~vis.any(1))
                want=ids2[need]
                if not len(want):break
                # Split the longest edge in projected space; across the whole
                # sheet, all faces using this exact source edge split together.
                edges=np.stack((I,np.roll(I,-1,axis=1)),axis=2)
                lens=np.linalg.norm(q[want,:,:2]-np.roll(q[want,:,:2],-1,axis=1),axis=2)
                e=edges[want,np.argmax(lens,axis=1)];e=np.unique(np.sort(e,axis=1),axis=0)
                all_e=np.sort(edges.reshape(-1,2),axis=1).astype('i8');mul=len(P)
                all_key=all_e[:,0]*mul+all_e[:,1];key=e[:,0].astype('i8')*mul+e[:,1]
                npos=np.searchsorted(key,all_key);sel=(npos<len(key))&(key[np.minimum(npos,len(key)-1)]==all_key)
                if sel.sum()>quota:break
                E=np.where(sel,npos+len(P),-1).reshape(-1,3)
                added=int(sel.sum());remaining-=added;quota-=added
                P=np.vstack((P,P[e].mean(1)));N=np.vstack((N,unit_norm(N[e].mean(1))));C=np.vstack((C,C[e].mean(1)))
                blocks=[]
                for flags in range(8):
                    rows=np.flatnonzero(np.sum((E>=0)*np.array([1,2,4]),axis=1)==flags)
                    if not len(rows):continue
                    a,b,c=I[rows].T;ab,bc,ca=E[rows].T
                    shapes=([(a,b,c)],[(a,ab,c),(ab,b,c)],[(b,bc,a),(bc,c,a)],
                        [(b,bc,ab),(a,ab,c),(ab,bc,c)],[(c,ca,b),(ca,a,b)],
                        [(a,ab,ca),(b,c,ab),(ab,c,ca)],[(c,ca,bc),(a,b,ca),(ca,b,bc)],
                        [(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)])[flags]
                    blocks.extend(np.stack(v,axis=1) for v in shapes)
                I=np.vstack(blocks).astype('u4')
            if I is not m.I:out[j]=Mesh(m.name,m.part,m.material,P,N,C,I,m.wheel)
    return out

def attach(P,N,C,D,I,labels,slots,extra):
    # Vertex UV belongs exclusively to tagged front triangles. Split the
    # welded render vertices only where a non-luminous neighbor shares them.
    atlas=np.zeros((1024,1024),'u1');uv=[];I=I.copy();extra.clear()
    arrays=[P,N,C,D];copies=[];nextid=len(P)
    for i in range(2):
        slot=slots[i];on=labels==i
        if slot is None or not on.any():continue
        used=np.unique(I[on]);other=np.unique(I[~on]);shared=np.intersect1d(used,other)
        ren=np.arange(nextid,dtype='u4')
        if len(shared):ren[shared]=np.arange(nextid,nextid+len(shared));copies.extend(shared.tolist());nextid+=len(shared);I[on]=ren[I[on]]
        xy=(P[used,:2]-slot['lo'])*slot['scale']
        # Pad each tile with black; coordinates outside source domain clamp to
        # black at wide margins, preventing bleeding from adjacent tiles.
        xy=np.clip(xy,-127,_SIZE-1+127)+np.array([128+512*i,128])+.5
        u=np.column_stack((ren[used],np.rint(xy*65535/1024).astype('u2')))
        uv.append(u);atlas[128:128+_SIZE,128+512*i:128+512*i+_SIZE]=slot['mask']
    if uv:
        u=np.vstack(uv);extra.update(uv=u[np.argsort(u[:,0])].astype(int).tolist(),texture=atlas.tobytes())
    if copies:arrays=[np.concatenate((a,a[np.asarray(copies)]),axis=0) for a in arrays]
    return *arrays,I
