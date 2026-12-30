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
            rows[key.casefold()].append((axle,on if isinstance(on,str) else '',tuple(sorted(keys))))
    return {k:v[0] for k,v in rows.items() if v[0][0] is not None and all(x==v[0] for x in v)}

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
            if alpha:arr=sm[:,:,3] if np.ptp(sm[:,:,3]) else rgb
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

def prepare(meshes,selected,pal):
    c=controls(selected);cached={};s=[[] for _ in range(4)]
    for m in meshes:
        key=m.material.casefold()
        if key not in c:continue
        axle,on,keys=c[key]
        if not optic(m,axle):continue
        if on not in cached:cached[on]=data(pal,on)
        kind,maps=cached[on]
        if kind=='inert':continue
        if kind=='missing' and not dedicated(m):continue
        if kind=='textured' and getattr(m,'lamp_corner_uv',None) is None:
            if not dedicated(m):continue
            kind,maps='missing-uv',None
        emit=m.P[m.I];end=np.all(emit[:,:,2]*(1 if axle else -1)>0,1)
        for side in range(2):
            idx=np.flatnonzero(end & np.all(emit[:,:,0]*(1 if side else -1)>.035,1))
            if len(idx):s[axle*2+side].append((m,idx,maps,kind))
    out=[make_slot(a) if a else None for a in s]
    return [v if v is not None and np.max(v['mask'])>=8 else None for v in out]

def slot_faces(m,slots,want_uv):
    q=m.P[m.I];labels=np.full(len(q),-1,'i1');k=(m.name,m.part,m.material)
    for i,slot in enumerate(slots):
        if slot is None or not optic(m,i//2):continue
        direct=k in slot['src']
        if not direct and not surface(m):continue
        # Fuzzy names never create an emitter. Only real glass overlapping the
        # source emission in the same lamp and at the same end may carry it.
        if not direct and m.part not in slot['owners'] and family(m.name)!=i//2:continue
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
