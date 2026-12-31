"""Source-only visual selection and optional SSPK SHDW v1.  No inferred colliders.

SHDW ordinals reference live CARB triangles; the runtime intersects the selection
with surviving triangles, including detached components and disappearing glass.
Major existing window polygons can be opaque shadow caps. We do not synthesize
faces across holes or claim arbitrary imported multi-piece meshes are watertight.
"""
import re,struct,hashlib
import numpy as np

def words(s):
    s=re.sub(r'([A-Z])([A-Z][a-z])',r'\1_\2',s)
    s=re.sub(r'([a-z0-9])([A-Z])',r'\1_\2',s)
    return re.findall(r'[a-z0-9]+',s.casefold())

def compact(s):return ''.join(words(s))
_PHYSICAL_FLARE=('fenderflare','wheelarchflare','wheel flare','wheelflare','archflare','bodyflare','quarterflare')
_FX=('lensflare','lightflare','headlightflare','taillightflare','brakeflare','glowsprite','lightglow','headlightglow','taillightglow','brakeglow','lightcone','headlightcone','spotlightcone','volumetricbeam','volumelight','beamcone','glowplane','glowquad','glowbillboard','flareplane','flarequad','flarebillboard','lightbeam','headlightbeam','lightshaft','lightray','beamfx','glowfx','flarefx')
_TECH=('collisionmesh','collisionbox','collisionshape','collisionproxy','collisionvolume','physicsmesh','triggerbox','triggervolume','triggerzone','colmesh','colbox','boundingbox','boundbox','collisionlod')
def flare_quad(m):
    # A name alone is not geometric evidence: physical optics commonly have
    # glow/flare in their names. Only one planar, seam-welded rectangle with
    # two distinct triangle halves is eligible; keep layered or curved lenses.
    if not (2 <= len(m.I) <= 4):return False
    pts,inv=np.unique(m.P[m.I.reshape(-1)].round(6),axis=0,return_inverse=True)
    if len(pts)!=4:return False
    tri=np.unique(np.sort(inv.reshape(-1,3),axis=1),axis=0)
    if tri.shape!=(2,3) or any(len(set(row))!=3 for row in tri):return False
    common=np.intersect1d(*tri);outer=np.setdiff1d(np.arange(4),common)
    if len(common)!=2:return False
    a,b=pts[common];c,d=pts[outer];u=c-a;v=d-a
    extent=max(float(np.linalg.norm(b-a)),1e-6)
    return bool(np.linalg.norm(a+b-c-d)<=extent*.005 and abs(np.dot(u,v))<=.015*np.linalg.norm(u)*np.linalg.norm(v) and np.linalg.norm(np.cross(u,v))>extent*extent*1e-5)

def exclusion(m):
    # Materials may be named low/highbeam or glow and still be actual source
    # luminous polygons. Decisions about VFX geometry require mesh semantics.
    n=compact(m.name);t=words(m.name)
    if any(w in n for w in _TECH) or any(w in t for w in ('collider','trigger','collision','collisionbox','colmesh')):return 'technical geometry'
    if any(w in n for w in _PHYSICAL_FLARE):return None
    # Keep authored material geometry by default. Flare/glow billboards, not
    # real lamp lenses, reflectors, 3-D cones or arbitrary 'beam' objects.
    if not flare_quad(m) or getattr(m,'authored_optic',False):return None
    if any(w in n for w in ('fender','reflector','housing','cover','glass')):return None
    if not getattr(m,'additive_sprite',False) and not any(w in n for w in ('billboard','sprite','flarequad','glowquad','flareplane','glowplane')):return None
    if any(w in n for w in ('glowsprite','flaresprite','lensflare','lightflare','glowplane','glowquad','flarequad','flareplane','glowbillboard','flarebillboard')):return 'planar flare/glow billboard'
    if any(w in n for w in ('billboard','sprite')) and any(w in compact(m.material) for w in ('flare','glow')):return 'planar flare/glow billboard' 
    # Standalone effect noun at end of object name, with optional side/index.
    # Structural cross beams and steering-column meshes are not light beams.
    if any(w in n for w in ('lowbeam','highbeam','crossbeam','framebeam','supportbeam','roofbeam','chassisbeam','rollcagebeam','axlebeam','wheelarch')) or any(w in t for w in ('fender','bumper','structure','frame','body','chassis','roof','floor','support','engine','suspension','steering','axle','reinforcement','pillar','crossmember','rail')):return None
    if re.search(r'(?:^|[_ .-])(?:flare|glow)(?:[_ .-](?:left|right|l|r|fl|fr|rl|rr|[0-9]+))*$',m.name.casefold()):return 'planar flare/glow billboard'
    return None

def filter_visual(meshes):
    keep=[];removed=[]
    # Only remove authored higher LODs if an exact base LOD0 exists. A standalone
    # LOD1-only asset is not replaced with imaginary missing geometry.
    def lod(m):
        q=re.search(r'(?:[_ .-]|^)lod[_ .-]?(\d+)$',m.name.casefold())
        return (m.name.casefold()[:q.start()],int(q.group(1))) if q else (m.name.casefold(),0)
    zero={(lod(m)[0],m.part) for m in meshes if lod(m)[1]==0}
    for m in meshes:
        why=exclusion(m);base,level=lod(m)
        if not why and level>0 and (base,m.part) in zero and not m.wheel:why='higher LOD'
        if why:removed.append(dict(name=m.name,material=m.material,part=m.part,triangles=len(m.I),reason=why))
        else:keep.append(m)
    return keep,removed

def shadow_role(m):
    n=compact(m.name);k=compact(m.material)
    if exclusion(m):return 'exclude technical/effect geometry'
    if 'glass' in n or 'glass' in k or 'windshield' in n or 'windscreen' in n or 'window' in n:
        # Cabin glazing forms a large existing outer shell: preserve as an
        # opaque depth cap from source triangles, never as glass shading.
        if any(s in n for s in ('headlight','taillight','lamp','mirror','signal','indicator','marker','brakelight','foglight','lightglass','led','lens')):return 'exclude small optical glass'
        if any(s in n for s in ('windshield','windscreen','backlight','backglass','rearwindow','doorglass','sideglass','quarterglass','cargo','roofglass','sunroof','moonroof','panoram','window')):return 'opaque window cap'
        return 'retain unknown glass shape'
    if any(s in n for s in ('dashboard','dashpanel','instrumentcluster','gauges','gaugeplate','needle','floorcarpet','floormat','seatbelt','headrest','steeringwheel','doorcard','interiortrim','seatstitch','headliner','centerconsole','centconsole','sunvisor','intmirror','upperdash','3rdrow','thirdrow')) or any(s in words(m.name) for s in ('dash','seat','seats')):return 'exclude known interior detail'
    if any(s in n+k for s in ('decal','sticker')):return 'exclude flat decal'
    return 'opaque source geometry'

def shadow_ordinals(meshes,valid_tri,indices):
    roles=np.concatenate([np.repeat(shadow_role(m),len(m.I)) for m in meshes])[valid_tri]
    assert len(roles)==len(indices)
    eligible=np.asarray([not str(q).startswith('exclude ') for q in roles])
    # Deduplicate exact identical vertex triplets. Unlike position-only
    # merging, these triangles have identical skinned positions and visibility.
    keys=np.sort(indices,axis=1);_,unique=np.unique(keys,axis=0,return_index=True)
    mask=np.zeros(len(indices),dtype=bool);mask[unique]=True
    # If two triangles with the same triplet use different materials choose
    # an eligible source face, not the excluded first duplicate.
    if np.any(~eligible[unique]):
        good=np.flatnonzero(eligible);_,unique2=np.unique(keys[good],axis=0,return_index=True)
        mask[:]=False;mask[good[unique2]]=True
    ordinals=np.flatnonzero(eligible&mask).astype(int).tolist()
    report={'source_triangles':len(indices),'shadow_triangles':len(ordinals),'removed_triangles':len(indices)-len(ordinals),'subsets':{str(k):int(v) for k,v in zip(*np.unique(roles,return_counts=True))},'opaque_caps':int(np.count_nonzero(roles=='opaque window cap')),'watertight_guaranteed':False,'representation':'original surviving deformed triangle subset; major existing window geometry as opaque depth caps; no synthesized walls'}
    return ordinals,report

def pack_shadow_metadata(car,ordinals):
    ordinals=np.asarray(ordinals,dtype='<u4')
    chunk=struct.pack('<4sI32sI',b'SHDW',1,hashlib.sha256(car).digest(),len(ordinals))+ordinals.tobytes()
    validate_shadow_metadata(car,chunk)
    return chunk

def validate_shadow_metadata(car,chunk):
    if len(car)<28 or len(chunk)<48:raise ValueError('Short SHDW')
    m,v,sha,n=struct.unpack_from('<4sI32sI',chunk)
    tri=struct.unpack_from('<I',car,24)[0]//3
    if m!=b'SHDW' or v!=1 or sha!=hashlib.sha256(car).digest() or not (1<=n<=tri) or len(chunk)!=44+4*n:raise ValueError('Invalid SHDW metadata')
    idx=np.frombuffer(chunk,'<u4',offset=44)
    if idx[-1]>=tri or np.any(idx[1:]<=idx[:-1]):raise ValueError('Invalid SHDW ordinal sequence')
    return idx
