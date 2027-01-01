"""COLL v1. Collision-only source coordinates; no render mesh coplanar sheets or invisible car-wide hull."""
from collections import Counter,defaultdict
import hashlib,struct,itertools,re,math
import numpy as np
from autoport_profile import table
from autoport_rig import panel_kind,semantic_panel_roles

def kind(s):
 t=s.lower()
 if any(k in t for k in ('glass','window','lamp','headlight','taillight','mirror','seat','wheel','tire','tyre','axle','hub','spoiler','trim','badge','sunvisor','muffler','exhaust','interior','decal','fueltank','reflector','logo','emblem','license','liner')):return None
 if any(k in t for k in ('radsupport','radiator','frontcore','slam_panel','core_support','rad_support')):return 'radiator'
 if any(k in t for k in ('engineblock','engine_block','motorblock','shortblock','longblock','cylinderhead')):return 'engine'
 if 'roof' in t:return 'roof'
 return panel_kind(t) or ('frame' if any(k in t for k in ('body','frame','cab','unibody','pillar','firewall','sill','rocker','bulkhead','shell','monocoque')) else '')

def hull_faces(P):
 # Convex hull ONLY of explicitly authored engine_block nodes. Merge coplanar facets.
 if len(P)<4:return []
 if len(P)>24:
  chosen=[int(np.argmin(P[:,0]))];ds=np.sum((P-P[chosen[0]])**2,axis=1)
  for _ in range(23):
   i=int(np.argmax(ds));chosen.append(i);ds=np.minimum(ds,np.sum((P-P[i])**2,axis=1))
  return [tuple(chosen[i] for i in t) for t in hull_faces(P[chosen])]
 if np.linalg.matrix_rank(P-P.mean(0),tol=.003)<3:return []
 facets={}
 for i,j,k in itertools.combinations(range(len(P)),3):
  n=np.cross(P[j]-P[i],P[k]-P[i]);l=np.linalg.norm(n)
  if l<1e-6:continue
  n/=l;d=(P-P[i])@n
  if d.max()>.0004 and d.min()<-.0004:continue
  key=tuple(np.nonzero(abs(d)<.0004)[0]);facets[key]=n if d.mean()<0 else -n
 out=[]
 for ids,n in facets.items():
  si=np.asarray(ids);p=P[si];c=p.mean(0);u=p[np.argmax(np.linalg.norm(p-c,axis=1))]-c;u/=np.linalg.norm(u);v=np.cross(n,u)
  # Andrew monotone chain on coplanar facet, eliminates internal and collinear points.
  pp=sorted(((float((x-c)@u),float((x-c)@v),int(i)) for x,i in zip(p,si)))
  def chain(a):
   h=[]
   for q in a:
    while len(h)>1 and ((h[-1][0]-h[-2][0])*(q[1]-h[-2][1])-(h[-1][1]-h[-2][1])*(q[0]-h[-2][0]))<=1e-9:h.pop()
    h.append(q)
   return h
  order=[a[2] for a in chain(pp)[:-1]+chain(pp[::-1])[:-1]]
  out.extend((order[0],x,y) for x,y in zip(order[1:],order[2:]))
 return out

def gen(rig,parts,raw,meshes,offset,notes):
 ids=rig['_source_index'];records=rig['nodes'];P=np.array([n['pos'] for n in records]);off=np.array(offset)
 M={i:(np.asarray(r['pos'])+off,ids[i]) for i,r in raw.items() if i in ids}
 semantics=semantic_panel_roles(parts);role_evidence=Counter()
 # Classify an integrated roof by actual high, broad, horizontal structural faces,
 # rather than making an independent lid over the whole cabin.
 hi=P[:,1].max();lo=P[:,1].min();roof_min=hi-.20*(hi-lo)
 verts=[];lookup={};faces=[];seen=set();roles=Counter();owner_hit=Counter()
 def vertex(p,n):
  key=(*np.round(p,5),int(n))
  if key not in lookup:lookup[key]=len(verts);verts.append((np.asarray(p),int(n)))
  return lookup[key]
 def tri(coords,role,owner):
  if any(np.linalg.norm(p-P[n])>1.0 or not np.isfinite(p).all() for p,n in coords):return
  pts=[p for p,n in coords];v1,v2=pts[1]-pts[0],pts[2]-pts[0]
  if max(np.linalg.norm(v1),np.linalg.norm(v2),np.linalg.norm(v1-v2))>4.5 or np.linalg.norm(np.cross(v1,v2))<.00005:return
  tri_ids=tuple(vertex(p,n) for p,n in coords);key=tuple(sorted(tri_ids))
  if len(set(key))!=3 or key in seen:return
  seen.add(key);faces.append(tri_ids);roles[role]+=1;owner_hit[owner]+=1
  if role=='frame':
   N=np.cross(v1,v2);L=np.linalg.norm(N)
   if min(p[1] for p in pts)>=roof_min and abs(N[1])>.72*L and np.ptp(np.array(pts)[:,0])>.15:
    role_evidence['integrated_roof']+=1
  if len(verts)>8192 or len(faces)>8192:raise ValueError('Authored physical collision surface exceeds mobile budget; refusing partial shell')
 for owner,obj in parts.items():
  role=kind(owner)
  if not role:
   slot_role=semantics.get(owner)
   if slot_role:role=slot_role
   elif role is not None:
    labs=[obj.get('slotType'),(obj.get('information') or {}).get('name') if isinstance(obj.get('information'),dict) else None]
    verified={kind(label) for label in labs if isinstance(label,str)}-{None,''}
    if len(verified)==1:role=verified.pop()
  if role is None:continue
  for row in table(obj.get('triangles')):
   if row.get('collision') is False or 'NONCOLLIDABLE' in str(row.get('triangleType','')).upper():continue
   ids3=[row.get('id'+str(x)+':',row.get('id'+str(x))) for x in (1,2,3)]
   if all(isinstance(s,str) and s in M for s in ids3):tri([M[s] for s in ids3],role or 'source',owner)
 # Some mods supply the engine itself as a braced node cube with no triangles.
 # engineGroup is explicit semantics. Never fill an entire body/door aperture with a hull.
 engines=defaultdict(list)
 for n,r in raw.items():
  e=r['raw'].get('engineGroup','');groups=[e] if isinstance(e,str) else e if isinstance(e,list) else []
  if n in M and any(k in ('engine_block','engineblock') for k in groups):engines[r['part']].append(M[n])
 for owner,entries in engines.items():
  if owner_hit[owner]>0:continue
  for t in hull_faces(np.array([p for p,n in entries])):tri([entries[i] for i in t],'engine',owner)
 # Source-geometry topology fallback for specific missing physical components. Voxel
 # representatives snap to an actual mesh vertex, never fabricate a plate across an opening.
 structural=np.array([i for i,n in enumerate(records) if n['zone']!=4 and not str(n.get('name','')).startswith('wheel_')],dtype=int)
 cache=set(owner_hit);done=set();supp=0
 for m in meshes:
  role=kind(m.name);owner=m.part
  if owner in cache or role not in ('engine','radiator','roof','hood','trunk','door','fender','frame') or not len(m.I):continue
  if max(np.ptp(m.P,axis=0))<.20:continue
  group=rig.get('mesh_groups',{}).get(m.name)
  allowed=np.asarray(rig.get('part_groups',{}).get(group,structural),dtype=int)
  if not len(allowed):continue
  coords=m.P.astype(float);step=max(.09,max(np.ptp(coords,axis=0))/10)
  _,ix,inv=np.unique(np.floor(coords/step+.5).astype('i4'),axis=0,return_index=True,return_inverse=True)
  mapped=inv[m.I];keep=(mapped[:,0]!=mapped[:,1])&(mapped[:,1]!=mapped[:,2])&(mapped[:,2]!=mapped[:,0]);mapped=mapped[keep]
  if not len(mapped):continue
  v=coords[ix];anchors=[int(allowed[np.argmin(np.sum((P[allowed]-x)**2,axis=1))]) for x in v]
  for a,b,c in mapped:
   tri([(v[i],anchors[i]) for i in (a,b,c)],role,owner)
  done.add(owner);supp+=len(mapped)
 flags=sorted(set(i for k,g in rig['part_groups'].items() for i in g))
 if not flags:return None,{'enabled':False,'reason':'No source-verifiable closure group and exterior nodes; no COLL emitted','missing_verified_roles':['exterior_nodes']}
 if not faces:raise ValueError('No verified physical source collision surface for exterior nodes')
 covered=set(roles)
 if role_evidence['integrated_roof']:covered.add('roof')
 # Required regional evidence; a missing region is a reportable approximation, not a fictional plane.
 expected={'frame','engine','radiator','fender','roof'}
 expected.update(x for k in parts if (x:=semantics.get(k) or panel_kind(k)) in ('hood','door','trunk'))
 return (verts,faces,flags),dict(enabled=True,missing_verified_roles=sorted(expected-covered),source_slot_roles=semantics,region_evidence=dict(role_evidence),surface_vertices=len(verts),triangles=len(faces),exterior_nodes=len(flags),categories=dict(roles),visual_fallback_owners=sorted(done),source_engine_blocks=len(engines))

def cross_brace(rig,raw_links):
 P=np.array([r['pos'] for r in rig['nodes']]);edge={tuple(sorted((b['a'],b['b']))) for b in rig['beams']};mapped=rig['_source_index']
 src={tuple(sorted((mapped[a],mapped[b]))) for a,b,_ in raw_links if a in mapped and b in mapped}
 added=[]
 for name,ids in rig['part_groups'].items():
  if len(ids)<4:continue
  pts=P[ids];center=pts.mean(0);_,_,V=np.linalg.svd(pts-center,full_matrices=False)
  q=(pts-center)@V[:2].T;span=np.ptp(q,axis=0)
  if min(span)<.18:continue
  got=set();options={-1:[],1:[]}
  for i,j in itertools.combinations(range(len(ids)),2):
   a,b=sorted((ids[i],ids[j]));dx,dy=(q[i]-q[j])/span
   if min(abs(dx),abs(dy))<.28 or np.linalg.norm(P[a]-P[b])<.20:continue
   sign=1 if dx*dy>0 else -1
   if (a,b) in edge:got.add(sign)
   options[sign].append((int((a,b) in src),min(abs(dx),abs(dy)),a,b))
  for sg in (-1,1):
   if sg in got or not options[sg]:continue
   _,_,a,b=max(options[sg]);template=next((x for x in rig['beams'] if x['a'] in ids and x['b'] in ids),None)
   if template:
    rig['beams'].append({**template,'a':a,'b':b});edge.add((a,b));added.append(dict(group=name,a=a,b=b,source_edge=(a,b) in src))
 return added

def pack(carb,model,overhead=()):
 verts,faces,flags=model
 overhead=sorted(overhead)
 if len(overhead)>36 or len(overhead)!=len(set(overhead)) or not set(overhead)<=set(flags):raise ValueError('Invalid COLL overhead probes')
 suffix=(struct.pack('<I',len(overhead))+np.array(overhead,'<u4').tobytes()) if overhead else b''
 head=struct.pack('<4I',2 if overhead else 1,len(verts),len(faces),len(flags))+hashlib.sha256(carb).digest()
 return head+b''.join(struct.pack('<3fI',*p,n) for p,n in verts)+np.array(faces,'<u4').tobytes()+np.array(flags,'<u4').tobytes()+suffix

def validate(carb,b):
 if len(b)<48:raise ValueError('Short COLL')
 ver,v,t,n=struct.unpack_from('<4I',b)
 end=48+16*v+12*t+4*n
 if ver==2:
  if len(b)<end+4:raise ValueError('Truncated COLL overhead probes')
  count=struct.unpack_from('<I',b,end)[0]
  if not 1<=count<=min(36,n) or len(b)!=end+4+4*count:raise ValueError('Invalid COLL overhead count')
 elif ver!=1 or len(b)!=end:raise ValueError('Invalid COLL version/length')
 if not 1<=v<=8192 or not 1<=t<=8192 or not 1<=n<=512 or hashlib.sha256(carb).digest()!=b[16:48]:raise ValueError('Invalid COLL metadata')
 N=struct.unpack_from('<I',carb,8)[0];xyz=np.ndarray((v,4),'<f4',buffer=b,offset=48)[:,:3];nodes=np.ndarray((v,4),'<u4',buffer=b,offset=48)[:,3];idx=np.frombuffer(b,dtype='<u4',count=3*t,offset=48+16*v);ex=np.frombuffer(b,dtype='<u4',count=n,offset=48+16*v+12*t)
 if not np.isfinite(xyz).all() or nodes.max()>=N or idx.max()>=v or ex.max()>=N or np.any(ex[1:]<=ex[:-1]):raise ValueError('Invalid COLL nodes/faces')
 if ver==2:
  probes=np.frombuffer(b,dtype='<u4',offset=end+4,count=count)
  if np.any(probes[1:]<=probes[:-1]) or not set(probes)<=set(ex):raise ValueError('Invalid COLL overhead IDs')
