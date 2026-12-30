#!/usr/bin/env python3
"""AutoPort: offline, bounded BeamNG data -> SteelSpring package.
This tool is also a future backend API; convert() performs no publication or
network work. It never executes Lua, binaries, JavaScript, or other mod code.
"""
from __future__ import annotations
import argparse,collections,contextlib,hashlib,io,json,math,os,pathlib,re,stat,struct,sys,tempfile,unicodedata,wave,zipfile,zlib
import numpy as np
from lxml import etree as ET
from web_archive import register,cached_tree,unregister,data_size,read_text_data,entry,is_alias
from carbin import binary
from autoport_geometry import (GeometryError,Mesh,MaterialPalette,read_dae,fallback_geometry,simplify_meshes,clean_mesh,unit_norm)
ROOT=pathlib.Path(__file__).resolve().parents[1]
MAX_PACKAGE=64*1024*1024
MAX_FILES=10000;MAX_FILE=384*1024*1024;MAX_TOTAL=2*1024*1024*1024;MAX_TEXT=32*1024*1024
DATA_EXT={'.pc','.jbeam','.json','.dae','.dts','.obj','.mtl','.glb','.png','.jpg','.jpeg','.dds','.tga','.bmp','.webp','.wav','.ogg'}
CHUNKS={b'NAME',b'CARB',b'WHEL',b'PWR1',b'AUDI'}
class AutoPortError(ValueError):pass
def require(test,msg):
    if not test:raise AutoPortError(msg)
def regular(p):
    s=p.lstat()
    attr=getattr(s,'st_file_attributes',0)
    require(not stat.S_ISLNK(s.st_mode) and not (attr & getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400)),f'Links/reparse points not accepted: {p.name}')
    require(stat.S_ISREG(s.st_mode) or stat.S_ISDIR(s.st_mode),f'Non-regular input: {p.name}')
    return s
def path_parts(name):
    require(isinstance(name,str) and 0<len(name)<=1024 and '\x00' not in name,'Invalid archive path')
    s=name.replace('\\','/')
    require(not s.startswith('/') and ':' not in s,'Absolute/drive archive path rejected')
    bits=s.rstrip('/').split('/')
    require(0<len(bits)<=32 and all(0<len(x)<=240 and x not in ('.','..') for x in bits),'Archive traversal or invalid path component')
    reserved=re.compile(r'^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)',re.I)
    for x in bits:
        require(x==x.rstrip('. ') and not reserved.match(x),'Unsafe Windows archive name')
        require(not any(c in '<>"|?*' or ord(c)<32 or unicodedata.category(c) in ('Cf','Cs') for c in x),'Unsafe archive path character')
    return tuple(bits)
def bounded_dds(z,info):
    """Allow legitimate constant BC textures with huge compression ratio.
    A valid fixed-size 2D block-compressed mip chain, not arbitrary archive data.
    It is still streamed and pixel/file caps remain enforced.
    """
    if not info.filename.casefold().endswith('.dds') or info.file_size>64*1024*1024:return False
    try:
        with z.open(info) as f:h=f.read(148)
        if len(h)<128 or h[:4]!=b'DDS ' or struct.unpack_from('<I',h,4)[0]!=124:return False
        height,width=struct.unpack_from('<2I',h,12);mips=max(1,struct.unpack_from('<I',h,28)[0]);fourcc=h[84:88]
        if not (1<=width<=8192 and 1<=height<=8192 and width*height<=16*1024*1024 and mips<=1+int(math.log2(max(width,height)))):return False
        if struct.unpack_from('<I',h,112)[0]&0x0020fe00:return False # no cube/volume
        header=128
        if fourcc==b'DX10':
            if len(h)<148:return False
            fmt,dim,misc,array,_=struct.unpack_from('<5I',h,128)
            if dim!=3 or misc&4 or array!=1:return False
            block=8 if fmt in (70,71,72,79,80,81) else 16 if fmt in (73,74,75,76,77,78,82,83,84,94,95,96,97,98,99) else 0
            header=148
        else:block=8 if fourcc in (b'DXT1',b'BC4U',b'BC4S',b'ATI1') else 16 if fourcc in (b'DXT3',b'DXT5',b'BC5U',b'BC5S',b'ATI2') else 0
        if not block:return False
        expected=header+sum(max(1,(max(1,width>>i)+3)//4)*max(1,(max(1,height>>i)+3)//4)*block for i in range(mips))
        return expected==info.file_size
    except (OSError,ValueError,RuntimeError,struct.error,zipfile.BadZipFile):return False

def safe_extract_zip(source,dst):
    """Validate all archive entries, then stream ONLY supported data files.
    The destination must be an empty real directory. No extractall()."""
    source=pathlib.Path(source);dst=pathlib.Path(dst)
    require(source.is_file(),'ZIP input missing');regular(source)
    dst.mkdir(parents=True,exist_ok=True);require(dst.is_dir(),'ZIP destination must be directory');regular(dst)
    require(not any(dst.iterdir()),'ZIP destination is not empty')
    resolved=dst.resolve();actual_total=0
    try:
        with zipfile.ZipFile(source) as z:
            infos=z.infolist();require(0<len(infos)<=MAX_FILES,'Archive entry count limit')
            canonical={};seen=set();types={};entries=[];total=0
            for info in infos:
                original=getattr(info,'orig_filename',info.filename)
                bits=path_parts(original)
                isdir=info.is_dir() or info.filename.endswith(('\\','/'))
                mode=info.external_attr>>16
                kind=stat.S_IFMT(mode)
                require(not stat.S_ISLNK(mode) and (info.create_system!=3 or kind in (0,stat.S_IFDIR,stat.S_IFREG)),'Archive symlink/special file rejected')
                if info.create_system!=3:require(not (info.external_attr&0x400),'Archive reparse point rejected')
                require(not info.flag_bits&1,'Encrypted ZIP entries not supported')
                size=int(info.file_size);total+=size
                require(0<=size<=MAX_FILE and total<=MAX_TOTAL,'Archive decompressed size limit')
                if size>8*1024*1024:
                    require(size/max(1,info.compress_size)<=250 or bounded_dds(z,info),'Archive compression ratio limit')
                # Prefix-level case collisions, including file vs directory.
                for i in range(1,len(bits)+1):
                    prefix=bits[:i];key=tuple(unicodedata.normalize('NFC',x).casefold() for x in prefix)
                    old=canonical.get(key)
                    require(old is None or old==prefix,'Archive casefold/Unicode name collision')
                    canonical[key]=prefix
                    tp='dir' if i<len(bits) or isdir else 'file'
                    require(key not in types or types[key]==tp,'Archive file/directory conflict')
                    types[key]=tp
                key=tuple(unicodedata.normalize('NFC',x).casefold() for x in bits)
                require(key not in seen,'Archive duplicate entry');seen.add(key)
                if not isdir and pathlib.PurePosixPath(bits[-1]).suffix.lower() in DATA_EXT:
                    entries.append((info,bits))
            indexed=[]
            for info,bits in entries:
                target=resolved.joinpath(*bits)
                require(target.resolve().is_relative_to(resolved),'Archive extraction path escape')
                target.parent.mkdir(parents=True,exist_ok=True)
                target.touch(exist_ok=False)
                indexed.append((target,info.filename))
            result={'entries':len(infos),'data_files':len(entries),'expanded_size':total,'extracted_size':0,'archive_io':'indexed read-only; decompress members on demand'}
            register(resolved,source,indexed,result)
            return result
    except zipfile.BadZipFile as e:raise AutoPortError(f'Invalid ZIP: {e}') from e
def checked_tree(directory):
    root=pathlib.Path(directory);regular(root);base=root.resolve();count=0;total=0;files=[];names=set()
    for r,dirs,fs in os.walk(base,followlinks=False):
        for d in dirs:
            p=pathlib.Path(r)/d;regular(p);path_parts(p.relative_to(base).as_posix());count+=1
        for f in fs:
            p=pathlib.Path(r)/f;s=regular(p);bits=path_parts(p.relative_to(base).as_posix())
            key=tuple(unicodedata.normalize('NFC',x).casefold() for x in bits)
            require(key not in names,'Folder casefold/Unicode path collision');names.add(key)
            count+=1;size=data_size(p);total+=size
            require(count<=MAX_FILES and size<=MAX_FILE and total<=MAX_TOTAL,'Folder input size or count limit')
            require(p.resolve().is_relative_to(base),'Folder reference leaves root')
            if p.suffix.lower() in DATA_EXT:files.append(p)
        require(count<=MAX_FILES,'Folder entry count limit')
    return sorted(files,key=lambda p:p.as_posix().casefold()),{'entries':count,'data_files':len(files),'expanded_size':total}
@contextlib.contextmanager
def input_tree(source):
    source=pathlib.Path(source)
    if source.is_file() and source.suffix.lower()=='.zip':
        with tempfile.TemporaryDirectory(prefix='steel-autoport-') as tmp:
            info=safe_extract_zip(source,tmp)
            try:
                ws=cached_tree(tmp);yield ws.root,ws.files,info
            finally:unregister(tmp)
    elif source.is_dir():
        regular(source);root=source.resolve();ws=cached_tree(root)
        if ws:yield ws.root,ws.files,ws.report
        else:
            files,info=checked_tree(root);yield root,files,info
    else:raise AutoPortError('Supply a local mod folder or ZIP archive')
TOK=re.compile(r'\s+|//[^\r\n]*|/\*[\s\S]*?\*/|"(?:[^"\\]|\\.)*"|[{}\[\]:,]|[^\s{}\[\]:,"]+')
def load_relaxed(path,notes=None):
    p=pathlib.Path(path);require(p.is_file() and data_size(p)<=MAX_TEXT,'JBeam/JSON file size limit')
    t=read_text_data(p,'utf-8-sig',errors='strict')
    try:return json.loads(t)
    except (ValueError,RecursionError):pass
    tokens=[];end=0
    for m in TOK.finditer(t):
        require(m.start()==end,'Unrecognized relaxed text token');end=m.end();s=m.group()
        if s.isspace() or s.startswith('//') or s.startswith('/*'):continue
        tokens.append(s)
        require(len(tokens)<=3_000_000,'JBeam token count limit')
    require(end==len(t),'Invalid trailing JSON/JBeam data')
    i=0
    def atom(s):
        if s.startswith('"'):
            try:return json.loads(s)
            except ValueError:return s[1:-1] # legacy JBeam literal Windows path escapes; data only
        if s=='true':return True
        if s=='false':return False
        if s=='null':return None
        try:
            n=int(s);return n
        except ValueError:
            try:return float(s)
            except ValueError:return s
    repairs=0
    def read(depth=0,ignored_trigger=False):
        nonlocal i,repairs
        require(depth<=64 and i<len(tokens),'Relaxed structure too deep or incomplete')
        x=tokens[i];i+=1
        if x=='{':
            o={}
            while i<len(tokens):
                x=tokens[i];i+=1
                if x=='}':return o
                if x==',':continue
                k=str(atom(x))
                require(i<len(tokens) and tokens[i]==':','Missing JBeam key colon');i+=1
                trigger=ignored_trigger or k.casefold() in ('triggers','triggers2')
                # Some source mods contain a stray separator in ignored UI
                # trigger coordinates. Recover exactly one separator before
                # a finite numeric literal ONLY within trigger metadata; never
                # repair malformed nodes, beams, driveline or material values.
                if trigger and i+1<len(tokens) and tokens[i]==',' and re.fullmatch(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?',tokens[i+1]) and math.isfinite(float(tokens[i+1])):
                    i+=1;repairs+=1
                o[k]=read(depth+1,trigger)
            raise AutoPortError('Unclosed object')
        if x=='[':
            a=[]
            while i<len(tokens):
                if tokens[i]==']':i+=1;return a
                if tokens[i]==',':i+=1;continue
                a.append(read(depth+1,ignored_trigger))
            raise AutoPortError('Unclosed array')
        require(x not in (':',',','}',']'),'Unexpected JSON punctuation')
        return atom(x)
    data=read();require(i==len(tokens),'Trailing relaxed JBeam/JSON tokens')
    if repairs and notes is not None:notes.add(f'{p.name}: recovered {repairs} stray numeric separator(s) only in ignored UI trigger metadata; source physics/mounts unchanged')
    return data
def vehicle_candidates(root,files):
    # Standard mod layout, including an optional top-level wrapper folder.
    choices={};files=[p for p in files if not is_alias(p)]
    for f in files:
        if f.suffix.lower()!='.jbeam':continue
        rel=f.relative_to(root).parts
        for i,k in enumerate(rel[:-2]):
            if k.casefold()=='vehicles' and rel[i+1].casefold()!='common':
                v=root.joinpath(*rel[:i+2]);choices[v]=root.joinpath(*rel[:i]);break
    if not choices:
        # Direct vehicle folder support, or named static mesh folder fallback.
        if any(f.parent==root and f.suffix.lower() in ('.jbeam','.dae','.dts','.obj','.glb') for f in files):choices[root]=root
        else:
            for f in files:
                if f.name.lower()=='info.json' and any(q.parent==f.parent and q.suffix.lower() in ('.jbeam','.dae','.dts','.obj','.glb') for q in files):choices[f.parent]=root
    require(choices,'No supported vehicle folder in source')
    return choices
def find_vehicle(root,files,vehicle):
    choices=vehicle_candidates(root,files)
    if vehicle:
        found=[v for v in choices if v.name.casefold()==str(vehicle).casefold()]
        require(len(found)==1,f'Unknown or ambiguous vehicle {vehicle}; available {[v.name for v in choices]}')
        sel=found[0]
    else:
        require(len(choices)==1,'Multiple vehicles; choose --vehicle: '+', '.join(sorted(v.name for v in choices)))
        sel=next(iter(choices))
    return choices[sel],sel
def select_config(vdir,files,config,notes):
    inf=next((q for q in files if q.parent==vdir and q.name.casefold()=='info.json'),None)
    info={}
    if inf:
        try:info=load_relaxed(inf)
        except Exception as e:notes.add('Vehicle info unreadable: '+str(e))
    if not isinstance(info,dict):info={}
    pcs=[q for q in files if q.parent==vdir and q.suffix.lower()=='.pc']
    hint=config or info.get('default_pc')
    if hint:
        hint=str(hint).replace('\\','/')
        require('/' not in hint and ':' not in hint,'Config must be a vehicle PC name, not a path')
        matches=[q for q in pcs if q.stem.casefold()==hint.casefold() or q.name.casefold()==hint.casefold()]
        if not matches and config:raise AutoPortError(f'Config {hint} absent; available {[q.stem for q in pcs]}')
        if matches:
            require(len(matches)==1,'Ambiguous config name');pc=matches[0]
            c=load_relaxed(pc);require(isinstance(c,dict),'Config is not a JSON object');return info,c,pc.stem
        notes.add('Default PC named in info.json not available')
    if len(pcs)==1:
        c=load_relaxed(pcs[0]);require(isinstance(c,dict),'Config object required');return info,c,pcs[0].stem
    if len(pcs)>1:raise AutoPortError('Choose --config: '+', '.join(q.stem for q in pcs))
    notes.add('No .pc file; using statically resolved main/default slots where available')
    return info,{},'default'
_PARTS_CACHE={}
def clear_parts_cache():_PARTS_CACHE.clear()
def vehicle_asset_dir(source_root,path):
    parts=path.relative_to(source_root).parts
    return tuple(parts[:2]) if len(parts)>=3 and parts[0].casefold()=='vehicles' else None
def common_asset(source_root,path):
    folder=vehicle_asset_dir(source_root,path)
    return bool(folder and folder[1].casefold()=='common')
def supplemental_vehicle(source_root,path,vdir):
    folder=vehicle_asset_dir(source_root,path)
    return folder if folder and folder[1].casefold()!='common' and is_alias(path) and not path.is_relative_to(vdir) else None
def get_parts(source_root,vdir,files,notes):
    jbs=[f for f in files if f.suffix.lower()=='.jbeam' and (f.is_relative_to(vdir) or common_asset(source_root,f) or supplemental_vehicle(source_root,f,vdir))]
    # Common processed first, authoritative vehicle/non-copy files last.
    jbs.sort(key=lambda f:(not bool(supplemental_vehicle(source_root,f,vdir)),f.is_relative_to(vdir),'copy' not in f.name.casefold(),f.as_posix().casefold()))
    key=(str(source_root),str(vdir)) if jbs and entry(jbs[0]) and sum(data_size(f) for f in jbs)<=16*1024*1024 else None
    if key in _PARTS_CACHE:
        parts,origins,errors,warnings=_PARTS_CACHE[key];notes.update(warnings);return parts,origins,errors
    before=set(notes);parts={};origins={};duplicates=0;errors=[];supplemental_conflicts=set()
    for f in jbs:
        try:j=load_relaxed(f,notes)
        except (ValueError,TypeError,KeyError,UnicodeError,OSError) as exc:errors.append(f.name+': '+str(exc));continue
        if not isinstance(j,dict):continue
        for k,o in j.items():
            if isinstance(o,dict) and isinstance(k,str):
                if k in parts:duplicates+=1
                external=supplemental_vehicle(source_root,f,vdir)
                if external and (k in supplemental_conflicts or (k in parts and parts[k]!=o)):
                    supplemental_conflicts.add(k);parts.pop(k,None);origins.pop(k,None);continue
                if not external:supplemental_conflicts.discard(k)
                parts[k]=o;origins[k]=f.relative_to(source_root).as_posix()
    if supplemental_conflicts:notes.add('Conflicting selected-resource JBeam IDs excluded (not replaced by arbitrary definitions): '+', '.join(sorted(supplemental_conflicts)[:60]))
    if errors:notes.add(f'{len(errors)} malformed JBeam file(s) omitted')
    if duplicates:notes.add(f'{duplicates} duplicate part definition(s); selected vehicle/non-copy files take precedence')
    if key is not None:
        if len(_PARTS_CACHE)>=2:_PARTS_CACHE.clear()
        _PARTS_CACHE[key]=(parts,origins,errors,set(notes)-before)
    return parts,origins,errors
def slots(o):
    for table in ('slots2','slots'):
        rows=o.get(table,[])
        if not isinstance(rows,list) or not rows:continue
        head=rows[0]
        if not isinstance(head,list):continue
        fields={str(n):i for i,n in enumerate(head)}
        ix=fields.get('name',fields.get('type',fields.get('slotType',0)))
        default=fields.get('default',1 if table=='slots' else 3)
        for row in rows[1:]:
            if isinstance(row,list) and len(row)>max(ix,default) and isinstance(row[ix],str):
                yield row[ix],row[default] if isinstance(row[default],str) else ''
def resolve_parts(parts,config,vdir,notes):
    explicit=config.get('parts',{})
    if not isinstance(explicit,dict):raise AutoPortError('Only static format 2-style part mapping is supported')
    require(len(explicit)<=5000,'Too many PC selections')
    flat={str(k):x for k,x in explicit.items() if isinstance(x,str)}
    if len(flat)!=len(explicit):notes.add('Nested/virtual part config fields omitted')
    main=config.get('mainPartName')
    if not main:
        possible=[k for k,o in parts.items() if o.get('slotType')=='main']
        match=next((x for x in possible if x.casefold()==vdir.name.casefold()),None)
        main=match or (possible[0] if len(possible)==1 else None)
    if main and main not in parts:notes.add('Selected main part missing; using available explicit parts')
    selected={};missing=set();visiting=set();used_slots=set()
    def visit(name,depth=0):
        if not name or not isinstance(name,str):return
        if name in visiting:notes.add('Cyclic JBeam slot reference skipped');return
        if name in selected:return
        require(depth<=64 and len(selected)<2048,'Part recursion limit')
        o=parts.get(name)
        if o is None:missing.add(name);return
        selected[name]=o;visiting.add(name)
        for slot,default in slots(o):
            used_slots.add(slot)
            # Explicit empty value deliberately disables this part.
            value=flat[slot] if slot in flat else default
            visit(value,depth+1)
        visiting.remove(name)
    if main:visit(main)
    # Some modern slot configs have path-based keys not found in the
    # conventional slot table. Honor explicit nonempty references as data.
    for slot,name in flat.items():
        if slot not in used_slots and name:visit(name)
    if missing:notes.add(f'{len(missing)} selected/default parts unavailable (often game/common dependencies)')
    if not selected:notes.add('No static JBeam part selection; geometry/rig fallback only')
    return selected,sorted(missing),main
def flex_owners(selected,notes,preserve_static_hub_parts=False):
    from autoport_flex_transform import is_nonrotating_hub_mesh,flex_mounts
    mounts,_=flex_mounts(selected) if preserve_static_hub_parts else ({},{})
    owners={};wheel_names=collections.defaultdict(list);duplicates=0
    for key,o in selected.items():
        rows=o.get('flexbodies',[])
        if not isinstance(rows,list):continue
        for row in rows:
            if not isinstance(row,list) or len(row)<2 or not isinstance(row[0],str):continue
            if row[0].lower() in ('mesh','meshname'):continue
            name=row[0]
            if name in owners:duplicates+=1
            owners.setdefault(name,key)
            groups=row[1] if isinstance(row[1],list) else [row[1]]
            # A static nonrotating hub/caliper template with an explicit mount
            # is body-bound and positioned from JBeam, not spun as a rim.
            if preserve_static_hub_parts and name in mounts and is_nonrotating_hub_mesh(name):continue
            # JBeam wheel/hub group is authoritative even for brake discs,
            # hubs or other meshes named without the word "wheel".
            # Otherwise local-at-origin wheel templates become body geometry.
            for group in groups:
                if not isinstance(group,str):continue
                m=re.search(r'(?:wheelhub|wheel|tire|tyre)_([FR][LR])(?:[12])?(?:$|[_\.])',group,re.I)
                if m and name not in wheel_names[m.group(1).upper()]:wheel_names[m.group(1).upper()].append(name)
    if duplicates:notes.add(f'{duplicates} repeated flexbody mesh reference(s) deduplicated; repeated wheel instances represented by WHEL')
    return owners,dict(wheel_names)
def bounds(meshes):
    need=bool(meshes);require(need,'No selected body mesh geometry')
    lo=np.minimum.reduce([m.P.min(0) for m in meshes]);hi=np.maximum.reduce([m.P.max(0) for m in meshes])
    require(np.isfinite(lo).all() and np.isfinite(hi).all(),'Nonfinite mesh bounds')
    return lo,hi
def wheel_aux_mesh(name):
    t=name.casefold()
    return any(s in t for s in ('halfshaft','driveshaft','shaft','axle','brake','disc','hub','caliper','knuckle','upright','dust','bearing','controlarm','suspension','spring','strut'))

def reclassify_full_axle_meshes(meshes,wgroups,source_hubs,notes):
    """Some source halfshaft/hub objects reference both wheel groups but
    span a complete axle in rest/world coordinates. They are NOT local
    rotating wheel templates; retain them on the body, positions untouched."""
    byname=collections.defaultdict(list)
    for m in meshes:
        if m.wheel:byname[m.name].append(m)
    moved=set()
    for name,blocks in byname.items():
        if not wheel_aux_mesh(name):continue
        lo,hi=bounds(blocks);center=(lo+hi)*.5
        for axle in ('F','R'):
            left=source_hubs.get(axle+'L');right=source_hubs.get(axle+'R')
            if not left or not right:continue
            l=np.asarray(left['center']);r=np.asarray(right['center']);p=(l+r)*.5
            if (l[0]<-.2 and r[0]>.2 and lo[0]<l[0]*.5 and hi[0]>r[0]*.5
                and hi[0]-lo[0]>=.65*(r[0]-l[0]) and abs(center[2]-p[2])<.40
                and abs(center[1]-p[1])<.45 and hi[2]-lo[2]<1.4):
                for m in blocks:m.wheel=False
                moved.add(name);notes.add('Actual full axle mechanical mesh retained on chassis, not duplicated/rotated as wheel: '+name);break
    return {s:[n for n in names if n not in moved] for s,names in wgroups.items()}

def procedural_tire_mesh(rim_fraction):
    """Missing tire only: use selected nominal dimensions, keep the source rim."""
    from autoport_geometry import normals
    radius=float(np.clip(rim_fraction,.42,.94))
    profile=[(-.44,radius*.98),(-.50,max(radius+.025,.86)),(-.45,.965),(-.34,1.),(.34,1.),(.45,.965),(.50,max(radius+.025,.86)),(.44,radius*.98)]
    P=[];I=[];segments=48
    for px,rr in profile:
        for j in range(segments):
            a=2*math.pi*j/segments;P.append((px,rr*math.cos(a),rr*math.sin(a)))
    for i in range(len(profile)):
        for j in range(segments):
            a=i*segments+j;b=i*segments+(j+1)%segments;c=((i+1)%len(profile))*segments+j;d=((i+1)%len(profile))*segments+(j+1)%segments
            I.extend(((a,b,c),(b,d,c)))
    P=np.asarray(P,dtype='f4');I=np.asarray(I,dtype='u4');N=normals(P,I)
    C=np.tile(np.array([.095,.10,.105],'f4'),(len(P),1))
    return Mesh('missing_source_tire_procedural','wheel','neutral_rubber',P,N,C,I,True)

def make_wheels(meshes,wheel_groups,notes,source_hubs=None):
    names=collections.defaultdict(list);source_hubs=source_hubs or {}
    for m in meshes:
        if m.wheel:names[m.name].append(m)
    result=[];units={}
    for side,nn in sorted(wheel_groups.items()):
        blocks=[m for name in nn for m in names.get(name,[])]
        if not blocks:continue
        tires=[m for m in blocks if any(x in m.name.lower() for x in ('tire','tyre','tread'))]
        procedural=not bool(tires);rim_radius=None
        if procedural:
            # Unknown stock tire dependency: preserve visible source rim.
            blocks=[m for m in blocks if not any(k in m.name.lower() for k in ('brake','disc','hub','caliper','axle','dust','knuckle','upright'))]
            if not blocks:continue
        prefer=tires or blocks
        lo,hi=bounds(prefer);c=(lo+hi)*.5
        width=float(hi[0]-lo[0]);radius=float(max(hi[1]-lo[1],hi[2]-lo[2])*.5)
        if not(.03<=width<=1.5 and .10<=radius<=1.5):continue
        if procedural:
            nominal=source_hubs.get(side,{})
            nr,nw=nominal.get('radius'),nominal.get('width')
            if nr is None or nw is None or not (.45<=radius/nr<=.96 and width/nw<=1.3):continue
            rim_radius=radius;radius=float(nr);width=float(nw)
        assembled=abs(c[0])>.24 and c[1]>.10 and abs(c[2])>.25
        units[side]=(blocks,c,width,radius,assembled,procedural,rim_radius)
        hub=source_hubs.get(side)
        if assembled and (hub is None or np.linalg.norm(c-np.asarray(hub['center']))<.45):
            result.append({'center':c.tolist(),'radius':radius,'width':width,'side':side[1],'axle':side[0],'side_axle':side})
        elif assembled:notes.add(f'{side}: ignored wheel editor-display center; literal JBeam hub used')
    if not units:
        if names:notes.add('Selected source wheel geometry/tire dimensions incomplete or invalid; full procedural wheel fallback')
        return None,result,None
    selected=next((x for x in ('FR','FL','RR','RL') if x in units),next(iter(units)))
    blocks,c,width,radius,assembled,procedural,rim_radius=units[selected]
    merged=[];kept_names=[];grouped=collections.defaultdict(list)
    for m in blocks:grouped[m.name].append(m)
    for name,rows in grouped.items():
        candidate=[];valid=True
        for m in rows:
            P=(m.P-c).astype('f4');N=m.N.copy();I=m.I.copy()
            if not assembled:
                P[:,[0,2]]*=-1;N[:,[0,2]]*=-1
            elif c[0]<0:
                P[:,0]*=-1;N[:,0]*=-1;I=I[:,[0,2,1]]
            P[:,0]/=width;P[:,1:]/=radius
            N[:,0]*=width;N[:,1:]*=radius;N=unit_norm(N)
            if np.max(np.abs(P))>1.3:valid=False;break
            candidate.append(Mesh(m.name,m.part,m.material,P,N,m.C,I,True))
        if not valid:
            if wheel_aux_mesh(name) and not any(k in name.casefold() for k in ('tire','tyre','tread')):
                notes.add('Incompatible auxiliary wheel mechanical template omitted from local spinning mesh: '+name);continue
            notes.add('Primary source rim/tire local shape outside WHEL normalized limits');return None,result,None
        merged.extend(candidate);kept_names.append(name)
    if not merged or not any(not wheel_aux_mesh(n) and not any(k in n.casefold() for k in ('tire','tyre','tread')) for n in kept_names):
        notes.add('No verified source rim in coherent local wheel mesh; full procedural fallback');return None,result,None
    if not procedural and not any(any(k in n.casefold() for k in ('tire','tyre','tread')) for n in kept_names):
        notes.add('No verified source tire in coherent local wheel mesh; full procedural fallback');return None,result,None
    if procedural:
        merged.append(procedural_tire_mesh(rim_radius/radius))
        notes.add('Source rim retained; stock tire mesh unavailable, created neutral procedural tire profile using selected JBeam/nominal tire radius and width')
    merged=simplify_meshes(merged,7000,ROOT/'tools/bmw_simplify.cjs',notes)
    V=[];I=[];offset=0
    for m in merged:
        V.append(np.column_stack((m.P,m.N,m.C)));I.append(m.I.reshape(-1)+offset);offset+=len(m.P)
    v=np.ascontiguousarray(np.vstack(V),dtype='<f4');i=np.ascontiguousarray(np.concatenate(I),dtype='<u4')
    require(len(v)<=60000 and len(i)<=500000 and len(i)%3==0,'Wheel render budget exceeded')
    raw=struct.pack('<4sIII',b'WHEL',1,len(v),len(i))+v.tobytes()+i.tobytes()
    notes.add('One source wheel mesh reused with mirroring/physical per-axle dimensions; staggered wheel visual variants not individually preserved')
    return raw,result,{'source_side':selected,'source_meshes':sorted(kept_names),'vertices':len(v),'triangles':len(i)//3,'source_width':width,'source_radius':radius,'assembled_center_available':assembled,'procedural_tire':procedural,'original_rim_radius':rim_radius}

def bind_authored_door_glass(selected,rig,visible_meshes,notes):
    """Use only an exact literal flexbody group shared with ONE verified door.
    Called after mechanical rig construction; no nodes/beams/masses change.
    Existing SCAR v1 stores the corrected four-node visual weights normally.
    """
    from autoport_profile import table
    from autoport_rig import panel_kind
    import collections
    visible=set(visible_meshes);rows=collections.defaultdict(list)
    mesh_groups=rig.get('mesh_groups',{});part_groups=rig.get('part_groups',{});nodes=rig.get('nodes',[])
    for part,obj in selected.items():
        for row in table(obj.get('flexbodies')):
            name=row.get('mesh')
            if isinstance(name,str):rows[name].append(row)
    def literal_group(row):
        group=row.get('[group]:',row.get('[group]'))
        if isinstance(group,list) and group and all(isinstance(s,str) and s and not s.startswith('$') for s in group):
            return frozenset(group)
        return None
    # Confirm actual mechanical part connectivity, not just a label.
    parent=list(range(len(nodes)))
    def find(i):
        while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for beam in rig.get('beams',[]):
        a,b=int(beam['a']),int(beam['b'])
        if nodes[a].get('zone')==4 and nodes[b].get('zone')==4:parent[find(a)]=find(b)
    components=collections.defaultdict(set)
    for i,node in enumerate(nodes):
        if node.get('zone')==4:components[find(i)].add(i)
    def mechanical_group(key):
        ids=part_groups.get(key,[])
        if len(ids)<3 or len(set(ids))!=len(ids) or not all(isinstance(x,int) and 0<=x<len(nodes) and nodes[x].get('zone')==4 for x in ids):return False
        return set(ids)==components.get(find(ids[0]),set())
    door_by_group=collections.defaultdict(set)
    for name in sorted(visible):
        key=mesh_groups.get(name)
        if panel_kind(name)!='door' or not mechanical_group(key):continue
        groups={literal_group(row) for row in rows.get(name,[])}
        if len(groups)==1 and None not in groups:door_by_group[next(iter(groups))].add(key)
    verified=[];unresolved=[]
    excludes=('windscreen','windshield','roof','sunroof','backlight','backglass','mirror','switch','knob','button','regulator','channel','gasket','trim','motor','seal','frame','rubber','liner','handle','hinge','latch','vent','lightglass')
    for name in sorted(visible):
        rs=rows.get(name,[]);label=name.casefold()
        groups={literal_group(row) for row in rs};authored_labels=[x.casefold() for g in groups if g is not None for x in g]
        glass=any(word in label for word in ('glass','window','glazing')) or any('glass' in str(row.get('deformMaterialBase','')).casefold() for row in rs)
        door='door' in label or any('door' in a for a in authored_labels)
        if not (glass and door) or any(x in label for x in excludes):continue
        possible=door_by_group.get(next(iter(groups)),set()) if len(groups)==1 and None not in groups else set()
        if len(possible)!=1:
            # Never use nearest body/paint as evidence. Existing ordinary
            # binding is retained for compatibility; strict exporter rejects.
            unresolved.append({'mesh':name,'reason':'No unique literal flexbody group matching a mechanical door','candidate_groups':sorted(possible)})
            continue
        key=next(iter(possible));mesh_groups[name]=key
        verified.append({'mesh':name,'door_mechanical_group':key,'authored_groups':sorted(next(iter(groups))),'node_ids':list(part_groups[key])})
    if verified:notes.add(f'{len(verified)} door glass meshes bound only to source-proven matching door nodes')
    if unresolved:notes.add(f'{len(unresolved)} door glass meshes lack unique authored local door binding')
    report=rig.setdefault('autoport_report',{});report['door_glass_bindings']=verified;report['door_glass_unresolved']=unresolved
    return verified,unresolved

def skin(meshes,rig):
    pnodes=np.asarray([n['pos'] for n in rig['nodes']],dtype='f4');zones=np.asarray([n['zone'] for n in rig['nodes']])
    anchor={int(w['anchor']) for w in rig['wheels']}
    base=np.array([i for i,z in enumerate(zones) if z!=4 and i not in anchor],dtype='i4')
    require(len(base)>0,'No body skin nodes')
    cell=base[zones[base]==0];side=base[zones[base]==3]
    front=base[np.isin(zones[base],[0,1,3])];rear=base[np.isin(zones[base],[0,2,3])]
    pick=[cell if len(cell) else base,front if len(front) else base,rear if len(rear) else base,base[np.isin(zones[base],[0,3])] if len(side) else base]
    lo=float(pnodes[cell,2].min()) if len(cell) else float(pnodes[:,2].min());hi=float(pnodes[cell,2].max()) if len(cell) else float(pnodes[:,2].max())
    groups=rig.get('part_groups',{});mapping=rig.get('mesh_groups',{});keys={}
    for group,ids in sorted(groups.items()):
        ids=np.asarray(ids,dtype='i4')
        if len(ids) and np.all(ids>=0) and np.all(ids<len(pnodes)):keys[group]=len(pick);pick.append(ids)
    V=[];norm=[];col=[];codes=[];indices=[];offset=0
    for m in meshes:
        own=mapping.get(m.name) # explicit mechanical mesh ownership only; unknown stays on structural shell
        g=keys.get(own)
        if g is not None:domain=np.full(len(m.P),g,dtype='i4')
        else:
            domain=np.where(m.P[:,2]<lo+.08,1,np.where(m.P[:,2]>hi-.08,2,0)).astype('i4')
            if any(k in m.name.lower() for k in ('roof','windscreen','windshield','cabin','dash','interior','backglass')):domain.fill(0)
            elif any(k in m.name.lower() for k in ('side','sill','fender')):domain[(domain==0)&(np.abs(m.P[:,0])>.35)]=3
        V.append(m.P);norm.append(m.N);col.append(m.C);codes.append(domain);indices.append(m.I+offset);offset+=len(m.P)
    P=np.vstack(V);N=np.vstack(norm);C=np.vstack(col);D=np.concatenate(codes);I=np.vstack(indices)
    key=np.column_stack((P.round(5),N.round(3),C.round(3),D))
    _,keep,remap=np.unique(key,axis=0,return_index=True,return_inverse=True)
    P=P[keep];N=N[keep];C=C[keep];D=D[keep];I=remap[I]
    I=I[(I[:,0]!=I[:,1])&(I[:,1]!=I[:,2])&(I[:,2]!=I[:,0])]
    require(len(P)<=120000 and len(I)<=200000,f'Mobile mesh limit: actual {len(P)} vertices / {len(I)} triangles, caps 120k / 200k')
    ids=np.zeros((len(P),4),dtype='i4');weights=np.zeros((len(P),4),dtype='f4')
    for domain in np.unique(D):
        nodes=pick[int(domain)];Q=pnodes[nodes];a=np.flatnonzero(D==domain);k=min(4,len(nodes))
        require(k>0,'Missing physical skin group')
        for q in range(0,len(a),512):
            j=a[q:q+512];d=((P[j,None,:]-Q[None,:,:])**2).sum(-1)
            near=np.argpartition(d,k-1,axis=1)[:,:k]
            dd=np.take_along_axis(d,near,axis=1);order=np.argsort(dd,axis=1);near=np.take_along_axis(near,order,axis=1);dd=np.take_along_axis(dd,order,axis=1)
            w=1/np.maximum(dd,1e-4)**(1.0 if domain==0 else 1.25);w/=w.sum(1,keepdims=True)
            selected=nodes[near]
            ids[j,:k]=selected;weights[j,:k]=w
            if k<4:ids[j,k:]=selected[:,:1]
    require(np.isfinite(weights).all(),'bad skin weights')
    return [(tuple(map(float,p)),tuple(map(float,n)),tuple(map(float,c)),tuple(map(int,a)),tuple(map(float,b))) for p,n,c,a,b in zip(P,N,C,ids,weights)],I.reshape(-1).astype('i8').tolist()

def label(info,vdir,config_name):
    s=' '.join(str(info.get(k,'')) for k in ('Brand','Name')).strip() or vdir.name
    if config_name!='default':s+=' / '+config_name
    s=unicodedata.normalize('NFC',s)
    s=' '.join(''.join(c for c in s if not unicodedata.category(c).startswith('C')).split())
    if not s:s='Vehicle'
    while len(s.encode('utf-8'))>96:s=s[:-1]
    return s
def validate_name(raw):
    require(0<len(raw)<=96,'SSPK NAME size')
    try:s=raw.decode('utf-8','strict')
    except UnicodeError as e:raise AutoPortError('Invalid UTF8 NAME') from e
    require(s.strip()==s and s and all(not unicodedata.category(c).startswith('C') for c in s),'NAME contains controls or invalid whitespace')
    return s
def validate_chunks(chunks):
    require(set(chunks)<=CHUNKS and {b'NAME',b'CARB'}<=set(chunks),'Unknown/missing SSPK chunks')
    validate_name(chunks[b'NAME']);car=chunks[b'CARB']
    require(len(car)>=28,'Truncated SCAR')
    magic,version,N,B,W,V,I=struct.unpack_from('<4s6I',car)
    require(magic==b'SCAR' and version==1 and 4<=N<=512 and B<=16384 and 2<=W<=12 and 0<V<=120000 and 3<=I<=600000 and I%3==0,'SCAR mobile count limits')
    require(len(car)==28+20*N+24*B+36*W+68*V+4*I,'SCAR payload size')
    if b'WHEL' in chunks:
        q=chunks[b'WHEL'];require(len(q)>=16,'Short WHEL')
        magic,version,V,I=struct.unpack_from('<4sIII',q)
        require(magic==b'WHEL' and version==1 and 0<V<=60000 and 3<=I<=500000 and I%3==0 and len(q)==16+36*V+4*I,'Invalid WHEL dimensions')
    if b'PWR1' in chunks:
        q=chunks[b'PWR1'];require(len(q)>=72,'Short PWR1');magic,version,flags,G,T=struct.unpack_from('<4s4I',q)
        base=72+8*G+8*T
        require(magic==b'PWR1' and version in (1,2) and 1<=G<=12 and 2<=T<=128 and flags<=127 and (len(q)==base if version==1 else len(q)==base+4+20*W),'Invalid PWR1')
        require(np.isfinite(np.frombuffer(q[20:base],dtype='<f4')).all(),'Nonfinite PWR1')
        if version==2:
            require(struct.unpack_from('<I',q,base)[0]==W,'Wheel setup count differs from CARB')
            for i in range(W):
                f,s,b,p,I=struct.unpack_from('<5f',q,base+4+20*i)
                require(.1<=f<=3 and .1<=s<=3 and (b==-1 or 0<=b<=25000) and (p==-1 or 0<=p<=25000) and 0<=I<=30,'Invalid PWR1 wheel setup')
    if b'AUDI' in chunks:
        q=chunks[b'AUDI'];require(16<=len(q)<=16*1024*1024,'Invalid AUDI size');magic,ver,sr,n=struct.unpack_from('<4sIII',q)
        require(magic==b'SAUD' and ver==1 and 16000<=sr<=96000 and 4<=n<=64,'Invalid AUDI header')
        off=16;layer=[0,0]
        for j in range(n):
            require(off+16<=len(q),'Truncated AUDI entry');rpm,source,kind,L=struct.unpack_from('<ffII',q,off);off+=16
            require(math.isfinite(rpm) and math.isfinite(source) and 300<=rpm<=15000 and 300<=source<=15000 and kind in (0,1) and sr//8<=L<=sr*12,'Invalid AUDI record')
            off+=2*L;require(off<=len(q),'AUDI record out of range');layer[kind]+=1
        require(off==len(q) and min(layer)>=2,'AUDI size or layers invalid')
def pack_sspk(chunks):
    validate_chunks(chunks)
    # Stable chunk ordering for deterministic local conversions.
    order=[k for k in (b'NAME',b'CARB',b'WHEL',b'PWR1',b'AUDI') if k in chunks]
    size=8+sum(12+len(chunks[k]) for k in order)
    require(size<=MAX_PACKAGE,'SSPK package exceeds 64 MiB')
    result=bytearray(struct.pack('<4sHH',b'SSPK',1,len(order)))
    for k in order:
        q=bytes(chunks[k]);result+=struct.pack('<4sII',k,len(q),zlib.crc32(q)&0xffffffff);result+=q
    return bytes(result)
def unpack_sspk(data):
    require(8<=len(data)<=MAX_PACKAGE,'SSPK size limit');magic,v,n=struct.unpack_from('<4sHH',data)
    require(magic==b'SSPK' and v==1 and 2<=n<=5,'SSPK header')
    p=8;c={}
    for _ in range(n):
        require(p+12<=len(data),'Truncated SSPK record')
        tag,L,C=struct.unpack_from('<4sII',data,p);p+=12
        require(tag in CHUNKS and tag not in c,'Unknown or duplicate SSPK chunk')
        require(0<L<=len(data)-p,'SSPK chunk bounds');q=bytes(data[p:p+L]);p+=L
        require(zlib.crc32(q)&0xffffffff==C,'SSPK CRC mismatch');c[tag]=q
    require(p==len(data),'SSPK unexpected suffix');validate_chunks(c);return c

def source_audio_bank(selected,source_root,files,notes):
    # Explicit opt-in local source WAV SFX only. No source event bank or script.
    names=[]
    for p,o in selected.items():
        if not isinstance(o.get('mainEngine'),dict):continue
        e=o.get('soundConfig',{});x=o.get('soundConfigExhaust',{})
        if isinstance(e,dict) and isinstance(x,dict) and isinstance(e.get('sampleName'),str) and isinstance(x.get('sampleName'),str):
            names=[e['sampleName'],x['sampleName']];break
    if not names:notes.add('Audio omitted: no explicit selected source engine/exhaust blend');return None,None
    from autoport_audio import build_audio
    try:return build_audio(source_root,files,names,load_relaxed)
    except (ValueError,OSError,KeyError,TypeError,struct.error,wave.Error) as e:
        notes.add('Audio omitted: '+str(e));return None,None
def convert(source,*,vehicle=None,config=None,triangle_budget=70000,include_audio=False,mass_regularization=.5):
    """Return (SSPK bytes, JSON-serializable provenance and warning report).
    The input is a local path. For ZIP, safe ephemeral staging is deleted before return.
    """
    require(isinstance(triangle_budget,int) and 5000<=triangle_budget<=150000,'Triangle budget 5000..150000 required')
    require(isinstance(mass_regularization,(float,int)) and not isinstance(mass_regularization,bool) and math.isfinite(mass_regularization) and 0<=mass_regularization<=1,'Mass regularization must be finite 0..1')
    mass_regularization=float(mass_regularization)
    source=pathlib.Path(source);notes=set()
    with input_tree(source) as (root,files,input_report):
        source_root,vdir=find_vehicle(root,files,vehicle)
        info,cfg,pc=select_config(vdir,files,config,notes)
        parts,origins,errors=get_parts(source_root,vdir,files,notes)
        selected,missing,main=resolve_parts(parts,cfg,vdir,notes)
        # Each variant owns an isolated selected static JBeam graph; unrelated
        # parsed source parts remain immutable and reusable between presets.
        import copy
        selected=copy.deepcopy(selected)
        # Runtime reduction currently models four independent supports. Count
        # actual explicit selected JBeam hub node pairs, not names: a dual
        # tire sharing a hub is not an extra axle; a 6x6 with RRL/RRR is.
        from autoport_profile import table
        hubs=collections.defaultdict(set)
        for obj in selected.values():
            for kind in ('pressureWheels','wheels','hubWheels'):
                for row in table(obj.get(kind)):
                    n=row.get('name');a=row.get('node1:',row.get('node1'));b=row.get('node2:',row.get('node2'))
                    if all(isinstance(x,str) and x for x in (n,a,b)) and a!=b:hubs[tuple(sorted((a,b)))].add(n)
        if len(hubs)>4:raise AutoPortError(f'Selected JBeam defines {len(hubs)} independent wheel hubs; current runtime supports 4 only (not converting a truck into a four-wheel copy)')
        if any(len(names)>1 for names in hubs.values()):notes.add('Selected dual/multiple tires share a physical hub; runtime reduces each to a single support with source-derived dimensions/inertia')
        # Source-root reference handling is deliberately scoped to chosen mod.
        # Authoritative vehicle/common always available; external stock vehicles
        # can supply meshes only for their exact selected named JBeam owner.
        selected_part_asset_dirs={k:supplemental_vehicle(source_root,source_root/v,vdir) for k,v in origins.items() if k in selected}
        selected_dirs={x for x in selected_part_asset_dirs.values() if x}
        local=[f for f in files if f.is_relative_to(vdir) or common_asset(source_root,f) or supplemental_vehicle(source_root,f,vdir) in selected_dirs]
        has_dae=any(f.suffix.casefold()=='.dae' for f in local)
        owners,wgroups=flex_owners(selected,notes,preserve_static_hub_parts=has_dae)
        from autoport_flex_transform import inactive_flex_names
        inactive={n:g for n,g in inactive_flex_names(parts,selected).items() if n in owners}
        if inactive:
            for n,g in inactive.items():
                owners.pop(n,None);notes.add('Excluded inactive optional flexbody '+n+': all bound groups belong only to unselected source parts '+', '.join(g))
            wgroups={s:[n for n in names if n not in inactive] for s,names in wgroups.items()}
            require(owners,'All named flexbodies reference inactive source groups; no valid selected geometry')
        wheel_names=set(n for q in wgroups.values() for n in q)
        from autoport_rig import read_source,literal_wheel_centers
        raw_hubs,_,source_vars=read_source(selected,cfg,1,np.zeros(3),'beamng',[])
        source_hubs=literal_wheel_centers(selected,cfg,raw_hubs,source_vars)
        from autoport_flex_transform import flex_reference_points,flex_mounts,is_nonrotating_hub_mesh
        flex_refs=flex_reference_points(selected,cfg,raw_hubs) if owners else {}
        mounts,mount_sides=flex_mounts(selected)
        for mesh,side in mount_sides.items():
            if mesh not in mounts or not is_nonrotating_hub_mesh(mesh) or side not in source_hubs:continue
            center=np.asarray(source_hubs[side]['center'])
            points=flex_refs.get(mesh,np.zeros((0,3),'f4'))
            near=points[np.linalg.norm(points-center,axis=1)<.75]
            if len(near)<2:
                p=np.asarray([q['pos'] for q in raw_hubs.values()])
                if len(p):near=p[np.linalg.norm(p-center,axis=1)<.45]
            if len(near)>=2:flex_refs[mesh]=near
        materials=sorted([f for f in local if f.name.lower().endswith('.materials.json')],key=lambda f:(f.is_relative_to(vdir),f.as_posix().lower()))
        pal=MaterialPalette(source_root,vdir,materials,cfg,info,load_relaxed)
        dae=sorted([f for f in local if f.suffix.lower() in ('.dae','.dts')],key=lambda f:(bool(supplemental_vehicle(source_root,f,vdir)),f.stem.casefold()!=vdir.name.casefold(),not f.is_relative_to(vdir),f.as_posix().casefold()))
        meshes=[];seen=set();geometry_report=[];fail=[]
        for f in dae:
            # If no flexbody map is present, only the primary standalone static
            # geometry is imported, not every unrelated option mesh file.
            if not owners and meshes:break
            folder=supplemental_vehicle(source_root,f,vdir)
            allowed=owners if not folder else {n:owner for n,owner in owners.items() if selected_part_asset_dirs.get(owner)==folder and n not in seen}
            if folder and not allowed:continue
            try:
                if f.suffix.lower()=='.dts':
                    from autoport_dts import read_dts
                    ms,gr=read_dts(f,allowed,pal,seen,notes,wheel_names)
                else:ms,gr=read_dae(f,allowed,pal,seen,notes,wheel_names,flex_references=flex_refs,explicit_mounts=mounts)
            except (GeometryError,ValueError,KeyError,IndexError,TypeError,ET.XMLSyntaxError,OSError) as exc:
                fail.append(f.name+': '+str(exc)[:180]);continue
            if ms:meshes.extend(ms);geometry_report.append(gr)
        if not meshes:
            fallback=sorted([f for f in local if f.suffix.lower() in ('.obj','.glb')],key=lambda f:(f.stem.casefold()!=vdir.name.casefold(),-data_size(f),f.name))
            if fallback:
                meshes=fallback_geometry(fallback[0],notes)
                if owners:notes.add('Selected named flexbody geometry unavailable in DAE; imported static body fallback')
            else:raise AutoPortError('No supported visible mesh found; checked DAE/DTS/OBJ/GLB. '+('; '.join(fail[:4]) if fail else ''))
        if fail:notes.add(f'{len(fail)} DAE/DTS file(s) could not be decoded')
        if owners:
            absent=sorted(set(owners)-seen)
            if absent:notes.add(f'{len(absent)} selected flexbody mesh names missing from local DAE/DTS (possibly common assets or props)')
        else:
            absent=[];notes.add('No named flexbody map: standalone geometry imported without stock part filtering')
        wgroups=reclassify_full_axle_meshes(meshes,wgroups,source_hubs,notes)
        wraw,wcenters,wreport=make_wheels(meshes,wgroups,notes,source_hubs)
        if wraw is None:notes.add('No complete local source rim+tire mesh; runtime procedural wheel')
        body=[m for m in meshes if not m.wheel]
        lo,hi=bounds(body);sz=hi-lo
        require(sz[0]>.25 and sz[1]>.20 and sz[2]>.5 and max(sz)<30,'Vehicle physical extent outside supported mobile range')
        offset=np.zeros(3,'f4')
        # Ground alignment must use the actual selected physical hub and
        # tire radius, not DAE's exploded/editor-displayed wheel geometry.
        fallback_wheel_radii={}
        visual_radius={w['side_axle']:w['radius'] for w in wcenters}
        if wreport and not wreport.get('procedural_tire'):
            for name in source_hubs:visual_radius.setdefault(name,wreport['source_radius'])
        heights=[w['center'][1] for w in source_hubs.values()]
        for name,w in source_hubs.items():
            if w['radius'] is not None:continue
            v=visual_radius.get(name)
            if v is not None and .15<=v<=1.2:fallback_wheel_radii[name]=float(v);notes.add(f'{name}: rolling radius estimated from locally supplied tire mesh')
            elif len(heights)==4 and min(heights)>=.15 and max(heights)<=.8 and np.ptp(heights)<=.06 and -.15<=lo[1]<=.50:
                fallback_wheel_radii[name]=float(w['center'][1]);notes.add(f'{name}: no numeric/nominal tire radius; approximate radius from literal hub height at source zero ground')
        credible={}
        for name,w in source_hubs.items():
            p=np.asarray(w['center'],dtype=float);r=w['radius'] or fallback_wheel_radii.get(name)
            if r is not None and lo[0]-.6<=p[0]<=hi[0]+.6 and lo[2]-.5<=p[2]<=hi[2]+.5:
                credible[name]=float(p[1]-r)
        if len(credible)>=3 and any(n[0]=='F' for n in credible) and any(n[0]=='R' for n in credible) and np.ptp(list(credible.values()))<=.35:
            ground=float(np.median(list(credible.values())))
            if abs(ground)>.025:offset[1]=-ground
            notes.add(f'Ground aligned from {len(credible)} literal source wheel hub/radius pairs (median {ground:+.3f}m)')
        elif wcenters:
            ground=min(w['center'][1]-w['radius'] for w in wcenters)
            if abs(ground)>.05:offset[1]=-ground
            notes.add('Incomplete/uneven literal source wheel height: inferred ground from assembled visual tire')
        elif lo[1]<-.25 or lo[1]>2:
            offset[1]=.20-lo[1];notes.add('Geometry appears off ground; global chassis translation inferred')
        if max(abs((lo+hi)[[0,2]]*.5))>10:
            offset[[0,2]]=-(lo+hi)[[0,2]]*.5
            notes.add('Geometry origin far from local car; center inferred')
        if np.any(offset):
            for m in body:m.P+=offset
            for w in wcenters:w['center']=(np.asarray(w['center'])+offset).tolist()
            lo+=offset;hi+=offset
        geometry_map=collections.defaultdict(list)
        for m in body:geometry_map[(m.name,m.part)].append(m.P)
        geometry={'meshes':[],'wheels':wcenters,'fallback_wheel_radii':fallback_wheel_radii,'offset':offset.tolist(),'bounds':[lo.tolist(),hi.tolist()],'scale':1.0,'vehicle':vdir.name}
        for (name,part),P in sorted(geometry_map.items()):
            positions=np.vstack(P)
            if len(positions)>24000:
                # deterministic uniform sample plus every extremal vertex
                ids=np.unique(np.r_[np.linspace(0,len(positions)-1,23994).astype('i8'),positions.argmin(0),positions.argmax(0)])
                positions=positions[ids]
            geometry['meshes'].append({'name':name,'part':part,'positions':positions})
        from autoport_rig import build_rig,pack_powertrain
        try:rig,pwr,warnings=build_rig(selected,cfg,geometry,source_axes='beamng',mass_regularization=mass_regularization)
        except ValueError as exc:
            if 'Unsupported vehicle dimensions' in str(exc):
                top=max(body,key=lambda m:float(m.P[:,1].max()));bottom=min(body,key=lambda m:float(m.P[:,1].min()))
                raise AutoPortError(str(exc)+f': actual body {sz[0]:.3f} x {sz[1]:.3f} x {sz[2]:.3f} m; top {top.name} y={float(top.P[:,1].max()):.3f}, bottom {bottom.name} y={float(bottom.P[:,1].min()):.3f}') from exc
            raise
        bind_authored_door_glass(selected,rig,(m.name for m in body),notes)
        notes.update(str(w) for w in warnings)
        require(4<=len(rig['nodes'])<=512 and len(rig['beams'])<=16384 and 2<=len(rig['wheels'])<=12,'Mobile rig capacity exceeded')
        raw_body=body;rawtri=sum(len(m.I) for m in raw_body)
        lod_quality=[]
        body=simplify_meshes(raw_body,triangle_budget,ROOT/'tools/bmw_simplify.cjs',notes,lod_quality)
        # A retry starts from untouched source topology, never cascades a
        # second simplifier over an already simplified exterior mesh. If
        # conservative quality cannot fit the mobile caps, reject the port.
        try:
            verts,inds=skin(body,rig)
        except AutoPortError as exc:
            if 'Mobile mesh limit' not in str(exc):raise
            retry_budget=max(5000,round(triangle_budget*.60))
            notes.add(f'Conservative LOD source retry at target {retry_budget}; mobile limits apply after skin welding')
            lod_quality=[]
            body=simplify_meshes(raw_body,retry_budget,ROOT/'tools/bmw_simplify.cjs',notes,lod_quality)
            try:verts,inds=skin(body,rig)

            except AutoPortError as second:
                if 'Mobile mesh limit' not in str(second):raise
                from autoport_lod import shading_preserving_relief
                hit=re.search(r'actual (\d+) vertices / (\d+) triangles',str(second))
                ratio=min(.78,112000/int(hit[1]),188000/int(hit[2]))*.86 if hit else .62
                notes.add('Ordinary source paint LOD over mobile limit; attempting normal/color-aware gated contractions: '+str(second))
                body=shading_preserving_relief(body,notes,lod_quality,ratio)
                try:verts,inds=skin(body,rig)
                except AutoPortError as third:
                    if 'Mobile mesh limit' not in str(third):raise
                    raise AutoPortError('Source-preserving normal-aware LOD exceeds mobile caps; further model-specific tuning needed: '+str(third)) from third
        if sum(len(m.I) for m in body)>triangle_budget*1.12:notes.add('Requested LOD target exceeded to preserve source material boundaries, shape and surface coverage')
        car=binary(rig,verts,inds)
        display=label(info,vdir,pc)
        chunks={b'NAME':display.encode('utf-8'),b'CARB':car}
        if wraw is not None:chunks[b'WHEL']=wraw
        if pwr and pwr.get('enabled',True):chunks[b'PWR1']=pack_powertrain(pwr)
        else:notes.add('No supported source powertrain curve/gears; runtime basic fallback')
        audio=None
        if include_audio:
            araw,audio=source_audio_bank(selected,source_root,files,notes)
            if araw:chunks[b'AUDI']=araw
        pack=pack_sspk(chunks);unpack_sspk(pack)
        report={'format':'SSPK v1','source':source.name,'vehicle':vdir.name,'config':pc,'display_name':display,
                'input':input_report,'selection':{'main':main,'selected_parts':list(selected),'missing_parts':missing,
                'selected_part_origins':{k:origins[k] for k in selected if k in origins},'missing_flex_meshes':absent,'inactive_flex_meshes':inactive,'jbeam_errors':errors,
                'selected_meshes':sorted(set(m.name for m in body))},
                'source_geometry':geometry_report,'geometry_failures':fail,'material':pal.report(),'body_bounds':geometry['bounds'],
                'global_offset':offset.tolist(),'mass_regularization':mass_regularization,'body':{'input_triangles':rawtri,'vertices':len(verts),'triangles':len(inds)//3,'target_triangles':triangle_budget},
                'lod_quality':lod_quality,'rig':{'nodes':len(rig['nodes']),'beams':len(rig['beams']),'wheels':len(rig['wheels']),
                'source_fit_metadata':rig.get('autoport_report',rig.get('qa',rig.get('provenance',{}))),'part_groups':{str(k):len(v) for k,v in rig.get('part_groups',{}).items()},
                'mass_kg':sum(float(n['mass']) for n in rig['nodes'])},
                'wheel_mesh':wreport,'geometry_wheel_centers':wcenters,'literal_source_hubs_before_offset':source_hubs,'powertrain':pwr,'audio':audio,'include_audio_requested':bool(include_audio),
                'chunks':{k.decode():{'bytes':len(v),'sha256':hashlib.sha256(v).hexdigest()} for k,v in chunks.items()},
                'bytes':len(pack),'sha256':hashlib.sha256(pack).hexdigest(),'warnings':sorted(notes),
                'limitations':['Only local static supported geometry and JBeam numeric data; not a BeamNG runtime or equivalent solver.',
                   'SCAR v1 baked colors, no PBR, transparency, dynamic decals, skeletal animation, game Lua/controller execution or missing base-game dependencies. Topology-aware LOD preserves visible source coverage; hidden technical details may use coarser normal and baked color seams.',
                   'Rigid-body/suspension and deformable node-beam reduction approximations; unsupported parts and fallback values are reported.']}
        # Validate that external callers can serialize reports without numpy types.
        report=json.loads(json.dumps(report,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v)))
        return pack,report
def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=pathlib.Path);ap.add_argument('--vehicle');ap.add_argument('--config')
    ap.add_argument('--out',type=pathlib.Path,required=True);ap.add_argument('--report',type=pathlib.Path)
    ap.add_argument('--triangle-budget',type=int,default=70000);ap.add_argument('--include-audio',action='store_true');ap.add_argument('--mass-regularization',type=float,default=.5)
    args=ap.parse_args(argv);target=args.out.resolve();src=args.source.resolve()
    require(target.suffix.lower()=='.sspk','Output must end in .sspk')
    require(not (src.is_dir() and target.is_relative_to(src)) and target!=src,'Output must not overwrite/enter source mod')
    report=(args.report or target.with_suffix('.json')).resolve()
    require(report!=target and report!=src and not(src.is_dir() and report.is_relative_to(src)),'Report must be outside source and package')
    require(not target.exists() and not report.exists(),'Refusing to overwrite an existing output or report; choose a fresh path')
    blob,result=convert(src,vehicle=args.vehicle,config=args.config,triangle_budget=args.triangle_budget,include_audio=args.include_audio,mass_regularization=args.mass_regularization)
    target.parent.mkdir(parents=True,exist_ok=True);report.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as f:f.write(blob)
    with report.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:result[k] for k in ('display_name','body','rig','chunks','bytes','sha256','warnings')},ensure_ascii=False,indent=2))
if __name__=='__main__':
    try:main()
    except (AutoPortError,GeometryError,ValueError,TypeError,KeyError,IndexError,struct.error,UnicodeError,OSError) as e:
        print('AutoPort rejected:',str(e),file=sys.stderr);raise SystemExit(2)






