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
CHUNKS={b'NAME',b'CARB',b'WHEL',b'PWR1',b'AUDI',b'LAMP',b'GLAS',b'SHDW',b'COLL'}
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
    if not info.filename.casefold().endswith('.dds') or info.file_size>64*1024*1024+128:return False
    try:
        with z.open(info) as f:h=f.read(148)
        if len(h)<128 or h[:4]!=b'DDS ' or struct.unpack_from('<I',h,4)[0]!=124:return False
        height,width=struct.unpack_from('<2I',h,12);mips=max(1,struct.unpack_from('<I',h,28)[0]);fourcc=h[84:88]
        if not (1<=width<=8192 and 1<=height<=8192 and width*height<=16*1024*1024 and mips<=1+int(math.log2(max(width,height)))):return False
        if struct.unpack_from('<I',h,112)[0]&0x0020fe00:return False # no cube/volume
        # Fixed-layout legacy BGRA8 single-surface images. Keep a 64 MiB pixel
        # budget, verify masks/flags/pitch and exact data extent, no decompression here.
        if fourcc==b'\x00'*4:
            flags, = struct.unpack_from('<I',h,8)
            pitch,depth,mipcount=struct.unpack_from('<3I',h,20)
            pix=struct.unpack_from('<8I',h,76); caps=struct.unpack_from('<5I',h,108)
            return (flags in (0x100f,0x2100f) and (not (flags & 0x20000) or mipcount==1) and
                    depth in (0,1) and mipcount in (0,1) and caps==(0x1000,0,0,0,0) and
                    pix==(32,0x41,0,32,0x00ff0000,0x0000ff00,0x000000ff,0xff000000) and
                    pitch==width*4 and info.file_size==128+pitch*height)
        # Do not raise the legacy limit for BC/DX10 formats.
        if info.file_size>64*1024*1024:return False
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
                if not isdir and (pathlib.PurePosixPath(bits[-1]).suffix.lower() in DATA_EXT or bits[-1].casefold()=='materials.cs'):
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
            if p.suffix.lower() in DATA_EXT or p.name.casefold()=='materials.cs':files.append(p)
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
    data=read()
    if i+1==len(tokens) and tokens[i]=='}' and p.suffix.lower()=='.jbeam' and isinstance(data,dict):
        if notes is not None:notes.add(f'{p.name}: ignored single redundant final brace after complete JBeam document; no fields discarded')
        i+=1
    require(i==len(tokens),'Trailing relaxed JBeam/JSON tokens')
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
def _literal_closure_signature(name,obj):
    """Only a named mechanical closure with its own literal flex group.

    This is not a general duplicate-node resolver. We use it solely to identify
    a stale, unreachable standard PC slot competing with one active closure.
    """
    from autoport_rig import panel_kind
    from autoport_profile import table
    info=obj.get('information',{})
    kind=panel_kind(name) or panel_kind(str(obj.get('slotType',''))) or (panel_kind(str(info.get('name',''))) if isinstance(info,dict) else None)
    if kind not in ('hood','trunk','door'):return None
    authored=set();rows=obj.get('flexbodies')
    if not isinstance(rows,list):return None
    for row in rows:
        if isinstance(row,list) and len(row)>=2 and isinstance(row[0],str) and row[0].casefold() not in ('mesh','meshname'):
            vals=row[1] if isinstance(row[1],list) else [row[1]]
            authored.update(x for x in vals if isinstance(x,str) and x)
    if not authored:return None
    positions={};bound=set()
    for row in table(obj.get('nodes',[])):
        id=row.get('id');xyz=[row.get(k) for k in ('posX','posY','posZ')];groups=row.get('group')
        hit=authored.intersection(x for x in (groups if isinstance(groups,list) else [groups]) if isinstance(x,str))
        if not hit or not isinstance(id,str) or not id or not all(type(v) in (float,int) and math.isfinite(v) for v in xyz):continue
        if id in positions:return None # ambiguous even within this part
        positions[id]=np.array(xyz,dtype=float);bound.update(hit)
    return (kind,positions,bound) if len(positions)>=4 else None

def _stale_closure_match(slot,name,parts,active):
    """Match one unreachable standard slot to one duplicate physical closure.

    Path-based aliases, unresolved dependencies and distinct nearby parts retain
    the old fallback. Both parts need authored groups, shared unique node IDs,
    near-identical literal rest positions and a non-collinear attachment area.
    """
    obj=parts.get(name)
    if not isinstance(obj,dict) or obj.get('slotType')!=slot or name in active:return None
    signature=_literal_closure_signature(name,obj)
    if signature is None:return None
    kind,nodes,groups=signature;matches=[]
    for owner,other in active.items():
        # Main-tree owners and their concrete slots only; no orphan-to-orphan inference.
        if not isinstance(other,dict) or other.get('slotType')==slot:continue
        other_signature=_literal_closure_signature(owner,other)
        if other_signature is None:continue
        other_kind,other_nodes,other_groups=other_signature
        if kind!=other_kind or groups.intersection(other_groups):continue
        shared=sorted(set(nodes).intersection(other_nodes))
        if len(shared)<4 or len(shared)<.8*min(len(nodes),len(other_nodes)):continue
        a=np.array([nodes[i] for i in shared]);b=np.array([other_nodes[i] for i in shared]);d=np.linalg.norm(a-b,axis=1)
        if float(np.max(d))>.12 or min(np.linalg.matrix_rank(a-a.mean(0),tol=.015),np.linalg.matrix_rank(b-b.mean(0),tol=.015))<2:continue
        matches.append((owner,len(shared),float(np.max(d))))
    return matches[0] if len(matches)==1 else None
def _inactive_sibling_closure_slots(parts,active,flat,used,matched):
    """After a proven stale duplicate closure, retire only exact standard
    slots exclusively declared by inactive same-slot body siblings/descendants.
    Missing/foreign/path-based/unknown-parent parts are never inferred inactive.
    """
    if not matched:return set()
    parents=collections.defaultdict(set);bytype=collections.defaultdict(set)
    for name,obj in parts.items():
        slot_type=obj.get('slotType')
        if isinstance(slot_type,str):bytype[slot_type].add(name)
        for slot,_ in slots(obj):parents[slot].add(name)
    def descendants(start):
        seen=set();todo=[start]
        while todo:
            name=todo.pop()
            if name in seen or name not in active:continue
            seen.add(name)
            if len(seen)>2048:return set()
            todo.extend(flat.get(s,d) for s,d in slots(active[name]))
        return seen
    inactive=set();closure_inactive=set()
    for orphan_slot,match in matched.items():
        owner=match[0];ps=parents.get(orphan_slot,set())
        if not ps or ps.intersection(active):continue
        for body,obj in active.items():
            st=obj.get('slotType')
            # Concrete primary body variant slot, not generic accessory/bodykit.
            if not isinstance(st,str) or not re.search(r'(?:^|[_-])body$',st,re.I):continue
            if len(bytype[st].intersection(active))!=1 or owner not in descendants(body):continue
            siblings=bytype[st]-active.keys()
            if ps<=siblings:
                inactive.update(siblings)
                closure_inactive.update(bytype.get(orphan_slot,set())-active.keys())
    if not inactive:return set()
    def unused(slot):return slot not in used and not bytype.get(slot,set()).intersection(active)
    # Direct stale body sibling slots (e.g. coupe rear glass) are safe to omit.
    # For child slots, only propagate through the actual conflicting closure
    # branch. Do not blanket-retire descendants of sibling bumpers or wheels.
    blocked={slot for slot,pp in parents.items() if unused(slot) and pp<=inactive}
    visited=set()
    while True:
        advance=False
        for slot,pp in parents.items():
            if slot in visited or not unused(slot) or not pp<=closure_inactive:continue
            visited.add(slot);blocked.add(slot);closure_inactive.update(bytype.get(slot,set()));advance=True
        if not advance:break
    return blocked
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
    # conventional slot table. Retain fallback unless a literal standard slot
    # is provably a stale duplicate of a closure reachable from the active main.
    active=dict(selected) if main in selected else {}
    matched={}
    for slot,name in flat.items():
        if active and slot not in used_slots and name:
            match=_stale_closure_match(slot,name,parts,active)
            if match:matched[slot]=match
    blocked=_inactive_sibling_closure_slots(parts,active,flat,set(used_slots),matched)
    for slot,name in flat.items():
        if slot not in used_slots and name:
            if slot in matched:
                owner,count,err=matched[slot]
                notes.add(f'Ignored unreachable stale closure slot {slot} ({name}); active {owner} owns {count} shared literal nodes within {err:.3f} m')
                continue
            if slot in blocked and name in parts and parts[name].get('slotType')==slot and name not in active:
                notes.add(f'Ignored unreachable stale sibling body slot {slot} ({name}); every known declaring parent belongs to inactive body variant')
                continue
            visit(name)
    if missing:notes.add(f'{len(missing)} selected/default parts unavailable (often game/common dependencies)')
    if not selected:notes.add('No static JBeam part selection; geometry/rig fallback only')
    return selected,sorted(missing),main
def flex_owners(selected,notes,preserve_static_hub_parts=False,group_roles=None):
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
                side=(group_roles or {}).get(group) or (m.group(1).upper() if m else None)
                if side and name not in wheel_names[side]:wheel_names[side].append(name)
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
    from autoport_wheel_frame import wheel_axis_view,identify_tire_names
    result=[];units={};axis_views={};tire_roles={}
    for side,nn in sorted(wheel_groups.items()):
        blocks=[m for name in nn for m in names.get(name,[])]
        if not blocks:continue
        tires=[m for m in blocks if any(x in m.name.lower() for x in ('tire','tyre','tread'))]
        if not tires:
            tire_names=identify_tire_names(blocks,source_hubs.get(side))
            tires=[m for m in blocks if m.name in tire_names]
            if tires:notes.add(side+': nonstandard tire geometry confirmed by authored radius, width and rotating groups')
        tire_roles[side]={m.name for m in tires}
        procedural=not bool(tires);rim_radius=None
        if procedural:
            # Unknown stock tire dependency: preserve visible source rim.
            blocks=[m for m in blocks if not any(k in m.name.lower() for k in ('brake','disc','hub','caliper','axle','dust','knuckle','upright'))]
            if not blocks:continue
        prefer=tires or blocks
        view=wheel_axis_view(prefer,source_hubs.get(side))
        if view is None:
            notes.add(side+': spinning mesh axis/dimensions ambiguous; not using it as a wheel template');continue
        axis,c,span=view;axis_views[side]=axis
        if not np.array_equal(axis,np.eye(3)):notes.add(side+': rotated source spinning template into measured wheel-axis coordinates')
        width=float(span[0]);radius=float(max(span[1:])*.5)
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
            A=axis_views[selected]
            if not np.array_equal(A,np.eye(3)):
                P=(P@A.T).astype('f4');N=(N@A.T).astype('f4')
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
    if not merged or not any(not wheel_aux_mesh(n) and n not in tire_roles[selected] for n in kept_names):
        notes.add('No verified source rim in coherent local wheel mesh; full procedural fallback');return None,result,None
    if not procedural and not any(n in tire_roles[selected] for n in kept_names):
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
    wheel_evidence={side:{'source_meshes':sorted({m.name for m in data[0]}),'source_radius':float(data[3]),'source_width':float(data[2]),'procedural_tire':bool(data[5])} for side,data in units.items()}
    return raw,result,{'source_side':selected,'source_meshes':sorted(kept_names),'vertices':len(v),'triangles':len(i)//3,'source_width':width,'source_radius':radius,'assembled_center_available':assembled,'procedural_tire':procedural,'original_rim_radius':rim_radius,'source_wheel_candidates':wheel_evidence,'runtime_visual_layout':'single WHEL mesh mirrored and resized per physical wheel; distinct axle rim silhouettes not preserved'}

def door_rest_props(selected,raw):
    # This is a conservative static conversion, not the mod's electric animation.
    # No script is executed and the exporter pose is never rotated/snapped to fit.
    from autoport_profile import table
    import re
    result={}
    for part,obj in selected.items():
        slot=obj.get('slotType','')
        if not isinstance(slot,str) or not re.search(r'door.*(?:glass|window)',slot,re.I):continue
        parents=[k for k,v in selected.items() if any(q.get('type')==slot for q in table(v.get('slots')))]
        if len(parents)!=1:continue
        for row in table(obj.get('props')):
            mesh=row.get('mesh','');refs=[row.get(x) for x in ('idRef:','idX:','idY:')]
            if not isinstance(mesh,str) or not re.search(r'door.*(?:glass|window)',mesh,re.I) or not all(isinstance(n,str) and n in raw and raw[n]['part'] in (part,parents[0]) for n in refs):continue
            if len(set(refs))!=3 or row.get('offset',0)!=0 or not isinstance(row.get('min'),(int,float)) or not isinstance(row.get('max'),(int,float)) or not row['min']<=0<=row['max']:continue
            if not isinstance(row.get('deformGroup'),str) or not re.search(r'(?:glass|window)',row['deformGroup'],re.I):continue
            if any(row.get(k) for k in ('baseTranslation','baseTranslationGlobal','baseRotationGlobal','baseRotationLocal','translationGlobal','translationUseMeters','nodeOffset')):continue
            if mesh not in result:result[mesh]=(part,parents[0],refs)
            else:result[mesh]=None
    return {k:v for k,v in result.items() if v}

def bind_rest_props(probes,meta,raw,rig,selected,offset,notes):
    from autoport_profile import table
    from autoport_rig import panel_kind
    out=[]
    for name in sorted(meta):
        part,parent,refs=meta[name]
        ms=[m for m in probes if m.name==name and m.part==part];q=np.asarray([raw[n]['pos'] for n in refs])
        if not ms:continue
        P=np.vstack([m.P[np.unique(m.I)] for m in ms])
        if len(P)>200000 or len(P)<6:continue
        # The source DAE is already positioned in the authored closed aperture.
        # Verify all 3 reference nodes on the same lateral plane, including
        # 2 independently spaced directions, before accepting that exact pose.
        basis=np.cross(q[1]-q[0],q[2]-q[0]); area=np.linalg.norm(basis)
        d=np.linalg.norm(P[:,None,:]-q[None,:,:],axis=2).min(0)
        if area<.035 or abs(basis[0])<.6*area or d.max()>.085 or np.min(np.abs(P[:,0]))<.20 or np.min(P[:,0])*np.max(P[:,0])<=0:continue
        keys={rig['mesh_groups'].get(r.get('mesh')) for r in table(selected[parent].get('flexbodies')) if isinstance(r.get('mesh'),str) and panel_kind(r['mesh'])=='door'}
        keys.discard(None)
        if len(keys)!=1:continue
        key=keys.pop();ids=rig.get('part_groups',{}).get(key,[])
        if len(ids)<3 or not all(rig['nodes'][i]['zone']==4 for i in ids):continue
        own=np.asarray([rig['nodes'][i]['pos'] for i in ids])
        if own[:,0].mean()*P[:,0].mean()<=0:continue
        for m in ms:m.P+=offset
        out+=ms;rig['mesh_groups'][name]=key
        rig['autoport_report'].setdefault('source_static_window_props',[]).append(dict(mesh=name,part=part,door=key,ref_nodes=refs,max_witness_residual_m=float(max(d)),node_ids=ids))
        notes.add('Selected window prop in original closed DAE pose, bound only to its verified parent door (electric animation unavailable): '+name)
    return out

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

def bind_detachable_accessories(selected,config,rig,meshes,notes):
    """Late visual-only ownership. Never change mechanical groups, collision, or vertices.
    Choose a unique real closure from selected slot ancestry / authored flexbody groups.
    Geometry may reject the wrong side, never establish ownership by proximity alone.
    """
    from autoport_profile import table
    from autoport_rig import panel_kind
    by_part=collections.defaultdict(set); by_group=collections.defaultdict(set)
    row_info=collections.defaultdict(set); parents=collections.defaultdict(set)
    # Visual weights are separate from physical break probes. A heat trace/marking on
    # a window follows the door but does not become an independently breaking pane.
    mapping=rig['mesh_groups']; visual={};groups=rig['part_groups'];nodes=rig['nodes']
    cfg=config.get('parts',{})
    known={m.name for m in meshes}
    domains={}; fixed_groups=set(); anchors=set()
    # Full connectivity of a zone-4 component is required, not a few co-located nodes.
    parent=list(range(len(nodes)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for b in rig['beams']:
        a,c=b['a'],b['b']
        if nodes[a]['zone']==nodes[c]['zone']==4:parent[find(a)]=find(c)
    sizes=collections.Counter(find(i) for i,n in enumerate(nodes) if n['zone']==4)
    for k,obj in selected.items():
        for slot,default in slots(obj):
            child=cfg.get(slot,default)
            if isinstance(child,str) and child in selected and child!=k:parents[child].add(k)
        for row in table(obj.get('flexbodies')):
            name=row.get('mesh'); refs=row.get('[group]:',row.get('[group]'))
            if not isinstance(name,str):continue
            if isinstance(refs,str):refs=[refs]
            if not isinstance(refs,list) or not refs or not all(isinstance(s,str) and s and not s.startswith('$') for s in refs):continue
            refs=frozenset(refs);row_info[name].add((k,refs))
            if name not in known:continue
            mech=mapping.get(name);ids=groups.get(mech,[])
            kind=panel_kind(name) or (panel_kind(k) if name==k else None)
            if kind not in ('door','trunk','bumper'):
                # Literal shell/pillar groups should not be adopted by a closure.
                # Physical nodes on many unrelated fragments may share a generic label.
                if name==k and re.search(r'(?:^|[_-])(?:body|frame|chassis|unibody|shell|cabin)(?:$|[_-])',name,re.I):fixed_groups.update(refs)
                continue
            if len(ids)<3 or len(set(ids))!=len(ids) or any(nodes[i]['zone']!=4 or find(i)!=find(ids[0]) for i in ids) or sizes[find(ids[0])]!=len(ids):continue
            domains[mech]=kind;anchors.add(name)
            # If a shell-owned flexbody was classified by its mesh name alone, the
            # shell and its seats/suspension do not become descendants of that panel.
            if not mech.startswith('mesh:'):by_part[k].add(mech)
            for ref in refs:by_group[ref].add(mech)
    # Search all selected incoming paths. Multiple owners/cycles/unresolved branches
    # are not a proof; an independent sub-assembly with a closer owner stops the search.
    cache={}
    def nearest(k,trail):
        if k in cache:return cache[k]
        if k in trail or len(trail)>=64:return {None}
        if k in by_part:return by_part[k]
        if panel_kind(k) in ('hood','fender'):return {None}
        ps=parents.get(k);res=set()
        if not ps:return {None}
        for p in ps:res.update(nearest(p,trail|{k}))
        cache[k]=res;return res
    spans={}
    # Only small 1D bounds; avoid expanding all geometry for every mesh.
    for m in meshes:
        if m.name not in row_info:continue
        lo=float(m.P[:,0].min());hi=float(m.P[:,0].max())
        pre=spans.get(m.name,(lo,hi));spans[m.name]=(min(pre[0],lo),max(pre[1],hi))
    bound=[]
    for name in sorted(known):
        rows=row_info.get(name,set())
        if len(rows)!=1:continue
        k,refs=next(iter(rows));label=name.casefold()
        if name in anchors:continue
        if refs & fixed_groups:continue
        if any(s in label for s in ('hinge','latch','pillar','sill','subframe','chassis','jamb','aperture','quarterglass','quarter_glass','windshield','windscreen','sunroof','roofglass','interiormirror','intmirror')):continue
        ancestors=nearest(k,set()); literal=set().union(*(by_group.get(r,set()) for r in refs))
        # Prefixes are supporting evidence for broad authors (body-level flexbody
        # records); the category itself never supplies a left/right binding.
        clue=('door' if any(s in label for s in ('door','doorglass','doorhandle','windowframe','mirror')) else
              'bumper' if any(s in label for s in ('bumper','lip','foglamp','foglight','grille','grill')) else
              'trunk' if any(s in label for s in ('spoiler','decklid','trunk','tailgate')) else None)
        if literal and None not in ancestors:
            possible=literal & ancestors
        elif None not in ancestors:possible=ancestors
        elif ancestors=={None} and (clue or any(s in label for s in ('badge','lettering','emblem','trim','moulding','molding'))):possible=literal
        else:continue
        if clue:possible={g for g in possible if domains.get(g)==clue}
        if len(possible)!=1:continue
        g=next(iter(possible));kind=domains[g]
        if kind=='door':
            lo,hi=spans[name];sx=sum(nodes[i]['pos'][0] for i in groups[g])/len(groups[g])
            if abs(sx)<.05 or (sx>0 and lo<-.03) or (sx<0 and hi>.03):continue
        if mapping.get(name)==g:continue
        bound.append(dict(mesh=name,part=k,group=g,refs=sorted(refs),evidence='selected-slot' if None not in ancestors else 'literal-flexbody-group'))
        visual[name]=g
    rig['_accessory_visual_groups']=visual
    rig['autoport_report']['detachable_accessory_bindings']=bound
    if bound:notes.add(f'{len(bound)} visual accessories bound exclusively to source-proven detachable assembly nodes')
    return bound


def source_lamp_slot(mesh,allow_frames=False):
    # Exact original BMW domains have additional source-proof owner checks.
    name=mesh.name;part=mesh.part;mat=mesh.material
    known=('svg70_headlight_L','svg70_headlight_R','svg70_taillight_L','svg70_taillight_R')
    if name in known:
        if name!=part:return -1
        if name in known[:2] and (mat in ('lowbeam_g70','highbeam_g70') or allow_frames and mat in ('headlight_frame_1','headlight_frame_2')):return 0 if name.endswith('_L') else 1
        if name in known[2:] and mat=='svg70_brakelight_tail':return 2 if name.endswith('_L') else 3
        return -1
    # Generic mods: require BOTH an unambiguous emitted-light material
    # meaning and explicit side of an actual lamp mesh/part. No location or
    # color is used to infer missing semantics. Conflicting/unknown labels
    # remain unmarked; coordinates are checked separately only as a guard.
    def tokens(text):
        text=re.sub(r'([A-Z])([A-Z][a-z])',lambda m:m.group(1)+'_'+m.group(2),str(text));text=re.sub(r'([a-z0-9])([A-Z])',lambda m:m.group(1)+'_'+m.group(2),text)
        return re.findall(r'[a-z0-9]+',text.casefold())
    def compact(t):return ''.join(tokens(t))
    nm,pt,mt=map(compact,(name,part,mat));allnames=nm+'_'+pt+'_'+mt
    excluded=('fog','indicator','turn','signal','blinker','hazard','reverse','reversing','daytime','drl','parking','marker','third','3rd','chmsl','middle','center','centre')
    if any(x in allnames for x in excluded):return -1
    # Glass/housings/frames and chrome are not a light emitter even when
    # a parent name mentions headlight. Explicit emissive surfaces only.
    if any(x in mt for x in ('housing','frame','reflector','chrome','plastic','trim','glass','cover','black')):return -1
    front=any(x in mt for x in ('lowbeam','highbeam','headlightemissive','headlightemit','headlightlight','headlampemissive','headlampemit','headlamplight'))
    rear=any(x in mt for x in ('brakelight','brakelamp','stoplight','stoplamp'))
    if front==rear:return -1
    # A source component must also explicitly be the relevant lamp group.
    lamps=('headlight','headlamp','frontlight','frontlamp','lowbeam','highbeam') if front else ('taillight','taillamp','rearlight','rearlamp','brakelight','brakelamp','stoplight','stoplamp')
    if not any(x in nm or x in pt for x in lamps):return -1
    side=set();axle=set()
    for value in (name,part):
        tt=tokens(value);cp=''.join(tt)
        for t in tt:
            if t in ('l','left','fl','lf','rl','lr','frontleft','rearleft'):side.add(0)
            if t in ('r','right','fr','rf','rr','frontright','rearright'):side.add(1)
            if t in ('fl','lf','fr','rf','front','frontleft','frontright'):axle.add(0)
            if t in ('rl','lr','rr','rear','rearleft','rearright'):axle.add(1)
        if cp.endswith('left'):side.add(0)
        if cp.endswith('right'):side.add(1)
    if len(side)!=1 or (axle and axle!={0 if front else 1}):return -1
    return next(iter(side))+(0 if front else 2)

def authored_glowmap_domains(selected,palette,visible_meshes=None):
    """Only exact selected static source glowMap material associations.

    Lamps share vocabulary across many mods, but triggering functions cannot
    be guessed by names: reject an entire ambiguous material domain (brake +
    indicator/running, advanced Lua expressions, conflicting selected owners).
    Geometry side is determined only from existing source triangles later.
    No generated luminous points, no fabricated texture and no code evaluation.
    """
    front={'lowbeam','highbeam','lowhighbeam','lowbeam_filament','highbeam_filament','lowhighbeam_filament'}
    rear={'brake','brakelight','brakelights','brake_filament','brakelight_filament','brakelights_filament'}
    candidates=collections.defaultdict(list)
    for owner,obj in selected.items():
        g=obj.get('glowMap') if isinstance(obj,dict) else None
        if not isinstance(g,dict):continue
        for key,row in g.items():
            if not isinstance(key,str) or not key or not isinstance(row,dict):continue
            fn=row.get('simpleFunction');on=row.get('on');kind=None;triggers=[]
            if isinstance(fn,dict) and fn and all(isinstance(k,str) and type(v) in (int,float) and math.isfinite(v) and v>=0 for k,v in fn.items()) and any(v>0 for v in fn.values()) and not row.get('advancedFunction'):
                triggers=sorted(k.casefold() for k in fn)
                active=set(triggers)
                kind=0 if active<=front else 1 if active<=rear else None
            if not isinstance(on,str) or not on or on.casefold()==key.casefold():kind=None
            candidates[key.casefold()].append((key,owner,kind,str(on or ''),triggers))
    domains={};visible=collections.defaultdict(list)
    known=('svg70_headlight_L','svg70_headlight_R','svg70_taillight_L','svg70_taillight_R')
    for m in visible_meshes or []:
        if m.name not in known:visible[m.material.casefold()].append(m)
    for alias,rows in candidates.items():
        first=rows[0];same=all((x[0],x[2],x[3],x[4])==(first[0],first[2],first[3],first[4]) for x in rows)
        if not same or first[2] is None:domains[alias]=None;continue
        key,owner,kind,on,triggers=first
        source=palette._resolve(on)
        # The source control remains a literal claim even if its common 'on'
        # material is missing. Compatibility may retain the authored domain;
        # strict reports incomplete emission data. No external asset fetch.
        proof={'material':key,'owner':owner,'axle':kind,'on_material':on,'triggers':triggers,'on_material_available':source is not None}
        # Compute emission representability only for an actually retained
        # optical mesh. Do not fetch textures for dashboard/unused controls.
        if visible_meshes is not None and any(np.any(proven_glow_triangles(m,proof)>=0) for m in visible.get(alias,[])):
            allowed,metrics,reason=uniform_emission_proof(palette,source)
            proof.update(v1_allowed=allowed,emission_evidence=metrics,omission_reason=reason)
        domains[alias]=proof
    return domains


def uniform_emission_proof(palette,source):
    # LAMP v1 renders one uniform glow across a tagged source material.
    # Do NOT use it for nonuniform UV patterns (the old whole-frame bug).
    # A source-defined constant emitter or wholly bright source map can be
    # represented as a uniform approximation; otherwise require future UV atlas.
    if source is None:return False,[],'authored on material unavailable locally'
    from autoport_materials import _stages
    metrics=[];emitted=False
    def positive(v):
        if type(v) in (int,float):return math.isfinite(v) and v>0
        return isinstance(v,(list,tuple)) and any(positive(x) for x in v)
    def enabled(v):return v is True or (type(v) in (int,float) and v>0)
    for stage in _stages(source.mat):
        active=enabled(stage.get('emissive')) or enabled(stage.get('glow')) or positive(stage.get('emissiveFactor')) or positive(stage.get('emissiveIntensityNits')) or positive(stage.get('glowFactor'))
        if not active:continue
        emitted=True;em=stage.get('emissiveMap');refs=[]
        if isinstance(em,str) and em:refs.append((em,False))
        else:
            # Legacy emissive=true can light the base texture itself.
            for k in ('baseColorMap','diffuseMap','colorMap'):
                x=stage.get(k)
                if isinstance(x,str) and x:refs.append((x,False))
        opacity=stage.get('opacityMap')
        if isinstance(opacity,str) and opacity:refs.append((opacity,True))
        for ref,is_opacity in dict.fromkeys(refs):
            img=palette.texture(ref,source.file.parent)
            if img is None:return False,metrics,'authored emission/opacity texture unavailable locally'
            if is_opacity:
                # Explicit opacity maps can hide a large portion of a group.
                alpha=img[:,:,3];rgb=img[:,:,:3].max(2);values=alpha if np.ptp(alpha)>0 else rgb
            else:values=img[:,:,:3].max(2)
            observed={'map':ref,'opacity':is_opacity,'min':int(values.min()),'fraction_above_127':float(np.mean(values>=127))}
            metrics.append(observed)
            # Only nearly wholly bright maps have a valid uniform approximation;
            # dark or sparse pattern needs sparse UV + shared atlas, not v1.
            if observed['min']<50 or observed['fraction_above_127']<.995:return False,metrics,'nonuniform or sparse authored UV emissive/opacity map; requires source UV atlas'
    if not emitted:return False,metrics,'no resolved positive source emission stage'
    return True,metrics,None


def proven_glow_triangles(mesh,proof):
    """Source material controls front or rear; actual triangles supply sides.

    Additional component check rules out gauges, licence plates, running
    lights, trim and mixed signals, even with a headlight-coupled glowMap.
    The v1 uniform-material path intentionally excludes broad baked/housing/
    frame/glass domains whose actual emissive UV pattern is not represented.
    """
    out=np.full(len(mesh.I),-1,dtype=np.int8)
    if proof is None or proof.get('v1_allowed') is False:return out
    def compact(t):return ''.join(re.findall(r'[a-z0-9]+',str(t).casefold()))
    name=compact(mesh.name);part=compact(mesh.part);mat=compact(mesh.material)
    excluded=('fog','indicator','turnsignal','povorot','blinker','hazard','reverse','daytime','drl','parking','marker','gabarit','third','3rd','chmsl','middle','centre','center','gauge','dashboard','instrument','plate','interior','intsym','screen')
    if any(x in (name+'_'+part+'_'+mat) for x in excluded):return out
    if any(x in name or x in mat for x in ('housing','frame','reflector','chrome','plastic','trim','glass','cover','baked','bake')):return out
    front=proof['axle']==0
    lamp_names=('headlight','headlamp','frontlight','frontlamp','lowbeam','highbeam') if front else ('taillight','taillamp','rearlight','rearlamp','brakelight','brakelamp','stoplight','stoplamp')
    if not any(x in name or x in part for x in lamp_names):return out
    # Meshes with a shared left/right material can transfer each independently.
    # Use sign of all triangle corners, never a nearest 3D point or a color guess.
    tris=mesh.P[mesh.I];axis=-1 if front else 1
    at_end=np.all(tris[:,:,2]*axis>0,axis=1)
    out[at_end & np.all(tris[:,:,0]<0,axis=1)]=0 if front else 2
    out[at_end & np.all(tris[:,:,0]>0,axis=1)]=1 if front else 3
    return out


def verified_bmw_lamp_texture(selected,palette):
    # Only explicit authored low/high glowMap and both emitted texture stages.
    # A same-named unrelated material or missing source map is not inferred.
    expected=('headlight_frame_1','headlight_frame_2')
    glow=[obj.get('glowMap') for obj in selected.values() if isinstance(obj,dict) and isinstance(obj.get('glowMap'),dict)]
    images=[]
    for key in expected:
        entries=[g[key] for g in glow if key in g]
        if len(entries)!=1 or not isinstance(entries[0],dict):return None
        e=entries[0];tr=e.get('simpleFunction',{})
        if e.get('on')!=key+'_on' or not isinstance(tr,dict) or 'lowbeam' not in tr or 'highbeam' not in tr:return None
        mat,stages,base=palette._material(e['on'],[.58,.58,.58]);stage=stages[0];ref=stage.get('emissiveMap')
        if not ref or float(stage.get('emissiveIntensityNits') or 0)<=0:return None
        img=palette.texture(ref,base)
        if img is None or img.shape[:2]!=(1024,1024):return None
        s=img[:,:,:3].astype('f4').max(2)/255
        lin=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
        images.append(np.flipud(np.rint(lin*255).astype('u1')).copy())
    if not np.array_equal(images[0],images[1]) or not images[0].any():return None
    return images[0].tobytes()


def lamp_uv_for_lod(m,raw):
    # Actual source topology LOD retains positions. Resolve only exact original
    # source vertex positions; use the actual retained normal for seam splits.
    src=getattr(raw,'source_lamp_uv',None)
    if src is None or len(src)!=len(raw.P) or not np.isfinite(src).all() or np.min(src)<-1e-5 or np.max(src)>1.00001:return None
    by={}
    for i,p in enumerate(raw.P):by.setdefault(tuple(p),[]).append(i)
    uv=[]
    for p,n in zip(m.P,m.N):
        ix=by.get(tuple(p))
        if ix is None:return None
        ix=np.asarray(ix,dtype='i4');v=raw.N[ix]@n;can=ix[v>=float(v.max())-1e-5]
        if len(can)>1 and np.max(np.ptp(src[can],axis=0))>1e-4:return None
        uv.append(src[can[0]])
    return np.rint(np.clip(np.asarray(uv),0,1)*65535).astype('<u2')


def pack_lamp_metadata(car,groups,extra=None):
    require(len(groups)==4 and any(len(g) for g in groups),'LAMP requires actual source lens tags')
    q=bytearray(struct.pack('<II',2 if extra else 1,struct.unpack_from('<I',car,24)[0]//3)+hashlib.sha256(car).digest())
    for g in groups:q+=struct.pack('<I',len(g))+np.asarray(g,dtype='<u4').tobytes()
    if extra:
        uv,tex=extra['uv'],extra['texture'];q+=struct.pack('<I',len(uv))
        for row in uv:q+=struct.pack('<IHH',*row)
        x=np.frombuffer(tex,'u1');idx=np.r_[0,np.flatnonzero(x[1:]!=x[:-1])+1,len(x)];runs=[]
        for a,b in zip(idx[:-1],idx[1:]):
            n=int(b-a)
            while n>65535:runs.append((65535,int(x[a])));n-=65535
            if n:runs.append((n,int(x[a])))
        q+=struct.pack('<I',len(runs))
        for count,value in runs:q+=struct.pack('<HB',count,value)
    validate_lamp_metadata(car,q)
    return bytes(q)

def selected_thruster_parts(selected):
    # Only actual rows in active JBeam parts are evidence; a slot name, property
    # dictionary, or the two-column header is not a requested mechanics feature.
    found=[]
    for name,p in selected.items():
        rows=p.get('thrusters') if isinstance(p,dict) else None
        if not isinstance(rows,list):continue
        count=0
        for row in rows:
            if not isinstance(row,(list,tuple)) or len(row)<2:continue
            a,b=row[:2]
            if not all(isinstance(v,(str,int)) and not isinstance(v,bool) and str(v).strip() for v in (a,b)):continue
            if (str(a).strip().lower().rstrip(':'),str(b).strip().lower().rstrip(':'))==('id1','id2'):continue
            count+=1
        if count:found.append({'part':name,'rows':count})
    return found

def validate_lamp_metadata(car,q):
    require(len(q)>=56,'Short LAMP metadata');version,tri=struct.unpack_from('<II',q)
    require(version in (1,2) and tri==struct.unpack_from('<I',car,24)[0]//3 and bytes(q[8:40])==hashlib.sha256(car).digest(),'LAMP version, CARB triangle count or digest mismatch')
    off=40;seen=set();groups=[]
    for _ in range(4):
        require(off+4<=len(q),'Truncated LAMP list');n=struct.unpack_from('<I',q,off)[0];off+=4
        require(n<=tri-len(seen) and n<=(len(q)-off)//4,'LAMP count out of bounds')
        a=np.frombuffer(q,dtype='<u4',offset=off,count=n);off+=4*n
        require(np.all(a<tri) and np.all(a[1:]>a[:-1]),'LAMP ordinals must be sorted unique and in range')
        ids=set(map(int,a));require(not seen.intersection(ids),'LAMP ordinal reused across slots');seen.update(ids);groups.append(a)
    if version==2:
        require(off+8<=len(q),'LAMP v2 missing UV/texture')
        N,B,W,V,I=struct.unpack_from('<5I',car,8);n=struct.unpack_from('<I',q,off)[0];off+=4
        require(0<n<=V and n<=(len(q)-off-4)//8,'LAMP v2 UV count')
        uv=np.frombuffer(q,dtype='<u4',count=2*n,offset=off).reshape(-1,2)[:,0];off+=8*n
        require(np.all(uv<V) and np.all(uv[1:]>uv[:-1]),'LAMP v2 UV range/order')
        runs=struct.unpack_from('<I',q,off)[0];off+=4;require(0<runs<=(len(q)-off)//3 and off+3*runs==len(q),'LAMP v2 run count')
        total=0;nonzero=False
        for _ in range(runs):
            count,value=struct.unpack_from('<HB',q,off);off+=3;require(count>0,'LAMP v2 zero run');total+=count;nonzero|=value!=0
        require(total==1024*1024 and nonzero,'LAMP v2 texture length')
        ix=np.frombuffer(car,'<u4',count=I,offset=28+20*N+24*B+36*W+68*V).reshape(-1,3)
        marked=np.zeros(V,dtype=bool);marked[uv]=True;cnt=marked[ix].sum(1);m=np.flatnonzero(cnt>0)
        front=np.concatenate(groups[:2]);require(np.all(cnt[m]==3) and np.all(np.isin(m,front)) and np.array_equal(np.unique(ix[m]),uv),'LAMP v2 UV-to-lens domain mismatch')
    require(off==len(q) and bool(seen),'Empty or trailing LAMP metadata')

def skin(meshes,rig,lamp_out=None,lamp_extra=None,lamp_source=None,lamp_tex=None,glow_domains=None,glow_evidence=None,projected=None,want_uv=False,shadow_out=None,glass_out=None,glass_palette=None,glass_overrides=None):
    from autoport_optics import refine_rear
    if want_uv:meshes=refine_rear(meshes,projected)
    from autoport_geometry import closure_shell_clearance
    meshes=[closure_shell_clearance(m)[0] for m in meshes]
    pnodes=np.asarray([n['pos'] for n in rig['nodes']],dtype='f4');zones=np.asarray([n['zone'] for n in rig['nodes']])
    anchor={int(w['anchor']) for w in rig['wheels']}
    base=np.array([i for i,z in enumerate(zones) if z!=4 and i not in anchor],dtype='i4')
    require(len(base)>0,'No body skin nodes')
    cell=base[zones[base]==0];side=base[zones[base]==3]
    front=base[np.isin(zones[base],[0,1,3])];rear=base[np.isin(zones[base],[0,2,3])]
    pick=[cell if len(cell) else base,front if len(front) else base,rear if len(rear) else base,base[np.isin(zones[base],[0,3])] if len(side) else base]
    lo=float(pnodes[cell,2].min()) if len(cell) else float(pnodes[:,2].min());hi=float(pnodes[cell,2].max()) if len(cell) else float(pnodes[:,2].max())
    groups=rig.get('part_groups',{});mapping={**rig.get('mesh_groups',{}),**rig.get('_accessory_visual_groups',{})};keys={}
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
    valid_tri=(I[:,0]!=I[:,1])&(I[:,1]!=I[:,2])&(I[:,2]!=I[:,0])
    from autoport_viewer import source_groups
    rig["_viewer_groups"]=source_groups(meshes,valid_tri)
    I=I[valid_tri]
    if shadow_out is not None:
        from autoport_visual_policy import shadow_ordinals
        ordinals,report=shadow_ordinals(meshes,valid_tri,I)
        shadow_out.clear();shadow_out.update(ordinals=ordinals,report=report)
    if projected is not None and lamp_out is not None:
        from autoport_optics import slot_faces,attach
        blocks=[]
        for m in meshes:
            labels=slot_faces(m,projected,want_uv)
            if any(s is None for s in projected):
                key=m.material.casefold()
                fallback=proven_glow_triangles(m,glow_domains[key]) if key in (glow_domains or {}) else np.full(len(m.I),source_lamp_slot(m),dtype='i1')
                xyz=m.P[m.I]
                for i,s in enumerate(projected):
                    if s is None:
                        ok=(fallback==i)&np.all(xyz[:,:,0]*(1 if i&1 else -1)>0,1)&np.all(xyz[:,:,2]*(1 if i>=2 else -1)>0,1)
                        labels[ok]=i
            blocks.append(labels)
        labels=np.concatenate(blocks)[valid_tri]
        lamp_out[:]=[np.flatnonzero(labels==i).astype(int).tolist() for i in range(4)]
        if want_uv:
            PP,NN,CC,DD,II=attach(P,N,C,D,I,labels,projected,lamp_extra)
            if len(P)<=120000<len(PP):
                # Lamp metadata must never change physical geometry/LOD at
                # the mobile vertex cap. Keep v1 coverage on untouched CARB.
                lamp_extra.clear()
                partial=np.concatenate([slot_faces(m,projected,False) for m in meshes])[valid_tri]
                for i,s in enumerate(projected):
                    if s is not None:lamp_out[i]=np.flatnonzero(partial==i).astype(int).tolist()
            else:P,N,C,D,I=PP,NN,CC,DD,II
    elif lamp_out is not None:
        lamp_out[:]=[[],[],[],[]]
        uv_by_mesh={}
        if lamp_extra is not None:
            lamp_extra.clear()
        if lamp_extra is not None and lamp_source and lamp_tex:
            lookup={(m.name,m.material):m for m in lamp_source if getattr(m,'source_lamp_uv',None) is not None}
            for k,m in enumerate(meshes):
                raw=lookup.get((m.name,m.material))
                if raw is not None:
                    uv=lamp_uv_for_lod(m,raw)
                    if uv is not None:uv_by_mesh[k]=uv
            # Only include the frame materials when all actual frame blocks
            # have retained proof and their welded vertex domain is exclusive.
            frames=[k for k,m in enumerate(meshes) if source_lamp_slot(m,True)>=0 and source_lamp_slot(m)<0]
            if set(frames)!=set(uv_by_mesh):uv_by_mesh.clear()
            if uv_by_mesh:
                starts=np.cumsum([0]+[len(m.P) for m in meshes[:-1]])
                owner=np.zeros(len(remap),dtype=bool)
                U=np.zeros((len(remap),2),dtype='<u2')
                for k,uv in uv_by_mesh.items():owner[starts[k]:starts[k]+len(uv)]=True;U[starts[k]:starts[k]+len(uv)]=uv
                masked=np.unique(remap[owner]);unmasked=np.unique(remap[~owner])
                if np.intersect1d(masked,unmasked).size or np.any(~owner[keep[masked]]):uv_by_mesh.clear()
                else:
                    VU=U[keep[masked]]
                    # Reject any weld conflict in UV rather than introducing a wrong glow.
                    forward=np.zeros((len(P),2),dtype='<u2');forward[masked]=VU
                    if not np.array_equal(forward[remap[owner]],U[owner]):uv_by_mesh.clear()
                    else:lamp_extra.update(uv=np.column_stack((masked,VU)).astype(int).tolist(),texture=lamp_tex)
        # Keep the byte-identical tested BMW lens/UV mapping. For other
        # models, an existing explicit glowMap record has precedence over a
        # material-name heuristic, including its negative/ambiguous result.
        known=('svg70_headlight_L','svg70_headlight_R','svg70_taillight_L','svg70_taillight_R')
        blocks=[];records=[]
        for k,m in enumerate(meshes):
            tag=source_lamp_slot(m,k in uv_by_mesh);key=m.material.casefold()
            if m.name not in known and glow_domains is not None and key in glow_domains:
                proof=glow_domains[key];q=proven_glow_triangles(m,proof)
                count=[int(np.count_nonzero(q==i)) for i in range(4)]
                if sum(count):records.append({**proof,'mesh':m.name,'part':m.part,'triangles_before_weld_filter':count})
            else:q=np.full(len(m.I),tag,dtype=np.int8)
            blocks.append(q)
        if glow_evidence is not None:
            glow_evidence.clear();glow_evidence.extend(records)
        if any(np.any(q>=0) for q in blocks):
            # Actual raw triangle list concatenated in the same mesh order,
            # welded by remap, filtered by valid_tri; no guessed surface.
            labels=np.concatenate(blocks)[valid_tri]
            for k in range(4):
                ordinals=np.flatnonzero(labels==k)
                if len(ordinals):
                    # Confirm the existing source left/right/front/rear
                    # labels agree with engine coordinates; omit a malformed
                    # source label rather than guessing another slot.
                    xyz=P[I[ordinals]];sx=1 if k&1 else -1;sz=1 if k>=2 else -1
                    if np.all(xyz[:,:,0]*sx>0) and np.all(xyz[:,:,2]*sz>0):lamp_out[k]=ordinals.astype(int).tolist()
    if glass_out is not None:
        from autoport_glass import groups
        glass_out[:]=groups(meshes,rig,I,valid_tri,glass_palette,glass_overrides)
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
    if b'COLL' in chunks:
        from autoport_collision import validate as validate_collision
        validate_collision(car,chunks[b'COLL'])
    if b'GLAS' in chunks:
        from autoport_glass import validate as validate_glass
        validate_glass(car,chunks[b'GLAS'])
    if b'LAMP' in chunks:validate_lamp_metadata(car,chunks[b'LAMP'])
    if b'SHDW' in chunks:
        from autoport_visual_policy import validate_shadow_metadata
        validate_shadow_metadata(car,chunks[b'SHDW'])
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
    order=[k for k in (b'NAME',b'CARB',b'WHEL',b'PWR1',b'AUDI',b'LAMP',b'GLAS',b'SHDW',b'COLL') if k in chunks]
    size=8+sum(12+len(chunks[k]) for k in order)
    require(size<=MAX_PACKAGE,'SSPK package exceeds 64 MiB')
    result=bytearray(struct.pack('<4sHH',b'SSPK',1,len(order)))
    for k in order:
        q=bytes(chunks[k]);result+=struct.pack('<4sII',k,len(q),zlib.crc32(q)&0xffffffff);result+=q
    return bytes(result)
def unpack_sspk(data):
    require(8<=len(data)<=MAX_PACKAGE,'SSPK size limit');magic,v,n=struct.unpack_from('<4sHH',data)
    require(magic==b'SSPK' and v==1 and 2<=n<=len(CHUNKS),'SSPK header')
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
def explicit_config_mass(vdir,files,pc,notes):
    # Never infer a unit from model name, class, a bare number, or online data.
    candidates=[f for f in files if f.parent==vdir and f.name.casefold()==('info_'+pc+'.json').casefold()]
    if len(candidates)!=1:return None,None
    try:meta=load_relaxed(candidates[0])
    except (ValueError,TypeError,UnicodeError,OSError):return None,None
    if not isinstance(meta,dict):return None,None
    weights=[]
    keys=('Weight (kg)','weight_kg','mass_kg')
    for key in keys:
        if key in meta:weights.append(meta[key])
    unit=meta.get('WeightUnit',meta.get('weightUnit',meta.get('weight_unit','')))
    if isinstance(unit,str) and unit.strip().casefold()=='kg' and 'Weight' in meta:weights.append(meta['Weight'])
    if not weights:return None,None
    if any(type(x) not in (int,float) or not math.isfinite(x) or not 520<=x<=8500 for x in weights) or max(weights)-min(weights)>1e-4:
        notes.add('Explicit selected configuration mass metadata has invalid/conflicting kg values; source node estimate retained')
        return None,None
    return float(weights[0]),'exact selected '+candidates[0].name+' explicit kg metadata'


def convert(source,*,compat_prop_optics=False,compat_wheel_mesh=False,vehicle=None,config=None,triangle_budget=70000,include_audio=False,mass_regularization=.5,lamp_uv=False,reference_mass_kg=None,mass_calibration_delta=None,mass_reference_source=None,crush_profile="source",shadow_proxy=False,glass_zones=False,glass_overrides=None,viewer_edits=(),track_delta_m=0,clearance_delta_m=0,collision_044=False,hood_probes_048=False):
    """Return (SSPK bytes, JSON-serializable provenance and warning report).
    The input is a local path. For ZIP, safe ephemeral staging is deleted before return.
    """
    require(isinstance(triangle_budget,int) and 5000<=triangle_budget<=150000,'Triangle budget 5000..150000 required')
    require(isinstance(mass_regularization,(float,int)) and not isinstance(mass_regularization,bool) and math.isfinite(mass_regularization) and 0<=mass_regularization<=1,'Mass regularization must be finite 0..1')
    require(type(lamp_uv) is bool,'lamp_uv must be a boolean (opt-in for SteelSpring 0.4.1+)')
    require(type(collision_044) is bool and type(shadow_proxy) is bool and type(glass_zones) is bool,'Invalid GLAS/SHDW capability option')
    require(glass_overrides is None or isinstance(glass_overrides,dict),'Expected a glass override mapping')
    require(not glass_overrides or glass_zones,'Glass overrides require enabled GLAS')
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
        from autoport_rig import read_source,literal_wheel_centers
        from autoport_wheel_frame import bind_wheel_roles
        raw_hubs,raw_links,source_vars=read_source(selected,cfg,1,np.zeros(3),'beamng',[])
        group_roles=bind_wheel_roles(selected,raw_hubs,notes)
        owners,wgroups=flex_owners(selected,notes,preserve_static_hub_parts=has_dae,group_roles=group_roles)
        from autoport_flex_transform import inactive_flex_names
        inactive={n:g for n,g in inactive_flex_names(parts,selected).items() if n in owners}
        if inactive:
            for n,g in inactive.items():
                owners.pop(n,None);notes.add('Excluded inactive optional flexbody '+n+': all bound groups belong only to unselected source parts '+', '.join(g))
            wgroups={s:[n for n in names if n not in inactive] for s,names in wgroups.items()}
            require(owners,'All named flexbodies reference inactive source groups; no valid selected geometry')
        rest_props=door_rest_props(selected,raw_hubs) if glass_zones else {}
        rest_props={name:spec for name,spec in rest_props.items() if name not in owners}
        owners.update({name:spec[0] for name,spec in rest_props.items()})
        wheel_names=set(n for q in wgroups.values() for n in q)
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
        materials=sorted([f for f in local if f.name.lower().endswith('.materials.json') or f.name.casefold() in ('materials.json','materials.cs')],key=lambda f:(f.is_relative_to(vdir),f.as_posix().lower()))
        # Trim-specific named paints override the catalog preset, never the explicit PC colors.
        trim=next((f for f in files if f.parent==vdir and f.name.casefold()==('info_'+pc+'.json').casefold()),None)
        if trim:
            try:meta=load_relaxed(trim)
            except (ValueError,OSError):meta=None
            if isinstance(meta,dict):
                info={**info,**{k:v for k,v in meta.items() if k.startswith(('defaultColor','default_color','defaultPaintName'))}}
        from autoport_materials import selected_global_skin
        pal=MaterialPalette(source_root,vdir,materials,cfg,info,load_relaxed,global_skin=selected_global_skin(selected,cfg))
        from autoport_optics import controls,prepare,prop_domains
        pal.lamp_aliases={} if any(n in owners for n in ('svg70_headlight_L','svg70_headlight_R','svg70_taillight_L','svg70_taillight_R')) else set(controls(selected))
        prop_evidence=prop_domains(selected) if lamp_uv and not pal.lamp_aliases else ({},set())
        if compat_prop_optics and prop_evidence[0]:pal.prop_lamp_domains=prop_evidence
        from autoport_optics import off_aliases
        pal.lamp_off_sources,physical_glow_materials=off_aliases(selected,pal.lamp_aliases)
        pal.off_invisible={str(k).casefold() for item in selected.values() if isinstance(item,dict) and isinstance(item.get('glowMap'),dict) for k,row in item['glowMap'].items() if isinstance(row,dict) and str(row.get('off','')).casefold() in ('invis','invisible')}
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
        rest_meshes=[m for m in meshes if m.name in rest_props];meshes=[m for m in meshes if m.name not in rest_props]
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
        from autoport_visual_policy import filter_visual
        # A physical emissive material is not a lens-flare sprite. Protect
        # source-authored switchable faces even if their object ends in _glow.
        for m in meshes:
            m.authored_optic=m.material.casefold() in physical_glow_materials
            if len(m.I)<=4:
                mat,_=pal.matdef(m.material)
                mode=str(mat.get('translucentBlendOp','')).lower()
                m.additive_sprite=bool(mat.get('translucent') and mode in ('add','addalpha','additive'))
        meshes,visual_exclusions=filter_visual(meshes)
        if visual_exclusions:notes.add(f'Excluded {len(visual_exclusions)} proven visual-effect/technical/duplicate-LOD material blocks')
        require(meshes,'No retained visible geometry after visual policy')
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
        if all(n in source_hubs for n in ('FL','FR','RL','RR')):
            # Center only a supported left/right translation, not a lopsided
            # body using a decorative mirror/spoiler bounding box.
            spans=[sorted(source_hubs[a+s]['center'][0] for s in 'LR') for a in 'FR']
            mids=[(l+r)*.5 for l,r in spans];center=float(np.mean(mids))
            if abs(center)>.001 and abs(mids[0]-mids[1])<.025 and all(.5<r-l<3. for l,r in spans):
                if lo[0]-.15<=min(x[0] for x in spans) and max(x[1] for x in spans)<=hi[0]+.15:
                    offset[0]=-center;notes.add('Chassis and physical wheels centered together on the verified axle midline')
        if np.any(offset):
            for m in body:m.P+=offset
            for w in wcenters:w['center']=(np.asarray(w['center'])+offset).tolist()
            lo+=offset;hi+=offset
        geometry_map=collections.defaultdict(list)
        for m in body:geometry_map[(m.name,m.part)].append(m.P)
        geometry={'meshes':[],'wheels':wcenters,'fallback_wheel_radii':fallback_wheel_radii,'offset':offset.tolist(),'bounds':[lo.tolist(),hi.tolist()],'scale':1.0,'vehicle':vdir.name}
        if hood_probes_048 and collision_044:geometry['_hood_surfaces']=body
        for (name,part),P in sorted(geometry_map.items()):
            positions=np.vstack(P)
            if len(positions)>24000:
                # deterministic uniform sample plus every extremal vertex
                ids=np.unique(np.r_[np.linspace(0,len(positions)-1,23994).astype('i8'),positions.argmin(0),positions.argmax(0)])
                positions=positions[ids]
            geometry['meshes'].append({'name':name,'part':part,'positions':positions})
        from autoport_rig import build_rig,pack_powertrain,apply_crush_profile
        if reference_mass_kg is None and mass_calibration_delta is None:
            reference_mass_kg,mass_reference_source=explicit_config_mass(vdir,files,pc,notes)
        try:rig,pwr,warnings=build_rig(selected,cfg,geometry,collision_semantics=collision_044,source_axes='beamng',mass_regularization=mass_regularization,reference_mass_kg=reference_mass_kg,mass_calibration_delta=mass_calibration_delta,mass_reference_source=mass_reference_source)
        except ValueError as exc:
            if 'Unsupported vehicle dimensions' in str(exc):
                top=max(body,key=lambda m:float(m.P[:,1].max()));bottom=min(body,key=lambda m:float(m.P[:,1].min()))
                raise AutoPortError(str(exc)+f': actual body {sz[0]:.3f} x {sz[1]:.3f} x {sz[2]:.3f} m; top {top.name} y={float(top.P[:,1].max()):.3f}, bottom {bottom.name} y={float(bottom.P[:,1].min()):.3f}') from exc
            raise
        crush=apply_crush_profile(rig,crush_profile)
        if crush:
            rig["autoport_report"]["crush_profile"]=crush
            notes.add("Opt-in crush calibration: "+crush_profile+"; not a measured crash model")
        bind_authored_door_glass(selected,rig,(m.name for m in body),notes)
        body+=bind_rest_props(rest_meshes,rest_props,raw_hubs,rig,selected,offset,notes)
        notes.update(str(w) for w in warnings)
        require(4<=len(rig['nodes'])<=512 and len(rig['beams'])<=16384 and 2<=len(rig['wheels'])<=12,'Mobile rig capacity exceeded')
        from autoport_viewer import valid_edits,remove_hidden
        custom=valid_edits(viewer_edits)
        if any(v=="glass" for v in custom.values()) and not glass_zones:raise ValueError("Manual breakable glass requires SteelSpring 0.4.4")
        if glass_zones and custom:
            glass_overrides=dict(glass_overrides or {})
            glass_overrides.update({"|".join(k):("glass" if v=="glass" else "body") for k,v in custom.items() if v!="hide"})
        body=remove_hidden(body,custom)
        if track_delta_m or clearance_delta_m:
            from autoport_wheel_frame import apply_wheel_adjustments
            apply_wheel_adjustments(rig,track_delta_m,clearance_delta_m)
        col_model=None;col_report=None
        if collision_044:
            from autoport_collision import gen as collision_gen,cross_brace
            col_model,col_report=collision_gen(rig,selected,raw_hubs,body,offset,notes)
            if col_model:col_report['added_braces']=cross_brace(rig,raw_links)
        bind_detachable_accessories(selected,cfg,rig,body,notes)
        from autoport_optics import bake_cover_backing
        if lamp_uv and pal.lamp_aliases:bake_cover_backing(body,pal,notes)
        raw_body=body;rawtri=sum(len(m.I) for m in raw_body)
        lod_quality=[]
        body=simplify_meshes(raw_body,triangle_budget,ROOT/'tools/bmw_simplify.cjs',notes,lod_quality)
        # A retry starts from untouched source topology, never cascades a
        # second simplifier over an already simplified exterior mesh. If
        # conservative quality cannot fit the mobile caps, reject the port.
        projected=None
        if not any(m.name in ('svg70_headlight_L','svg70_headlight_R','svg70_taillight_L','svg70_taillight_R') for m in raw_body):
            slots=prepare(raw_body,selected,pal)
            if any(s is not None for s in slots):projected=slots
        shadow_out={} if shadow_proxy else None
        lamp_lists=[];lamp_extra={};glow_evidence=[];glow_domains={} if projected is not None and all(s is not None for s in projected) else authored_glowmap_domains(selected,pal,raw_body)
        lamp_tex=verified_bmw_lamp_texture(selected,pal) if lamp_uv and any(getattr(m,'source_lamp_uv',None) is not None for m in raw_body) else None
        glass_out=[] if glass_zones else None
        try:
            verts,inds=skin(body,rig,lamp_lists,lamp_extra,raw_body,lamp_tex,glow_domains,glow_evidence,projected,lamp_uv,shadow_out,glass_out,pal,glass_overrides)
        except AutoPortError as exc:
            if 'Mobile mesh limit' not in str(exc):raise
            retry_budget=max(5000,round(triangle_budget*.60))
            notes.add(f'Conservative LOD source retry at target {retry_budget}; mobile limits apply after skin welding')
            lod_quality=[]
            from autoport_geometry import compact_verified_backfaces
            body=simplify_meshes(compact_verified_backfaces(raw_body,notes),retry_budget,ROOT/'tools/bmw_simplify.cjs',notes,lod_quality)
            try:verts,inds=skin(body,rig,lamp_lists,lamp_extra,raw_body,lamp_tex,glow_domains,glow_evidence,projected,lamp_uv,shadow_out,glass_out,pal,glass_overrides)

            except AutoPortError as second:
                if 'Mobile mesh limit' not in str(second):raise
                from autoport_lod import shading_preserving_relief
                hit=re.search(r'actual (\d+) vertices / (\d+) triangles',str(second))
                ratio=min(.78,112000/int(hit[1]),188000/int(hit[2]))*.86 if hit else .62
                notes.add('Ordinary source paint LOD over mobile limit; attempting normal/color-aware gated contractions: '+str(second))
                body=shading_preserving_relief(body,notes,lod_quality,ratio)
                try:verts,inds=skin(body,rig,lamp_lists,lamp_extra,raw_body,lamp_tex,glow_domains,glow_evidence,projected,lamp_uv,shadow_out,glass_out,pal,glass_overrides)
                except AutoPortError as third:
                    if 'Mobile mesh limit' not in str(third):raise
                    raise AutoPortError('Source-preserving normal-aware LOD exceeds mobile caps; further model-specific tuning needed: '+str(third)) from third
        if sum(len(m.I) for m in body)>triangle_budget*1.12:notes.add('Requested LOD target exceeded to preserve source material boundaries, shape and surface coverage')
        # Only audited source-optical domains, not a user-retagged painted surface,
        # may automatically remove faces from the shadow subset.
        source_lamp_faces={i for slot in lamp_lists for i in slot} if shadow_out is not None else set()
        from autoport_viewer import manual_lamps
        if custom and not rig["_viewer_groups"]:raise AutoPortError("Too many selectable surfaces for manual overrides; reset edits or split the source mesh ranges")
        manual_lamps(rig["_viewer_groups"],inds,verts,lamp_lists,lamp_extra,custom)
        car=binary(rig,verts,inds)
        display=label(info,vdir,pc)
        chunks={b'NAME':display.encode('utf-8'),b'CARB':car}
        if col_model:
            from autoport_collision import pack as pack_collision
            chunks[b'COLL']=pack_collision(car,col_model,[p['node'] for p in rig['autoport_report'].get('hood_contact_sites',[])])
        pane_report=[]
        if glass_out:
            from autoport_glass import pack as pack_glass, KINDS
            panes,skipped=glass_out
            from autoport_glass import source_rules
            panes=source_rules(panes,selected,lamp_lists,notes)
            for why in skipped:notes.add('Glass omitted: '+why)
            if panes:chunks[b'GLAS']=pack_glass(car,panes)
            pane_report=[dict(id=q['id'],kind=KINDS[q['kind']],meshes=q['meshes'],owner=q['owner'],triangles=len(q['tri']),nodes=len(q['nodes']),beams=len(q['beams']),threshold=q['threshold'],threshold_source=q['threshold_source']) for q in panes]
        if any(lamp_lists):chunks[b'LAMP']=pack_lamp_metadata(car,lamp_lists,lamp_extra or None)
        if shadow_out is not None and shadow_out.get('ordinals'):
            from autoport_visual_policy import pack_shadow_metadata
            kept=shadow_out['ordinals']
            final_lamp_faces={i for slot in lamp_lists for i in slot}
            confirmed=source_lamp_faces & final_lamp_faces
            removed_optical=set(kept)&confirmed
            if removed_optical:kept=[i for i in kept if i not in removed_optical]
            covered=set(kept)
            cap_counts={p['id']:len(covered.intersection(p['tri'])) for p in (panes if glass_out else ())}
            shadow_out['report'].update(shadow_triangles=len(kept),removed_triangles=len(inds)//3-len(kept),
                removed_confirmed_lamp_faces=len(removed_optical),manual_only_lamp_faces_retained=len(covered&(final_lamp_faces-source_lamp_faces)),
                actual_pane_cap_triangles=sum(cap_counts.values()),actual_pane_caps=cap_counts,
                pane_cap_policy='existing opaque depth-only cabin window caps, intersected with surviving deformed triangle IDs; no synthesized walls')
            if kept and len(kept)<len(inds)//3:chunks[b'SHDW']=pack_shadow_metadata(car,kept)
        shadow_report=dict(enabled=b'SHDW' in chunks,**(shadow_out.get('report',{}) if shadow_out else {}))
        lamp_counts=[len(g) for g in lamp_lists] if any(lamp_lists) else [0]*4
        lamp_report=dict(version=2 if lamp_extra and b'LAMP' in chunks else 1 if b'LAMP' in chunks else 0,triangles=lamp_counts,source_uv_vertices=len(lamp_extra.get('uv',[])),source_mask_bytes=len(lamp_extra.get('texture',b'')),source_mask_sha256=hashlib.sha256(lamp_extra['texture']).hexdigest() if lamp_extra.get('texture') else None,authored_glowmap_domains=glow_evidence,omitted_glowmap_domains=[x for x in glow_domains.values() if x and x.get('v1_allowed') is False],glowmap_unambiguous_domain_count=sum(x is not None for x in glow_domains.values()),glowmap_excluded_domain_count=sum(x is None for x in glow_domains.values()),representation='v2 exact retained source UV mask' if lamp_extra else 'v1 uniform tagged material domain; authored glow texture and individual high/low controls are not stored' if b'LAMP' in chunks else 'no verified retained lamp domain')
        if projected is not None:
            lamp_report.update(representation='Projected source light pattern on original optical surfaces; rear/legacy uses triangle coverage',projected_sources=[{'materials':v['materials'],'modes':v['modes'],'lit_texels':int(np.count_nonzero(v['mask']>=12))} if v is not None else None for v in projected],authoritative_uniform=False)
        if prop_evidence[0]:
            sources=lamp_report.get('projected_sources') or []
            estimated=[i for i,x in enumerate(sources) if x and any(s.startswith('compat:') for s in x.get('modes',[]))]
            if estimated or not all(lamp_counts):
                lamp_report['prop_optics']={'compatibility_slots':estimated,'selected_spotlight_flexbodies':sorted({mesh for _,mesh in prop_evidence[0]}),'red_brake_inferred':any('inferred, no selected brake prop' in s for x in sources if x for s in x.get('modes',[])),'note':'No authored luminous UV texture for inferred channels. Unselected duplicate JBeam prop definitions are never merged.'}
        from autoport_wheel_frame import missing_whole_wheel_set
        if wraw is None and compat_wheel_mesh and not any(m.wheel for m in meshes) and missing_whole_wheel_set(cfg,missing):
            from autoport_wheel_frame import compatibility_wheel
            wraw,wreport=compatibility_wheel(rig,cfg,notes)
            if wraw is not None:notes.discard('No complete local source rim+tire mesh; runtime procedural wheel')
        if wraw is not None:chunks[b'WHEL']=wraw
        if pwr and pwr.get('enabled',True):chunks[b'PWR1']=pack_powertrain(pwr)
        else:notes.add('No supported source powertrain curve/gears; runtime basic fallback')
        audio=None
        if include_audio:
            araw,audio=source_audio_bank(selected,source_root,files,notes)
            if araw:chunks[b'AUDI']=araw
        pack=pack_sspk(chunks);unpack_sspk(pack)
        report={'format':'SSPK v1','source':source.name,'vehicle':vdir.name,'config':pc,'display_name':display,
                'input':input_report,'selection':{'main':main,'selected_parts':list(selected),'missing_parts':missing,'unsupported_thrusters':selected_thruster_parts(selected),
                'selected_part_origins':{k:origins[k] for k in selected if k in origins},'missing_flex_meshes':absent,'inactive_flex_meshes':inactive,'jbeam_errors':errors,
                'selected_meshes':sorted(set(m.name for m in body))},
                'source_geometry':geometry_report,'geometry_failures':fail,'material':pal.report(),'body_bounds':geometry['bounds'],
                'global_offset':offset.tolist(),'mass_regularization':mass_regularization,'body':{'input_triangles':rawtri,'vertices':len(verts),'triangles':len(inds)//3,'target_triangles':triangle_budget},
                'lod_quality':lod_quality,'rig':{'nodes':len(rig['nodes']),'beams':len(rig['beams']),'wheels':len(rig['wheels']),
                'source_fit_metadata':rig.get('autoport_report',rig.get('qa',rig.get('provenance',{}))),'part_groups':{str(k):len(v) for k,v in rig.get('part_groups',{}).items()},
                'mass_kg':sum(float(n['mass']) for n in rig['nodes'])},
                'lamps':lamp_report,'visual_exclusions':visual_exclusions,'shadow_proxy':shadow_report,'wheel_mesh':wreport,'geometry_wheel_centers':wcenters,'literal_source_hubs_before_offset':source_hubs,'powertrain':pwr,'audio':audio,'include_audio_requested':bool(include_audio),
                'chunks':{k.decode():{'bytes':len(v),'sha256':hashlib.sha256(v).hexdigest()} for k,v in chunks.items()},
                'bytes':len(pack),'sha256':hashlib.sha256(pack).hexdigest(),'warnings':sorted(notes),
                'limitations':['Only local static supported geometry and JBeam numeric data; not a BeamNG runtime or equivalent solver.',
                   'SCAR v1 baked colors, no PBR, transparency, dynamic decals, skeletal animation, game Lua/controller execution or missing base-game dependencies. Topology-aware LOD preserves visible source coverage; hidden technical details may use coarser normal and baked color seams.',
                   'Rigid-body/suspension and deformable node-beam reduction approximations; unsupported parts and fallback values are reported.']}
        if col_report:report['self_collision']=col_report
        if glass_zones:report['glass']=pane_report
        # Validate that external callers can serialize reports without numpy types.
        report=json.loads(json.dumps(report,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v)))
        report["viewer_parts"]=rig.get("_viewer_groups",[])
        if custom:report["viewer_edits_applied"]=[{"name":k[0],"part":k[1],"material":k[2],"role":v} for k,v in sorted(custom.items())]
        return pack,report
def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=pathlib.Path);ap.add_argument('--vehicle');ap.add_argument('--config')
    ap.add_argument('--out',type=pathlib.Path,required=True);ap.add_argument('--report',type=pathlib.Path)
    ap.add_argument('--triangle-budget',type=int,default=70000);ap.add_argument('--include-audio',action='store_true');ap.add_argument('--mass-regularization',type=float,default=.5);ap.add_argument('--lamp-uv',action='store_true',help='Opt into source UV LAMP v2 for SteelSpring 0.4.1+; default old v1 compatible')
    ap.add_argument('--crush-profile',choices=('source','hard','realistic','soft'),default='source')
    ap.add_argument('--glass-zones',action='store_true',help='Opt into GLAS for SteelSpring 0.4.4+')
    ap.add_argument('--shadow-proxy',action='store_true',help='Opt into SHDW for SteelSpring 0.4.4+')
    ap.add_argument('--collision-044',action='store_true',help='Opt into source closure contact surfaces (COLL) for SteelSpring 0.4.4+')
    args=ap.parse_args(argv);target=args.out.resolve();src=args.source.resolve()
    require(target.suffix.lower()=='.sspk','Output must end in .sspk')
    require(not (src.is_dir() and target.is_relative_to(src)) and target!=src,'Output must not overwrite/enter source mod')
    report=(args.report or target.with_suffix('.json')).resolve()
    require(report!=target and report!=src and not(src.is_dir() and report.is_relative_to(src)),'Report must be outside source and package')
    require(not target.exists() and not report.exists(),'Refusing to overwrite an existing output or report; choose a fresh path')
    blob,result=convert(src,collision_044=args.collision_044,crush_profile=args.crush_profile,glass_zones=args.glass_zones,shadow_proxy=args.shadow_proxy,vehicle=args.vehicle,config=args.config,triangle_budget=args.triangle_budget,include_audio=args.include_audio,mass_regularization=args.mass_regularization,lamp_uv=args.lamp_uv)
    target.parent.mkdir(parents=True,exist_ok=True);report.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as f:f.write(blob)
    with report.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:result[k] for k in ('display_name','body','rig','chunks','bytes','sha256','warnings')},ensure_ascii=False,indent=2))
if __name__=='__main__':
    try:main()
    except (AutoPortError,GeometryError,ValueError,TypeError,KeyError,IndexError,struct.error,UnicodeError,OSError) as e:
        print('AutoPort rejected:',str(e),file=sys.stderr);raise SystemExit(2)






