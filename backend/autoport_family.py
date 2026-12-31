#!/usr/bin/env python3
"""Offline BeamNG configuration discovery/conversion and SteelSpring SSPF v1 I/O."""
from __future__ import annotations
import argparse, hashlib, io, json, math, os, struct, sys, tempfile, unicodedata, zlib
from pathlib import Path
import autoport as ap

MAX_FAMILY = 256 << 20
MAX_VARIANT = 64 << 20
MAX_COUNT = 128
HEADER = struct.Struct("<4sHH")
CHUNK = struct.Struct("<4sII")

class FamilyError(ValueError):
    pass

def need(ok, message):
    if not ok:
        raise FamilyError(message)

def string(raw):
    return ap.validate_name(bytes(raw))

def key(s):
    return unicodedata.normalize("NFC", s.strip().casefold())

def record(tag, payload):
    return CHUNK.pack(tag, len(payload), zlib.crc32(payload))

def name_chunk(sspk):
    return string(ap.unpack_sspk(sspk)[b'NAME'])

def named(sspk, name):
    chunks = ap.unpack_sspk(sspk)
    chunks[b'NAME'] = name.encode('utf-8')
    return ap.pack_sspk(chunks)

def _write_family(f, name, count, variants):
    """Emit sequentially, consuming one already converted variant at a time."""
    raw = name.encode('utf-8')
    string(raw)
    need(2 <= count <= MAX_COUNT, f'SSPF needs 2..{MAX_COUNT} variants; choose explicitly')
    f.write(HEADER.pack(b'SSPF', 1, count+1))
    f.write(record(b'FAMI', raw)); f.write(raw)
    names = []; keys = set(); total = HEADER.size+CHUNK.size+len(raw)
    for payload in variants:
        need(len(names) < count, 'Extra variant supplied')
        need(0 < len(payload) <= MAX_VARIANT, 'SSPK exceeds 64 MiB')
        total += CHUNK.size + len(payload)
        need(total <= MAX_FAMILY, 'Family exceeds 256 MiB; select a smaller set explicitly')
        n = name_chunk(payload); k = key(n)
        need(k not in keys, f'Duplicate variant name: {n}'); keys.add(k)
        f.write(record(b'VARI', payload)); f.write(payload); names.append(n)
    need(len(names) == count, 'Missing requested variant')
    return {'format':'SSPF v1','family':name,'variants':names,'bytes':total}

def pack_family(name, variants):
    """API for bounded in-memory builds; write_family for bigger families."""
    out=io.BytesIO()
    _write_family(out, name, len(variants), variants)
    return out.getvalue()

def inspect_family(data):
    """Full CRC/bounds and nested SSPK validation. No mesh/texture loading."""
    buf=memoryview(data)
    need(HEADER.size <= len(buf) <= MAX_FAMILY, 'SSPF file size')
    magic, version, count = HEADER.unpack_from(buf)
    need((magic,version)==(b'SSPF',1) and 3<=count<=MAX_COUNT+1,'SSPF header')
    family=None; names=[]; keys=set(); p=HEADER.size
    for _ in range(count):
        need(CHUNK.size <= len(buf)-p, 'Truncated family record')
        tag, n, crc=CHUNK.unpack_from(buf,p); p+=CHUNK.size
        need(tag in (b'FAMI',b'VARI'), 'Unknown family record')
        limit = 96 if tag==b'FAMI' else MAX_VARIANT
        need(0<n<=limit and n<=len(buf)-p,'Family record bounds')
        block=buf[p:p+n];p+=n
        need(zlib.crc32(block)==crc,'Family CRC mismatch')
        if tag==b'FAMI':
            need(family is None,'Duplicate FAMI')
            family=string(block)
        else:
            name=name_chunk(block); k=key(name)
            need(k not in keys,'Duplicate variant name'); keys.add(k);names.append(name)
    need(p==len(buf) and family is not None and 2<=len(names)<=MAX_COUNT,'Family counts/trailing bytes')
    return {'format':'SSPF v1','family':family,'variants':names,'bytes':p}

def _read_bounded(path,limit):
    p=Path(path);s=ap.regular(p)
    need(p.is_file() and 0<s.st_size<=limit,'File size outside limit: '+p.name)
    with p.open('rb') as f:
        b=f.read(s.st_size+1)
    need(len(b)==s.st_size,'Input changed while reading')
    return b

def _catalog(root,files,vehicle):
    _,vdir=ap.find_vehicle(root,files,vehicle)
    here={p.name.casefold():p for p in files if p.parent==vdir}
    info=ap.load_relaxed(here['info.json']) if 'info.json' in here else {}
    if not isinstance(info,dict):info={}
    family=ap.label(info,vdir,'default')
    default=str(info.get('default_pc','')).casefold().removesuffix('.pc')
    configs=[]
    for p in sorted((p for p in here.values() if p.suffix.lower()=='.pc'), key=lambda p:key(p.name)):
        mdpath=here.get(('info_'+p.stem+'.json').casefold())
        title=p.stem;warnings=[]
        if mdpath:
            try:
                meta=ap.load_relaxed(mdpath)
                entry=meta.get('Configuration') if isinstance(meta,dict) else None
                if isinstance(entry,str) and entry.strip():
                    title=string(entry.strip().encode('utf-8'))
            except (ValueError,TypeError,UnicodeError,OSError) as exc:
                warnings.append('Config metadata: '+str(exc))
        configs.append({'id':p.stem,'name':title,'default':key(p.stem)==key(default),'warnings':warnings})
    # Duplicate descriptive names are disambiguated with real .pc IDs, never by ordinal.
    counts={}
    for c in configs:
        k=key(c['name']);counts[k]=counts.get(k,0)+1
    for c in configs:
        if counts[key(c['name'])]>1:c['name']=c['id']
    return {'vehicle':vdir.name,'family':family,'configs':configs}

def list_configs(source,vehicle=None):
    """Catalog explicit local .pc files; no guessed/placeholder configurations."""
    with ap.input_tree(source) as (root,files,_):
        return _catalog(root,files,vehicle)

def write_family(path,name,count,parts):
    """Validate all records before publishing; never overwrite existing files."""
    path=Path(path)
    need(path.suffix.lower()=='.sspf' and not path.exists(),'Output must be a fresh .sspf file')
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.sspf-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            report=_write_family(f,name,count,parts);f.flush();os.fsync(f.fileno())
        # Same-filesystem, no-clobber publication of a complete file.
        try:
            os.link(tmp,path)
        except FileExistsError:
            raise FamilyError('Destination already exists')
        except OSError:
            # FAT/exFAT do not support hard links. Copy exclusively after validation.
            created=False
            try:
                with open(path,'xb') as dest,open(tmp,'rb') as src:
                    created=True
                    while block:=src.read(1<<20):dest.write(block)
            except Exception:
                if created:path.unlink(missing_ok=True)
                raise
        return report
    finally:
        Path(tmp).unlink(missing_ok=True)

def _profile(config,settings):
    need(isinstance(settings,dict),'Expected a JSON profile object for '+config)
    need(not(set(settings)-{'name','triangle_budget','mass_regularization','include_audio','lamp_uv','crush_profile','glass_zones','shadow_proxy'}),'Unknown profile option: '+config)
    p={'triangle_budget':85000,'mass_regularization':.5,'include_audio':False,'lamp_uv':False,**settings}
    need(type(p['triangle_budget']) is int and 5000<=p['triangle_budget']<=150000,'Triangle budget: '+config)
    m=p['mass_regularization']
    need(type(m) in (float,int) and math.isfinite(m) and 0<=m<=1,'Mass regularization: '+config)
    need(type(p['include_audio']) is bool,'Boolean include_audio required: '+config)
    need(type(p['lamp_uv']) is bool,'Boolean lamp_uv required: '+config)
    need(p.get('crush_profile','source') in ('source','hard','realistic','soft'),'Unknown crush profile: '+config)
    for flag in ('glass_zones','shadow_proxy'):need(type(p.get(flag,False)) is bool,'Boolean '+flag+' required: '+config)
    if 'name' in p:
        need(type(p['name']) is str,'Expected a string display name')
        string(p['name'].encode('utf-8'))
    return p

def convert_family(source,output,*,vehicle=None,name=None,configs=None,profiles=None):
    """Sequential conversion, fail closed. Writes nothing on any variant failure."""
    source=Path(source).resolve();output=Path(output).resolve()
    need(not (source==output or source.is_dir() and output.is_relative_to(source)),'Output must be outside source')
    # Stage a ZIP only once, then use existing converter in folder mode for each real config.
    with ap.input_tree(source) as (root,files,_):
        catalog=_catalog(root,files,vehicle); entries={key(c['id']):c for c in catalog['configs']}
        requested=list(configs) if configs is not None else [c['id'] for c in catalog['configs']]
        ids=[key(v.removesuffix('.pc')) for v in requested]
        need(2<=len(ids)<=MAX_COUNT,'Choose 2..32 .pc configurations. For a single choice export SSPK.')
        need(len(set(ids))==len(ids),'Duplicate config selection')
        need(set(ids)<=entries.keys(),'Unknown config: '+', '.join(k for k in ids if k not in entries))
        profiles={} if profiles is None else profiles
        need(isinstance(profiles,dict) and set(profiles)<= {'default','configs'}, 'Profile keys: default and configs')
        defaults=_profile('default',profiles.get('default',{}))
        need('name' not in defaults,'A name override must be per-config')
        overrides=profiles.get('configs',{})
        need(isinstance(overrides,dict),'configs profile must be an object')
        bykey={key(k):v for k,v in overrides.items()}
        need(len(bykey)==len(overrides) and set(bykey)<=entries.keys(),'Unknown/duplicate profile config')
        results=[]; plans=[]; fingerprints={}
        for i in ids:
            c=entries[i]; p=bykey.get(i,{})
            need(isinstance(p,dict),'Expected object profile for '+c['id'])
            settings=_profile(c['id'],{**defaults,**p}); label=settings.pop('name',c['name'])
            string(label.encode('utf-8')); plans.append((c,label,settings))
        need(len({key(n) for _,n,_ in plans})==len(plans),'Duplicate display names; set distinct per-config name overrides')
        def variants():
            for cfg,display,p in plans:
                try:
                    blob,report=ap.convert(root,vehicle=catalog['vehicle'],config=cfg['id'],**p)
                    need(report.get('config')==cfg['id'] and report.get('vehicle')==catalog['vehicle'],'Converter changed requested configuration')
                    need(not report.get('geometry_failures'),'One or more declared geometry files failed')
                    hashes=report['chunks']
                    fp=tuple((t,hashes[t]['sha256']) for t in sorted(hashes) if t!='NAME')
                    need(fp not in fingerprints, 'No supported differences from '+str(fingerprints.get(fp,''))+'; refusing a renamed copy')
                    fingerprints[fp]=cfg['id']
                    # Preserve all content except NAME, validated with the original SSPK writer.
                    blob=named(blob,display)
                except (ValueError,TypeError,UnicodeError,KeyError,IndexError,struct.error,OSError) as exc:
                    raise FamilyError(f"NEEDS_TUNING [{cfg['id']}]: {exc}; no family emitted") from exc
                results.append({'id':cfg['id'],'name':display,'settings':p,'body':report['body'],
                                'sha256':hashlib.sha256(blob).hexdigest(),
                                'warnings':cfg['warnings']+report.get('warnings',[])})
                yield blob
        summary=write_family(output,name if name is not None else catalog['family'],len(ids),variants())
        return {**summary,'vehicle':catalog['vehicle'],'selected_configs':results,
                'available_count':len(entries),'not_selected':[c['id'] for k,c in entries.items() if k not in ids],
                'physics_qa':'not run by converter; native drive/settle QA required before release'}

def main(argv=None):
    apc=argparse.ArgumentParser(description=__doc__);sub=apc.add_subparsers(dest='operation',required=True)
    a=sub.add_parser('list');a.add_argument('source',type=Path);a.add_argument('--vehicle')
    a=sub.add_parser('convert');a.add_argument('source',type=Path);a.add_argument('output',type=Path)
    a.add_argument('--vehicle');a.add_argument('--name');a.add_argument('--config',action='append')
    a.add_argument('--profiles',type=Path,help='Local JSON settings only; see AutoPort-Families.md')
    a=sub.add_parser('pack');a.add_argument('output',type=Path);a.add_argument('--name',required=True)
    a.add_argument('inputs',type=Path,nargs='+')
    a=sub.add_parser('inspect');a.add_argument('input',type=Path)
    a=apc.parse_args(argv)
    if a.operation=='list': r=list_configs(a.source,a.vehicle)
    elif a.operation=='inspect':r=inspect_family(_read_bounded(a.input,MAX_FAMILY))
    elif a.operation=='pack':
        r=write_family(a.output,a.name,len(a.inputs),(_read_bounded(p,MAX_VARIANT) for p in a.inputs))
    else:
        profiles=json.loads(_read_bounded(a.profiles,1<<20).decode('utf-8-sig')) if a.profiles else None
        r=convert_family(a.source,a.output,vehicle=a.vehicle,name=a.name,configs=a.config,profiles=profiles)
    print(json.dumps(r,ensure_ascii=True,indent=2));return 0

if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,TypeError,UnicodeError,KeyError,IndexError,struct.error,OSError) as exc:
        print('AutoPort family rejected:',str(exc),file=sys.stderr);sys.exit(2)
