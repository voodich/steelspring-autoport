"""Local browser entry point: use the same validated SteelSpring AutoPort and
SSPF writer on each real .pc configuration; never execute mod program code.
"""
from pathlib import Path
import contextlib,gc,hashlib,json,math,re,tempfile,shutil,struct,unicodedata,time
import autoport as ap,autoport_family as fm
import quality_gate,source_overlay
from web_archive import data_size,hash_data

def progress(cb,stage,message,pct=None,**extra):
    if cb:cb({'type':'progress','stage':stage,'message':message,**({'pct':pct} if pct is not None else {}),**extra})

def choices(root,files):
    paths=ap.vehicle_candidates(root,files)
    ids=[p.name for p in paths]
    if len({fm.key(n) for n in ids})!=len(ids):raise ValueError('Ambiguous vehicle folder IDs; split ZIP into one vehicle archive')
    out=[]
    for id in sorted(ids,key=fm.key):
        c=fm._catalog(root,files,id)
        if not c['configs']:c['configs']=[{'id':'default','name':c['family'],'default':True,'warnings':['No .pc: resolving actual authored default slots only.']}]
        out.append({'id':id,'name':c['family'],'family':c['family'],'configs':c['configs']})
    return out

def pick_catalog(root,files,vehicle=None):
    rows=choices(root,files)
    if vehicle is not None:
        match=[v for v in rows if fm.key(v['id'])==fm.key(vehicle)]
        if len(match)!=1:raise ValueError('Requested vehicle is absent or ambiguous')
    elif len(rows)==1:match=rows
    else:match=[]
    result={'vehicles':rows,'limit':fm.MAX_COUNT}
    if match:
        c=match[0];result.update(vehicle=c['id'],family=c['family'],configs=c['configs'])
    return result

def catalog(source,vehicle=None,callback=None):
    progress(callback,'scan','Проверка ZIP и конфигураций',8)
    with ap.input_tree(source) as (root,files,info):
        r=pick_catalog(root,files,vehicle);r['input']=info
        return r

def safe_name(label):
    label=unicodedata.normalize('NFC',str(label))
    # No path or device characters. Python file naming and browser delivery agree.
    label=re.sub(r'[^\w .-]+','_',label,flags=re.UNICODE).strip(' ._')[:80]
    if not label or re.fullmatch(r'(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])',label):label='vehicle'
    return label

def validate_options(options):
    if not isinstance(options,dict) or not set(options)<= {'viewer_edits','track_delta_m','clearance_delta_m','vehicle','configs','triangle_budget','include_audio','mass_regularization','quality_policy','engine_target','reference_mass_kg','allow_partial_exact','crush_profile'}:raise ValueError('Unknown converter options')
    vehicle=options.get('vehicle')
    if vehicle is not None and not isinstance(vehicle,str):raise ValueError('Invalid vehicle ID')
    wanted=options.get('configs')
    if wanted is not None:
        if not isinstance(wanted,list) or not all(isinstance(x,str) for x in wanted) or not wanted:raise ValueError('Choose at least one .pc configuration')
        if len(wanted)>fm.MAX_COUNT:raise ValueError('Select a maximum of 128 configurations for one SSPF')
    budget=options.get('triangle_budget',150000)
    if type(budget) is not int or not 5000<=budget<=150000:raise ValueError('Triangle target must be 5000..150000')
    include=options.get('include_audio',False)
    if type(include) is not bool:raise ValueError('Invalid source audio option')
    mass=options.get('mass_regularization',.5)
    if type(mass) not in (int,float) or not math.isfinite(mass) or not 0<=mass<=1:raise ValueError('Invalid mass regularization')
    policy=options.get('quality_policy','strict')
    if policy not in ('strict','compatibility'):raise ValueError('Unknown quality policy')
    crush=options.get("crush_profile","source")
    if not isinstance(crush,str) or crush not in ("source","hard","realistic","soft"):raise ValueError("Invalid crush_profile")
    if policy=="strict" and crush!="source":raise ValueError("Калибровка сминаемости меняет параметры кузова. Выберите совместимый режим или исходную сминаемость.")
    allow_partial_exact=options.get('allow_partial_exact',False)
    if type(allow_partial_exact) is not bool or (allow_partial_exact and policy!='strict'):raise ValueError('Partial exact export requires explicit strict policy')
    target=options.get('engine_target','0.4.4')
    if target not in ('0.4.0','0.4.1','0.4.2','0.4.3','0.4.4','0.4.7','0.4.8'):raise ValueError('Unknown engine target')
    reference=options.get('reference_mass_kg')
    if reference is not None and (type(reference) not in (int,float) or not math.isfinite(reference) or not 520<=reference<=8500):raise ValueError('Reference mass must be 520..8500 kg')
    return vehicle,wanted,budget,include,mass,policy,target,reference

class CatalogRequired(ValueError):
    def __init__(self,result,message):
        super().__init__(message);self.catalog=result
class ConversionFailed(ValueError):
    def __init__(self,report,message):
        super().__init__(message);self.report=report

def inspect_family_file(path):
    """Same SSPF v1 invariants as inspect_family, bounded per-child read.
    This avoids duplicating a potentially 256-MiB final package in phone RAM.
    """
    import zlib
    size=path.stat().st_size
    fm.need(fm.HEADER.size<=size<=fm.MAX_FAMILY,'SSPF file size')
    seen=set();names=[];family=None
    with path.open('rb') as f:
        magic,version,count=fm.HEADER.unpack(f.read(fm.HEADER.size))
        fm.need((magic,version)==(b'SSPF',1) and 3<=count<=fm.MAX_COUNT+1,'SSPF header')
        for _ in range(count):
            hdr=f.read(fm.CHUNK.size);fm.need(len(hdr)==fm.CHUNK.size,'Truncated SSPF record')
            tag,n,crc=fm.CHUNK.unpack(hdr)
            fm.need(tag in (b'FAMI',b'VARI'),'Unknown family record')
            limit=96 if tag==b'FAMI' else fm.MAX_VARIANT
            fm.need(0<n<=limit and n<=size-f.tell(),'Family record bounds')
            data=f.read(n);fm.need(len(data)==n and zlib.crc32(data)==crc,'Family CRC mismatch')
            if tag==b'FAMI':
                fm.need(family is None,'Duplicate FAMI');family=fm.string(data)
            else:
                name=fm.name_chunk(data);k=fm.key(name)
                fm.need(k not in seen,'Duplicate variant name');seen.add(k);names.append(name)
            del data
        fm.need(f.tell()==size and family is not None and 2<=len(names)<=fm.MAX_COUNT,'Family counts/trailing bytes')
    return {'format':'SSPF v1','family':family,'variants':names,'bytes':size}

def convert(source,out_dir,options=None,callback=None,dependencies=()):
    source=Path(source).resolve();out_dir=Path(out_dir).resolve()
    if source==out_dir or source.is_dir() and out_dir.is_relative_to(source):raise ValueError('Choose a destination outside the source')
    if out_dir.exists():raise ValueError('Choose a fresh output directory')
    vehicle,wanted,budget,include,mass,policy,target,reference=validate_options(options or {})
    from autoport_viewer import opts as viewer_opts
    viewer_changes=viewer_opts(options or {})
    allow_partial_exact=(options or {}).get("allow_partial_exact",False)
    progress(callback,'extract','ZIP: имена, размеры и целостность структуры; без полной распаковки в RAM',8)
    start=time.monotonic()
    with source_overlay.input_with_assets(source,dependencies,vehicle) as (root,files,info):
        cat=pick_catalog(root,files,vehicle)
        if 'vehicle' not in cat:raise CatalogRequired(cat,'Выберите одну машину, найдено несколько')
        available=cat['configs'];lookup={fm.key(c['id']):c for c in available}
        if wanted is None:
            if len(available)>fm.MAX_COUNT:
                cat['limit']=fm.MAX_COUNT;raise CatalogRequired(cat,'В игре не больше 128 комплектаций в одном SSPF; выберите нужные')
            if len(available)>32:
                cat['limit']=fm.MAX_COUNT;raise CatalogRequired(cat,'Большое семейство: в одном SSPF не более 256 МиБ. Выберите нужные комплектации или подтвердите все.')
            selected=list(available)
            if sum(bool(c.get('default')) for c in selected)==1:
                selected.sort(key=lambda c:not c.get('default'))
        else:
            ids=[fm.key(x.removesuffix('.pc')) for x in wanted]
            if len(set(ids))!=len(ids) or set(ids)-lookup.keys():raise ValueError('Unknown or duplicate .pc configuration')
            selected=[lookup[x] for x in ids]
        family=cat['family'];report={'family':family,'vehicle':cat['vehicle'],'format':None,
          'requested':[c['id'] for c in selected],'available':len(available),'supported':[],'failed':[],
          'not_selected':[c['id'] for c in available if c not in selected],
          'input':info,'warnings':['Physics is source-derived node/beam/slot reduction and numeric driveline; not a 1:1 BeamNG solver.',
          'Paint normals and topology retained; colors are baked from available local materials, not full source PBR. The game provides lighting/shadows.',
          'Unavailable base-game assets, nonliteral JBeam expressions, scripts/controllers, unsupported chassis layouts and missing audio are reported, never executed or fetched.'],
          'source_audio_requested':include,'triangle_target':budget,'partial':False,'quality_policy':policy,'allow_partial_exact':allow_partial_exact,'engine_target':target,'converter_build':'Pages 6.1.3','crush_profile':(options or {}).get('crush_profile','source'),'manual_reference_mass_kg':reference,'manual_reference_config':selected[0]['id'] if reference is not None else None}
        fingerprints={};parts=[];calibration_delta=None;total=fm.HEADER.size+fm.CHUNK.size+len(family.encode('utf-8'))
        progress(callback,'scan',f"Найдено {len(available)} комплектаций; выбранных {len(selected)}",12,configCount=len(selected))
        # One converter at a time; per-variant output staged locally, not retained as Python objects.
        with tempfile.TemporaryDirectory(prefix='steel-web-variants-') as td:
            for i,c in enumerate(selected):
                cfg=c['id'];name=c['name'];frac=12+78*i/len(selected)
                progress(callback,'convert',f"{i+1}/{len(selected)} · {name}",frac,current=i+1,total=len(selected),config=cfg)
                t0=time.monotonic()
                try:
                    config_arg=None if cfg=='default' and not any(p.suffix.casefold()=='.pc' for p in files if p.parent.name==cat['vehicle']) else cfg
                    calibration={}
                    if reference is not None:
                        if i==0:calibration={'reference_mass_kg':reference,'mass_reference_source':'user-supplied reference for '+cfg}
                        elif calibration_delta is None:raise ValueError('Reference configuration could not be reduced; no weight guessed for remaining presets')
                        else:calibration={'mass_calibration_delta':calibration_delta,'mass_reference_source':'static JBeam mass delta from user reference '+selected[0]['id']}
                    calibration.update(viewer_edits=viewer_changes.get(cfg,[]),track_delta_m=(options or {}).get("track_delta_m",0),clearance_delta_m=(options or {}).get("clearance_delta_m",0))
                    blob,r=ap.convert(root,hood_probes_048=(target=='0.4.8'),compat_prop_optics=(policy=='compatibility' and target in ('0.4.4','0.4.7','0.4.8')),compat_wheel_mesh=(policy=='compatibility' and target in ('0.4.4','0.4.7','0.4.8')),crush_profile=(options or {}).get('crush_profile','source'),vehicle=cat['vehicle'],config=config_arg,triangle_budget=budget,include_audio=include,mass_regularization=mass,lamp_uv=(target!='0.4.0'),collision_044=(target in ('0.4.4','0.4.7','0.4.8')),glass_zones=(target in ('0.4.4','0.4.7','0.4.8')),shadow_proxy=(target in ('0.4.4','0.4.7','0.4.8')),**calibration)
                    if reference is not None and i==0:
                        calibration_delta=r['rig']['source_fit_metadata']['mass_calibration']['delta_kg']
                        report['manual_reference_delta_kg']=calibration_delta
                    fm.need(r['config']==cfg and r['vehicle']==cat['vehicle'],'Converter selected a different source configuration')
                    fm.need(not r.get('geometry_failures'),'One or more declared geometry files failed: '+str(r.get('geometry_failures',[]))[:900])
                    blob=fm.named(blob,name);chunks=ap.unpack_sspk(blob)
                    quality_issues=quality_gate.issues(r,chunks)
                    if quality_issues and policy=='strict':
                        report['failed'].append({'id':cfg,'name':name,'status':'quality','error':'; '.join(q['message'] for q in quality_issues),'quality_issues':quality_issues,'source_evidence':quality_gate.dependency_report(r)})
                        del r,blob,chunks
                        continue
                    fp=tuple((tag,hashlib.sha256(chunks[tag]).hexdigest()) for tag in sorted(chunks) if tag not in (b'NAME',b'AUDI'))
                    if fp in fingerprints:raise ValueError('No supported differences from '+fingerprints[fp]+' beyond display name/audio; not exporting a renamed copy')
                    if total+fm.CHUNK.size+len(blob)>fm.MAX_FAMILY:raise ValueError('Family size cap 256 MiB; choose fewer presets/audio off')
                    path=Path(td)/f'{i:02d}.sspk';path.write_bytes(blob);parts.append(path)
                    fingerprints[fp]=cfg;total+=fm.CHUNK.size+len(blob)
                    warn=list(c.get('warnings',[]))+list(r.get('warnings',[]))
                    gated=[q for q in r.get('lod_quality',[]) if q.get('shading_refinement') and not q.get('source_retained')]
                    normal_qa={'material_blocks_reduced':len(gated),**{k:max((q.get(k,0) for q in gated),default=0) for k in ('normal_mean_degrees_max_view','normal_gt12deg_fraction_max_view','color_delta_gt08_fraction_max_view','depth_mismatch','coverage_change')}}
                    source_rig=r['rig'].get('source_fit_metadata',{})
                    source_nodes=source_rig.get('source_nodes',0)
                    _selected=r.get('selection',{})
                    if _selected.get('missing_parts'):warn.append('Missing selected JBeam dependencies: '+', '.join(_selected['missing_parts'][:30]))
                    if _selected.get('missing_flex_meshes'):warn.append('Missing source flexbody meshes: '+', '.join(_selected['missing_flex_meshes'][:30]))
                    if _selected.get('jbeam_errors'):warn.append('JBeam parse warnings: '+str(_selected['jbeam_errors'])[:1000])
                    if b'PWR1' not in chunks:warn.append("No source driveline curve; game's baseline fallback.")
                    materials=r.get('material',{});missing_tex=materials.get('missing_or_unreadable_textures',[])
                    if missing_tex:warn.append(f'{len(missing_tex)} local textures unavailable/unreadable; no base-game asset was fetched')
                    report['supported'].append({'id':cfg,'name':name,'viewer_parts':r.get('viewer_parts',[]),'viewer_edits':viewer_changes.get(cfg,[]),'mass_kg':r['rig']['mass_kg'],'triangles':r['body']['triangles'],
                         'vertices':r['body']['vertices'],'nodes':r['rig']['nodes'],'beams':r['rig']['beams'],'wheels':r['rig']['wheels'],
                         'source_nodes':source_nodes,'source_beams':source_rig.get('source_beams',0),'source_body_triangles':r['body'].get('input_triangles'),
                         'target_adaptations':[
                            'Физика: зональная сеть с перенастроенными массами, пружинами и порогами, дополнительными связями и креплениями. Удар и сминание не идентичны BeamNG.',
                            'Модель колёс: один меш WHEL с зеркалированием и размерами по осям. Разные дизайны дисков спереди/сзади и шины BeamNG не воспроизводятся.',
                            'Повреждение двигателя: движок использует переднюю зону, даже если исходный автомобиль среднемоторный или заднемоторный.',
                            'Материалы: SCAR запекает доступный цвет в вершины, без полноценного PBR, прозрачности и оригинальной карты нормалей; освещение и тени рисует игра.'],
                         'mass_provenance':source_rig.get('mass_provenance'),'mass_calibration':source_rig.get('mass_calibration'),'lamps':r.get('lamps',{'version':0,'triangles':[0]*4}),
                         'source_fit_metadata':source_rig,'body_bounds_m':r.get('body_bounds'),'global_offset_m':r.get('global_offset'),
                         'literal_source_hubs':r.get('literal_source_hubs_before_offset'),'wheel_mesh':r.get('wheel_mesh'),'glass':r.get('glass',[]),'shadow_proxy':r.get('shadow_proxy'),'self_collision':r.get('self_collision'),'visual_exclusions':r.get('visual_exclusions',[]),
                         'source_geometry':r.get('source_geometry'),'normal_qa':normal_qa,'material':{'sampled_textures':len(materials.get('sampled_local_textures',[])),
                           'cooked_texture_aliases':materials.get('cooked_texture_aliases',[]),'missing_uv':materials.get('missing_uv',[]),'missing_texture_count':len(missing_tex),'missing_or_unreadable_textures':missing_tex[:100],
                           'paint_materials':materials.get('paint_materials'),'approximations':materials.get('approximations',[])[:60]},
                         'powertrain':r.get('powertrain'),'source_audio':b'AUDI' in chunks,'audio_evidence':r.get('audio'),
                         'quality':'approximate' if quality_issues else 'source-checked','quality_issues':quality_issues,'source_evidence':quality_gate.dependency_report(r) if quality_issues else None,
                         'warningCount':len(warn),'warnings':warn,'bytes':len(blob),'seconds':round(time.monotonic()-t0,2),
                         'chunks':{k.decode():{'bytes':len(v),'sha256':hashlib.sha256(v).hexdigest()} for k,v in chunks.items()}})
                    del r,blob,chunks
                except (ValueError,TypeError,KeyError,IndexError,struct.error,UnicodeError,OSError) as exc:
                    why=str(exc)[:1800]
                    report['failed'].append({'id':cfg,'name':name,'status':'capacity' if 'Family size cap' in why else 'unsupported','error':why})
                finally:
                    gc.collect()
                progress(callback,'convert',f"{i+1}/{len(selected)} · {name}: {'OK' if report['supported'] and report['supported'][-1]['id']==cfg else 'не поддерживается'}",12+78*(i+1)/len(selected),
                         current=i+1,total=len(selected),config=cfg,supported=len(parts),failed=len(report['failed']))
            report['partial']=bool(report['failed']);report['capacity_excluded']=[x['id'] for x in report['failed'] if x.get('status')=='capacity']
            if policy=='strict' and report['failed'] and not allow_partial_exact:
                raise ConversionFailed(report,'Строгая проверка: пакет не создан. Исправь отмеченные зависимости или выбери только прошедшие комплектации.')
            if not parts:raise ConversionFailed(report,'Ни одна конфигурация не прошла проверку. Смотрите причины.')
            progress(callback,'validate','Сборка файла, контроль CRC и каждого SSPK',92)
            out_dir.mkdir(parents=True,exist_ok=False)
            try:
                target=out_dir/(safe_name(family)+('.sspf' if len(parts)>1 else '.sspk'))
                if len(parts)==1:
                    shutil.copyfile(parts[0],target);parts[0].unlink()
                    ap.unpack_sspk(fm._read_bounded(target,fm.MAX_VARIANT));report['format']='SSPK v1'
                else:
                    def stream():
                        for path in parts:
                            data=fm._read_bounded(path,fm.MAX_VARIANT);path.unlink();yield data
                    with target.open('xb') as f:fm._write_family(f,family,len(parts),stream())
                    meta=inspect_family_file(target)
                    fm.need(meta['variants']==[x['name'] for x in report['supported']],'Variant order/identity changed')
                    report['format']=meta['format']
                report['bytes']=target.stat().st_size;report['sha256']=hash_data(target)
                report['seconds']=round(time.monotonic()-start,2);report['filename']=target.name
                progress(callback,'done','Файл проверен и готов к импорту в гараж',100)
                return target,report
            except BaseException:
                # The output path is an exclusively-created temporary folder only.
                try:
                    for p in out_dir.iterdir():p.unlink()
                    out_dir.rmdir()
                except OSError:pass
                raise



def main():
    """Optional maintainer/local CLI using this exact browser snapshot."""
    import argparse
    parser=argparse.ArgumentParser(description='SteelSpring browser-snapshot offline data converter')
    parser.add_argument('source',type=Path);parser.add_argument('--list',action='store_true')
    parser.add_argument('--out',type=Path);parser.add_argument('--vehicle');parser.add_argument('--config',action='append')
    parser.add_argument('--triangle-budget',type=int,default=150000);parser.add_argument('--compatibility',action='store_true');parser.add_argument('--include-audio',action='store_true');parser.add_argument('--engine-target',choices=('0.4.0','0.4.1','0.4.2','0.4.3','0.4.4','0.4.7','0.4.8'),default='0.4.4')
    parser.add_argument('--crush-profile',choices=('source','hard','realistic','soft'),default='source')
    args=parser.parse_args()
    if args.list:
        print(json.dumps(catalog(args.source,args.vehicle),ensure_ascii=False,indent=2));return
    if not args.out:parser.error('--out requires a fresh directory')
    options={'quality_policy':'compatibility' if args.compatibility else 'strict','triangle_budget':args.triangle_budget,'include_audio':args.include_audio,'engine_target':args.engine_target,'crush_profile':args.crush_profile}
    if args.vehicle:options['vehicle']=args.vehicle
    if args.config:options['configs']=args.config
    def show(row):print(row.get('stage',''),row.get('message',''),flush=True)
    target,report=convert(args.source,args.out,options,show)
    (target.parent/'conversion-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(target)
if __name__=='__main__':
    try:main()
    except (ValueError,OSError) as exc:
        import sys
        print(str(exc),file=sys.stderr);raise SystemExit(2)
