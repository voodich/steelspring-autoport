"""Conservative evidence gate independent of SSPK integrity/CRC checks."""
def issues(r,chunks):
    found=[]
    def add(code,title,detail=''):
        found.append(dict(code=code,message=title,detail=str(detail)[:900]))
    collision=r.get('self_collision')
    if collision is not None:
        if not collision.get('enabled') or b'COLL' not in chunks:
            add('collision_surface','Не подтверждены узлы навесных деталей или поверхность опоры',collision.get('reason',''))
        if collision.get('missing_verified_roles'):
            add('collision_coverage','Не подтверждены все заявленные зоны контакта',collision['missing_verified_roles'])
        if collision.get('visual_fallback_owners') or any(not item.get('source_edge') for item in collision.get('added_braces',[])):
            add('collision_fit','Часть контактной поверхности или диагоналей восстановлена приближённо',{'mesh_owners':collision.get('visual_fallback_owners',[])[:20],'added_diagonals':collision.get('added_braces',[])[:12]})
    sel=r.get('selection') or {}
    if sel.get('unsupported_thrusters'):
        add('unsupported_thrusters','Тяга ускорителей и управление ими не воспроизводятся в игре; совместимый экспорт переносит машину без этой механики.',sel['unsupported_thrusters'])
    # Report the actual exported axle even when a missing dependency has a plausible model name.
    missing_drive=[x for x in sel.get('missing_parts',[]) if isinstance(x,str) and any(t in x.lower() for t in ('driveshaft','drive_shaft','propeller_shaft','propshaft','halfshaft','differential','transfercase','transfer_case','cardan'))]
    if missing_drive:
        d=((r.get('powertrain') or {}).get('driven_wheels') or [])
        axles={frozenset(['FL','FR']):'только передняя ось',frozenset(['RL','RR']):'только задняя ось',frozenset(['FL','FR','RL','RR']):'обе оси'}
        outcome=axles.get(frozenset(d),'колёса '+', '.join(d) if d else 'нет подтверждённых ведущих колёс')
        add('drive_components','Не все выбранные детали привода есть в ZIP; в пакете: '+outcome, ', '.join(missing_drive[:16]))
    for key,title in [('missing_parts','В ZIP нет выбранной детали JBeam'),('missing_flex_meshes','В ZIP нет выбранного меша кузова'),('jbeam_errors','Не прочитан исходный JBeam')]:
        if sel.get(key):add(key,title,sel[key][:12])
    rig=(r.get('rig') or {}).get('source_fit_metadata') or {}
    if rig.get('hood_contact_sites'):add('hood_contact_samples','Дополнительные датчики контактов капота и диагонали — оценочная адаптация исходных поверхностей (требуется COLL v2 в 0.4.8)',rig['hood_contact_sites'])
    if rig.get("crush_profile"):add("crush_profile","Сминаемость кузова изменена вручную",rig["crush_profile"]["profile"])
    if rig.get('manual_wheel_offsets_m'):add('wheel_adjustment','Ручная настройка колёс (не исходные размеры)',rig['manual_wheel_offsets_m'])
    if r.get('viewer_edits_applied'):add('viewer_edits','Ручная разметка поверхностей',r['viewer_edits_applied'][:10])
    if rig.get('door_glass_unresolved'):add('door_glass','Не подтверждена исходная привязка стекла к двери',rig['door_glass_unresolved'][:12])
    if not rig.get('source_nodes') or not rig.get('source_beams'):add('physics_source','Нет исходной сети узлов и балок')
    if not str(rig.get('mass_provenance','')).startswith('sum of literal'):add('mass','Масса кузова не подтверждена исходными узлами',rig.get('mass_provenance'))
    wheels={'FL','FR','RL','RR'}
    hubs=rig.get('wheel_provenance') or {};wheel=r.get('wheel_mesh') or {}
    if set(hubs)!=wheels or any('literal source hub' not in str(v) for v in hubs.values()):add('wheel_hubs','Не подтверждены четыре точки крепления колёс',hubs)
    if b'WHEL' not in chunks or not wheel.get('source_meshes') or wheel.get('procedural_tire',True):add('wheel_mesh','Нет полной исходной модели колеса с шиной')
    lamp=r.get('lamps') or {};omitted=lamp.get('omitted_glowmap_domains',[])
    if lamp.get('prop_optics'):
        add('lamp_prop_optics','Оптика задана источниками света без карты свечения. Совместимый режим приближённо привязывает свет к цветным участкам настоящих плафонов; строгий не выдаёт это за оригинал.',lamp['prop_optics'])
    missing_on=sorted({x['on_material'] for x in omitted if not x.get('on_material_available')})
    if lamp.get('projected_sources'):add('lamp_projection','Свет перенесён с реальных полигонов на видимые плафоны; рисунок растеризован, для стоп-сигналов используется покрытие треугольников',lamp['projected_sources'])
    if omitted:add('lamp_uv_unsupported','Некоторые исходные световые узоры нельзя перенести без UV-атласа или отсутствующей текстуры',[(x['material'],x.get('omission_reason')) for x in omitted])
    if missing_on:add('lamp_emission','В ZIP нет авторских материалов включённой оптики',missing_on)
    tuning=rig.get('source_wheel_tuning') or {};missing_tuning={}
    for side in sorted(wheels):
        proven=tuning.get(side,[]);needed=[]
        if not any(str(v).startswith('frictionCoef tire') for v in proven):needed.append('frictionCoef')
        if not any(str(v).startswith('brakeTorque ') for v in proven):needed.append('brakeTorque')
        if needed:missing_tuning[side]=needed
    if missing_tuning:add('wheel_tuning','Не подтверждены коэффициенты сцепления или тормоза исходных колёс',missing_tuning)
    drive=r.get('powertrain') or {}; flags=drive.get('source_flags') or 0
    lacking=[label for bit,label in [(1,'кривая момента'),(2,'передачи КПП'),(4,'главная пара'),(8,'диапазон оборотов'),(32,'привод')] if not flags&bit]
    if b'PWR1' not in chunks or lacking:add('drivetrain','Нет подтверждённых параметров трансмиссии',', '.join(lacking))
    mat=r.get('material') or {}
    missing=mat.get('missing_or_unreadable_textures') or []
    if mat.get('missing_uv'):add('texture_uv','У меша с текстурой нет UV-координат',mat['missing_uv'][:12])
    for name in set(mat.get('dae_fallback_materials',[]))-set((mat.get('resolved_materials') or {}).keys()):add('material','Не найден исходный материал',name)
    if missing:add('textures','Не найдены или не читаются текстуры',missing[:12])
    approx=[x for x in mat.get('approximations',[]) if any(s in str(x).lower() for s in ('missing local base color','palette unavailable','unresolved'))]
    if approx:add('palette','Исходный цвет заменён приближением',approx[:12])
    for text in r.get('warnings',[]):
        if any(s in str(text).lower() for s in ('invalid/dynamic node','unsupported non-triangle collada','unresolved; runtime brake fallback')):add('unresolved','Пропущены исходные данные',text)
    return found


def dependency_report(r):
    """Retain exact evidence even when strict mode refuses to emit a package.
    Folder hints are from authored paths, never guesses based on part names."""
    import urllib.parse
    from collections import defaultdict
    mat=r.get('material') or {};sel=r.get('selection') or {}
    missing=mat.get('missing_or_unreadable_textures') or []
    grouped=defaultdict(set)
    for raw in missing:
        if not isinstance(raw,str):continue
        try:parts=urllib.parse.unquote(raw,errors='strict').replace('\\','/').lstrip('/').split('/')
        except UnicodeError:continue
        if any(p in ('','.', '..') or ':' in p for p in parts):continue
        if len(parts)>=3 and parts[0].casefold()=='vehicles':
            grouped['/'.join(parts[:2])+'/'].add(raw)
        elif len(parts)>=2 and parts[0].casefold()=='art':
            grouped['art/'].add(raw)
    vehicle=str(r.get('vehicle','')).casefold()
    hints=[]
    for folder,refs in sorted(grouped.items()):
        model=folder.strip('/').split('/')[-1]
        external=model.casefold()!=vehicle
        archive_hint=model+'.zip' if folder.lower().startswith('vehicles/') and external else None
        hints.append({'required_folder':folder,'local_archive_hint':archive_hint,'note':'Проверь свой ZIP с этим точным путём; имя архива только подсказка.' if archive_hint else 'Проверь наличие исходных файлов по этому пути.','references':sorted(refs)})
    return {'missing_selected_parts':sel.get('missing_parts',[]),'missing_flex_meshes':sel.get('missing_flex_meshes',[]),'unsupported_thrusters':sel.get('unsupported_thrusters',[]),
            'jbeam_errors':sel.get('jbeam_errors',[]),'missing_textures':missing,'missing_uv':mat.get('missing_uv',[]),
            'cooked_texture_aliases':mat.get('cooked_texture_aliases',[]),'local_archive_hints':hints,
            'powertrain_source_flags':(r.get('powertrain') or {}).get('source_flags',0),
            'final_drive':(r.get('powertrain') or {}).get('final_drive'),
            'final_drive_provenance':(r.get('powertrain') or {}).get('final_drive_provenance'),
            'final_drive_paths':(r.get('powertrain') or {}).get('final_drive_paths',{}),
            'wheel_mesh':r.get('wheel_mesh'),'source_fit_metadata':(r.get('rig') or {}).get('source_fit_metadata')}
