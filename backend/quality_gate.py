"""Conservative evidence gate independent of SSPK integrity/CRC checks."""
def issues(r,chunks):
    found=[]
    def add(code,title,detail=''):
        found.append(dict(code=code,message=title,detail=str(detail)[:900]))
    sel=r.get('selection') or {}
    for key,title in [('missing_parts','В ZIP нет выбранной детали JBeam'),('missing_flex_meshes','В ZIP нет выбранного меша кузова'),('jbeam_errors','Не прочитан исходный JBeam')]:
        if sel.get(key):add(key,title,sel[key][:12])
    rig=(r.get('rig') or {}).get('source_fit_metadata') or {}
    if not rig.get('source_nodes') or not rig.get('source_beams'):add('physics_source','Нет исходной сети узлов и балок')
    if not str(rig.get('mass_provenance','')).startswith('sum of literal'):add('mass','Масса кузова не подтверждена исходными узлами',rig.get('mass_provenance'))
    wheels={'FL','FR','RL','RR'}
    hubs=rig.get('wheel_provenance') or {};wheel=r.get('wheel_mesh') or {}
    if set(hubs)!=wheels or any('literal source hub' not in str(v) for v in hubs.values()):add('wheel_hubs','Не подтверждены четыре точки крепления колёс',hubs)
    if b'WHEL' not in chunks or not wheel.get('source_meshes') or wheel.get('procedural_tire',True):add('wheel_mesh','Нет полной исходной модели колеса с шиной')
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
