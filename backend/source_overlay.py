"""Read-only, bounded local asset overlay; the primary ZIP defines the car."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import unicodedata
import web_archive as wa
import autoport as ap

@contextmanager
def input_with_assets(source, dependencies, vehicle):
    deps=list(dependencies or [])
    if len(deps)>4:raise ValueError('Не более четырёх дополнительных ZIP')
    with ExitStack() as stack:
        root,files,info=stack.enter_context(ap.input_tree(source))
        if not deps:
            yield root,files,info;return
        if not vehicle and len(ap.vehicle_candidates(root,files))!=1:
            yield root,files,info;return  # Caller requests the vehicle catalog first.
        ws=wa.cached_tree(root)
        if ws is None:raise ValueError('Для подключения дополнительных ресурсов нужен основной ZIP, не папка')
        base,primary_vehicle=ap.find_vehicle(root,files,vehicle)
        aliases=[];total=info['expanded_size'];num=info['entries'];providers=[]
        paths={}
        def register_case(parts):
            # Each individual ZIP already rejects case collisions. Across
            # archives, normalize a case-insensitive path to the established
            # spelling and then verify the actual contents on file conflict.
            result=[]
            for piece in parts:
                result.append(piece);prefix=tuple(result)
                key=tuple(unicodedata.normalize('NFC',x).casefold() for x in prefix)
                if key in paths:result=list(paths[key])
                else:paths[key]=prefix
            return tuple(result)
        for p in files:register_case(p.relative_to(root).parts)
        try:
            for dep in deps:
                droot,dfiles,dinfo=stack.enter_context(ap.input_tree(dep))
                total+=dinfo['expanded_size'];num+=dinfo['entries']
                if total>ap.MAX_TOTAL or num>ap.MAX_FILES:raise ValueError('Суммарный лимит ресурсов ZIP превышен')
                amount=0
                for other in dfiles:
                    rel=other.relative_to(droot).parts;low=[x.casefold() for x in rel]
                    pos=next((i for i in range(len(rel)-1) if low[i]=='art' or (low[i]=='vehicles' and i+2<len(rel))),None)
                    if pos is None:continue
                    sub=rel[pos:];lower=low[pos:];suffix=other.suffix.casefold()
                    # Additional archives contain only resources, never a new
                    # selectable vehicle, vehicle metadata, configuration or
                    # executable. Never overlay the primary selected car data.
                    if lower[0]=='vehicles' and lower[1]==primary_vehicle.name.casefold():
                        if lower[1]!='common':continue
                    allowed=suffix in ('.jbeam','.dae','.dts','.png','.jpg','.jpeg','.dds','.tga','.bmp','.webp','.wav','.ogg') or other.name.casefold().endswith('.materials.json') or other.name.casefold() in ('materials.json','materials.cs')
                    if not allowed:continue
                    dest=root.joinpath(*register_case(base.joinpath(*sub).relative_to(root).parts))
                    q=wa.entry(other)
                    if q is None:raise ValueError('Нужны ZIP-архивы исходных ресурсов')
                    if dest.exists():
                        if not dest.is_file() or wa.data_size(dest)!=wa.data_size(other) or wa.hash_data(dest)!=wa.hash_data(other):raise ValueError('Разные файлы по одному пути ресурсов: '+dest.relative_to(base).as_posix())
                    else:
                        dest.parent.mkdir(parents=True,exist_ok=True);dest.touch(exist_ok=False)
                        ws.entries[dest]=q[1];wa.aliases[dest]=q;aliases.append(dest)
                    amount+=1
                if not amount:raise ValueError('В дополнительном ZIP нет поддерживаемых ресурсов в vehicles/<папка>/ или art/. Сохрани исходные пути.')
                providers.append({'asset_files':amount})
            yield root,ws.files,{**info,'local_asset_zips':providers}
        finally:
            for dest in aliases:
                ws.entries.pop(dest,None);wa.aliases.pop(dest,None)
