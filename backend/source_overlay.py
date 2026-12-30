"""Read-only, bounded common-asset overlay; the primary ZIP defines the car."""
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
        base,_=ap.find_vehicle(root,files,vehicle)
        aliases=[];total=info['expanded_size'];num=info['entries'];providers=[]
        paths={}
        def register_case(parts):
            for i in range(1,len(parts)+1):
                prefix=tuple(parts[:i]);key=tuple(unicodedata.normalize('NFC',x).casefold() for x in prefix)
                if key in paths and paths[key]!=prefix:raise ValueError('Несовместимый регистр имён у ресурсов: '+'/'.join(prefix))
                paths[key]=prefix
        for p in files:register_case(p.relative_to(root).parts)
        try:
            for dep in deps:
                droot,dfiles,dinfo=stack.enter_context(ap.input_tree(dep))
                total+=dinfo['expanded_size'];num+=dinfo['entries']
                if total>ap.MAX_TOTAL or num>ap.MAX_FILES:raise ValueError('Суммарный лимит ресурсов ZIP превышен')
                amount=0
                for other in dfiles:
                    rel=other.relative_to(droot).parts;low=[x.casefold() for x in rel]
                    pos=next((i for i in range(len(rel)-1) if low[i]=='art' or low[i:i+2]==['vehicles','common']),None)
                    if pos is None:continue
                    dest=base.joinpath(*rel[pos:]);register_case(dest.relative_to(root).parts)
                    q=wa.entry(other)
                    if q is None:raise ValueError('Нужны ZIP-архивы исходных ресурсов')
                    if dest.exists():
                        if not dest.is_file() or wa.data_size(dest)!=wa.data_size(other) or wa.hash_data(dest)!=wa.hash_data(other):raise ValueError('Разные файлы по одному пути ресурсов: '+dest.relative_to(base).as_posix())
                    else:
                        dest.parent.mkdir(parents=True,exist_ok=True);dest.touch(exist_ok=False)
                        ws.entries[dest]=q[1];wa.aliases[dest]=q;aliases.append(dest)
                    amount+=1
                if not amount:raise ValueError('В дополнительном ZIP нет файлов в vehicles/common/ или art/. Сохрани исходные пути.')
                providers.append({'common_asset_files':amount})
            yield root,ws.files,{**info,'local_asset_zips':providers}
        finally:
            for dest in aliases:
                ws.entries.pop(dest,None);wa.aliases.pop(dest,None)
