"""Private archive view: validate centrally, index empty paths, stream local data.
It never expands the original ZIP to Emscripten MEMFS. Native use in QA has
the same access path; source bytes stay in a read-only ZIP handle.
"""
from pathlib import Path
import contextlib,hashlib,io,zipfile
from dataclasses import dataclass

@dataclass
class Workspace:
    root: Path
    archive: object
    entries: dict
    report: dict
    @property
    def files(self):return sorted(self.entries,key=lambda p:p.as_posix().casefold())
_active={}
aliases={}
def is_alias(path):return Path(path).resolve() in aliases

def register(root,source,entries,report):
    root=Path(root).resolve()
    if root in _active:raise ValueError('Workspace already active')
    # The converter has already checked every raw path, size, collision,
    # symlink flag, compression ratio, and path boundary. Keep exact ZipInfo.
    z=zipfile.ZipFile(source)
    try:
        table={Path(p).resolve():z.getinfo(name) for p,name in entries}
        _active[root]=Workspace(root,z,table,report)
    except BaseException:
        z.close();raise
def cached_tree(root):
    return _active.get(Path(root).resolve())
def unregister(root):
    ws=_active.pop(Path(root).resolve(),None)
    if ws:
        ws.archive.close()
        import sys
        stream=sys.modules.get('dae_stream')
        if stream:stream.clear_index()
        lod=sys.modules.get('autoport_lod')
        if lod:lod.clear_job_cache()
        ap=sys.modules.get('autoport')
        if ap:ap.clear_parts_cache()
def entry(path):
    p=Path(path).resolve()
    if p in aliases:return aliases[p]
    for ws in _active.values():
        if p in ws.entries:return ws,ws.entries[p]
    return None
def data_size(path):
    q=entry(path)
    return int(q[1].file_size) if q else Path(path).stat().st_size
def open_data(path):
    q=entry(path)
    return q[0].archive.open(q[1],'r') if q else Path(path).open('rb')
def read_data(path):
    size=data_size(path)
    with open_data(path) as f:b=f.read(size+1)
    if len(b)!=size:raise ValueError('Source file size changed / invalid ZIP')
    return b
def read_text_data(path,encoding='utf-8-sig',errors='strict'):
    return read_data(path).decode(encoding,errors)
def hash_data(path):
    h=hashlib.sha256()
    with open_data(path) as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()
