"""Selective data-only COLLADA stream for local browser memory budget.
Indexes geometry and visual-node IDs once per archive, drops unused geometry
while parsing selected configurations, preserves source scene/material metadata.
"""
from pathlib import Path
from lxml import etree as ET
from web_archive import open_data,data_size
import collections,copy,zlib
_INDEX=collections.OrderedDict()
_FRAGMENTS=collections.OrderedDict();_FRAGMENT_BYTES=0
MAX_INDEX=64
MAX_FRAGMENTS=96*1024*1024
_TAGS=('{*}geometry','{*}node','{*}library_animations','{*}library_controllers')
def clear_index():
    global _FRAGMENT_BYTES
    _INDEX.clear();_FRAGMENTS.clear();_FRAGMENT_BYTES=0

def _store_fragment(key,el):
    global _FRAGMENT_BYTES
    id=el.get('id');k=(key,id)
    if not id or k in _FRAGMENTS:return
    # The compressed XML fragment is an exact source, not a resampled mesh.
    # Bound temporary expansion and cache RAM, evict least-recently-used data.
    estimate=sum(len(x.text or '')+len(x.tail or '')+128 for x in el.iter())
    if estimate>48*1024*1024:return
    raw=ET.tostring(el,encoding='UTF-8',with_tail=False)
    if len(raw)>48*1024*1024:return
    packed=zlib.compress(raw,1)
    if len(packed)>MAX_FRAGMENTS:return
    _FRAGMENTS[k]=packed;_FRAGMENT_BYTES+=len(packed)
    while _FRAGMENT_BYTES>MAX_FRAGMENTS or len(_FRAGMENTS)>2500:
        _,old=_FRAGMENTS.popitem(last=False);_FRAGMENT_BYTES-=len(old)

def _cached_root(key,keep,ids,metadata):
    if not all((key,id) in _FRAGMENTS for id in keep):return None
    # All scene nodes/transforms and material/image/effect metadata remained in
    # the index. Reconstruct the selected authentic geometries in source order.
    root=copy.deepcopy(metadata);ns=('{'+root.nsmap.get(None)+'}') if root.nsmap.get(None) else ''
    library=root.find(ns+'library_geometries')
    if library is None:return None
    for id,_ in ids:
        if id not in keep:continue
        k=(key,id);_FRAGMENTS.move_to_end(k)
        library.append(ET.fromstring(zlib.decompress(_FRAGMENTS[k]),ET.XMLParser(huge_tree=True,resolve_entities=False,no_network=True,load_dtd=False)))
    return root

class CheckedReader:
    def __init__(self,source):self.source=source;self.tail=b''
    def read(self,n=-1):
        data=self.source.read(n)
        if data:
            # Include UTF16/32 interleaved declaration bytes, and chunk boundaries.
            q=(self.tail+data).upper().replace(b'\x00',b'')
            if b'<!DOCTYPE' in q or b'<!ENTITY' in q:raise ValueError('DOCTYPE/entities not accepted')
            self.tail=(self.tail+data)[-128:]
        return data

def _parse_index(path):
    ids=[];nodes=collections.defaultdict(set);count=0;discard=[]
    with open_data(path) as source:
        ctx=ET.iterparse(CheckedReader(source),events=('end',),tag=_TAGS,huge_tree=True,resolve_entities=False,no_network=True,load_dtd=False)
        for _,el in ctx:
            kind=el.tag.split('}')[-1]
            if kind=='geometry':
                ids.append((el.get('id'),el.get('name') or ''))
                if len(ids)>20000:raise ValueError('DAE geometry count cap')
            elif kind=='node':
                count+=1
                if count>50000:raise ValueError('COLLADA scene size cap')
                urls=[i.get('url','')[1:] for i in el.findall('{*}instance_geometry') if i.get('url','').startswith('#')]
                for key in (el.get('name') or '',el.get('id') or ''):
                    if key:nodes[key].update(urls)
            # Keep visual hierarchy and transforms in the compact metadata
            # tree. Static source parser never reads animation/controller geometry.
            if kind!='node':
                # lxml can still own the current node/parent while yielding
                # end events. Clear its payload now, unlink the lightweight
                # placeholder only after the parser has completed.
                el.clear(keep_tail=True);discard.append(el)
        root=ctx.root
    for el in discard:
        parent=el.getparent()
        if parent is not None:parent.remove(el)
    if root.tag.split('}')[-1]!='COLLADA':raise ValueError('not COLLADA')
    if len({i for i,n in ids if i})!=sum(bool(i) for i,n in ids):raise ValueError('Duplicate DAE geometry IDs')
    return ids,dict(nodes),root

def _index(path):
    # Source zip handle is read-only and its staging root unique; for direct
    # local folder inputs also tie the cache to size and mtime.
    p=Path(path).resolve();key=(str(p),data_size(p),p.stat().st_mtime_ns)
    if key in _INDEX:
        _INDEX.move_to_end(key);return key,_INDEX[key]
    result=_parse_index(p);_INDEX[key]=result
    while len(_INDEX)>MAX_INDEX:_INDEX.popitem(last=False)
    return key,result

def selected_root(path,selected,seen):
    if not selected:
        with open_data(path) as source:
            root=ET.parse(CheckedReader(source),ET.XMLParser(huge_tree=True,resolve_entities=False,no_network=True,load_dtd=False)).getroot()
        return root,True
    key,(ids,nodes,metadata)=_index(path)
    # Match the same exact case-sensitive scene node/geometry identifiers as
    # AutoPort's read_dae walk; no fuzzy names, no geometry substitutions.
    wanted=set(selected)-set(seen)
    keep={i for i,n in ids if i and (i in wanted or n in wanted)}
    for k in wanted:keep.update(nodes.get(k,()))
    if not keep:return metadata,False
    cached=_cached_root(key,keep,ids,metadata)
    if cached is not None:return cached,True
    discard=[]
    with open_data(path) as source:
        ctx=ET.iterparse(CheckedReader(source),events=('end',),tag=('{*}geometry','{*}library_animations','{*}library_controllers'),huge_tree=True,resolve_entities=False,no_network=True,load_dtd=False)
        for _,el in ctx:
            kind=el.tag.split('}')[-1]
            if kind=='geometry' and el.get('id') in keep:
                _store_fragment(key,el);continue
            el.clear(keep_tail=True);discard.append(el)
        root=ctx.root
    for el in discard:
        parent=el.getparent()
        if parent is not None:parent.remove(el)
    return root,True
