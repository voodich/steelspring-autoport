"""Static local BeamNG/COLLADA material adapter for SCAR v1 RGB.

No shaders, scripts, remote paths or external game data are executed/read.
Color maps are authored sRGB/display RGB; scalar masks stay raw data.
Blend/multiply RGB in linear-light and encode for the current untextured GLES
renderer (which consumes display RGB directly). No claim of PBR equivalence.
"""
from __future__ import annotations
from dataclasses import dataclass
import collections,math,pathlib,re,urllib.parse
import numpy as np
from web_archive import open_data,data_size,read_text_data
from PIL import Image,ImageFile
Image.MAX_IMAGE_PIXELS=64*1024*1024
ImageFile.LOAD_TRUNCATED_IMAGES=False
TEXTURE_SUFFIX={'.png','.jpg','.jpeg','.dds','.tga','.bmp','.webp'}
COLOR_KEYS=('baseColorMap','diffuseMap')
USED_MAPS=('baseColorMap','diffuseMap','colorPaletteMap','opacityMap','detailMap')
ALL_MAPS=USED_MAPS+('normalMap','roughnessMap','metallicMap','ambientOcclusionMap','clearCoatMap')
WHITE=np.ones(3,'f4')
def srgb_to_linear(v):
    v=np.asarray(v,dtype='f4').clip(0,1)
    return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4).astype('f4')
def linear_to_srgb(v):
    v=np.asarray(v,dtype='f4').clip(0,1)
    return np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055).astype('f4')
SRGB8=srgb_to_linear(np.arange(256,dtype='f4')/255)
def _number(value,default=1.):
    return float(value) if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) else float(default)
def _alias(s):return s.casefold().strip() if isinstance(s,str) else ''
def _reparse(p):
    try:return p.is_symlink() or (hasattr(p,'is_junction') and p.is_junction())
    except OSError:return True
def _case_path_result(root,parts):
    """Distinguish absent references from invalid paths. Only absence permits an alias."""
    p=root
    for part in parts:
        q=p/part
        try:
            if not p.is_dir():return 'invalid',None
            if not q.exists():
                if _reparse(q):return 'invalid',None
                found=[x for x in p.iterdir() if x.name.casefold()==part.casefold()]
                if len(found)>1:return 'invalid',None
                if not found:return 'absent',None
                q=found[0]
            if _reparse(q):return 'invalid',None
            p=q
        except (OSError,ValueError):return 'invalid',None
    try:
        q=p.resolve(strict=True)
        if q.is_relative_to(root) and q.is_file() and q.suffix.casefold() in TEXTURE_SUFFIX and data_size(q)<=64*1024*1024:
            return 'valid',q
    except (OSError,ValueError):pass
    return 'invalid',None

def _inside_case_path(root,parts):
    return _case_path_result(root,parts)[1]

def safe_texture_ref(raw,source_root,vehicle_dir,base_dir=None):
    if not isinstance(raw,str) or not raw or len(raw)>1024:return None
    try:raw=urllib.parse.unquote(raw,errors='strict').replace('\\','/')
    except (UnicodeError,ValueError):return None
    if ':' in raw or raw.startswith('//') or '\0' in raw:return None
    parts=raw.lstrip('/').split('/')
    if any(p in ('','.', '..') for p in parts):return None
    src=pathlib.Path(source_root).resolve();v=pathlib.Path(vehicle_dir).resolve()
    if not v.is_relative_to(src):return None
    options=[]
    if not raw.startswith('/'):
        if base_dir is not None:
            base=pathlib.Path(base_dir).resolve()
            if base.is_relative_to(src):options.append((*base.relative_to(src).parts,*parts))
        options.append((*v.relative_to(src).parts,*parts))
    options.append(tuple(parts))
    if len(parts)>=3 and parts[0].casefold()=='vehicles' and parts[1].casefold()==v.name.casefold():options.append((*v.relative_to(src).parts,*parts[2:]))
    options=list(dict.fromkeys(options))
    # Prefer authored PNG everywhere (including the existing vehicle-relative
    # fallback). Never let a cooked file shadow the original PNG, even if the
    # authored file exists but cannot be decoded. Exact references only.
    for opt in options:
        status,q=_case_path_result(src,opt)
        if status=='valid':return q
        if status=='invalid':return None
    if pathlib.PurePosixPath(parts[-1]).suffix.casefold()!='.png':return None
    # BeamNG cooked assets keep the complete stem: x.color.png -> x.color.dds;
    # x.data.png -> x.data.dds. No extension search, directory search or fuzzy names.
    matches=set()
    for opt in options:
        alt=(*opt[:-1],opt[-1][:-4]+'.dds')
        status,q=_case_path_result(src,alt)
        if status=='invalid':return None
        if q is not None:matches.add(q)
    if len(matches)==1:return next(iter(matches))
    return None

def _cooked_alias(raw,path):
    try:
        name=pathlib.PurePosixPath(urllib.parse.unquote(raw,errors='strict').replace('\\','/')).name
        return name.casefold().endswith('.png') and path.name.casefold()==name[:-4].casefold()+'.dds'
    except (UnicodeError,ValueError,TypeError):return False

@dataclass(frozen=True)
class _Candidate:
    key:str
    mat:dict
    file:pathlib.Path
    aliases:tuple
# Legacy Torque material declarations are data only. No script evaluation,
# includes, inheritance, function calls, interpolation or arbitrary file access.
def literal_torque_materials(file):
    if file.name.casefold()!='materials.cs' or data_size(file)>2*1024*1024:return {}
    t=read_text_data(file,'utf-8-sig',errors='replace')
    t=re.sub(r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*[\s\S]*?\*/',lambda m:m[0] if m[0][0]=='"' else ' ',t)
    out={}
    dec=r'\b(?:singleton|new)\s+Material\s*\(\s*([a-zA-Z_][\w.:\-]{0,127})\s*\)\s*\{([^{}]{0,65536})\}\s*;'
    for k,s in re.findall(dec,t,re.I):
        st=[{} for _ in range(4)];mat={'Stages':st}
        for entry in s.split(';'):
            m=re.fullmatch(r'\s*(\w+)(?:\[(\d)\])?\s*=\s*"([^"\\$\x00-\x1f]{1,512})"\s*',entry)
            if not m:continue
            key,idx,v=m.groups()
            if key=='mapTo' and idx is None:mat[key]=v;continue
            i=int(idx or 0)
            if i>=4:continue
            if key in ('emissive','glow'):
                if v.casefold() in ('1','true','0','false'):st[i][key]=v.casefold() in ('1','true')
            elif key in ('diffuseMap','baseColorMap','opacityMap','emissiveMap'):
                st[i][key]=v
            elif key in ('emissiveFactor','baseColorFactor','diffuseColor'):
                try:ns=list(map(float,v.split()))
                except ValueError:continue
                if len(ns) in (3,4) and all(math.isfinite(n) for n in ns):st[i][key]=ns
        if any(st):out[k]=mat
    return out

def _stages(mat):
    raw=mat.get('Stages')
    if not isinstance(raw,list):raw=[mat] if isinstance(mat,dict) else []
    count=mat.get('activeLayers')
    if isinstance(count,int) and not isinstance(count,bool) and 1<=count<=4:return [v if isinstance(v,dict) else {} for v in raw[:count]] or [{}]
    stages=[v for v in raw[:4] if isinstance(v,dict) and any(x is not None for x in v.values())]
    return stages or [{}]
def _map(stage,*keys):
    for k in keys:
        v=stage.get(k)
        if isinstance(v,str) and v.strip():return v
    return None

class MaterialPalette:
    def __init__(self,source_root,vehicle_dir,material_files,config,info,load_relaxed):
        self.root=pathlib.Path(source_root).resolve();self.vehicle=pathlib.Path(vehicle_dir).resolve()
        self.index=collections.defaultdict(list);self.variants=collections.defaultdict(list)
        self.mat={};self.resolved={};self.paths={};self.dae={}
        self.cache=collections.OrderedDict();self.cache_bytes=0
        self.missing_uv=set();self.sampled=set();self.missing=set();self.solid=set();self.fallback=set();self.paint_used=set()
        self.detail_used=set();self.glass_used=set();self.alpha_used=set();self.approximations=set();self.omitted=set()
        self.texture_sources={};self.cooked_texture_aliases={};self.material_sources={};self.stats={};self._textured={}
        parts=config.get('parts',{})
        self.skin_slots={_alias(k):_alias(v) for k,v in parts.items() if isinstance(v,str) and isinstance(k,str) and k.casefold().startswith('skin') and v} if isinstance(parts,dict) else {}
        self.skin_values=set(self.skin_slots.values())
        self.paints=[]
        cp=config.get('paints',[])
        named=info.get('paints',{}) if isinstance(info,dict) else {}
        if not isinstance(named,dict):named={}
        for i in range(3):
            p=cp[i] if isinstance(cp,list) and i<len(cp) else None
            if not isinstance(p,dict):p=named.get(info.get(f'defaultPaintName{i+1}',''),{}) if isinstance(info,dict) else {}
            f=p.get('baseColor',[.65,.65,.65,1]) if isinstance(p,dict) else [.65,.65,.65,1]
            self.paints.append(self.valid_color(f,[.65,.65,.65]))
        self.paint_linear=srgb_to_linear(self.paints)
        for file in material_files:
            file=pathlib.Path(file).resolve()
            if not file.is_relative_to(self.root):continue
            try:options=literal_torque_materials(file) if file.suffix.casefold()=='.cs' else load_relaxed(file)
            except Exception:continue
            if not isinstance(options,dict):continue
            for key,mat in options.items():
                if not isinstance(key,str) or not isinstance(mat,dict):continue
                aliases=tuple(dict.fromkeys(x for x in (_alias(key),_alias(mat.get('name')),_alias(mat.get('mapTo'))) if x and x!='unmapped'))
                if not aliases:continue
                c=_Candidate(key,mat,file,aliases)
                for alias in aliases:
                    self.index[alias].append(c);self.mat[alias]=mat
                    q=re.fullmatch(r'(.+)\.(skin[^.]*)\.(.+)',alias)
                    if q:self.variants[q.group(1)].append((q.group(2),q.group(3),c))
    @staticmethod
    def valid_color(f,default):
        try:
            a=np.asarray(f[:3],dtype='f4')
            if a.shape==(3,) and np.isfinite(a).all():return a.clip(0,1)
        except (ValueError,TypeError,IndexError):pass
        return np.asarray(default,dtype='f4').clip(0,1)
    def _path(self,raw,base=None):
        if not isinstance(raw,str) or not raw:return None
        key=(raw,str(base or ''))
        if key not in self.paths:self.paths[key]=safe_texture_ref(raw,self.root,self.vehicle,base)
        return self.paths[key]
    def _rank(self,c,name):
        refs=[v for s in _stages(c.mat) for k in USED_MAPS for v in (s.get(k),) if isinstance(v,str) and v]
        # Local texture availability resolves duplicate material IDs before
        # alphabetical file order. Do not select an unresolvable duplicate.
        present=sum(self._path(v,c.file.parent) is not None for v in refs)
        missing=len(refs)-present
        return (int(c.file.suffix.casefold()!='.cs'),int(missing==0),int(c.file.is_relative_to(self.vehicle)),present,-missing,
                int(_alias(c.mat.get('mapTo'))==name),len(_stages(c.mat)),c.file.as_posix().casefold(),c.key.casefold())
    def _resolve(self,name):
        key=_alias(name)
        if key in self.resolved:return self.resolved[key]
        candidates=[]
        for slot,suffix,c in self.variants.get(key,[]):
            selected=self.skin_slots.get(slot)
            if not selected:continue
            score=100 if selected==suffix else 80 if selected.endswith('_'+suffix) else 60 if suffix.endswith('_'+selected) else 0
            if score:candidates.append((score,c))
        if candidates:
            highest=max(s for s,c in candidates);pool=[c for s,c in candidates if s==highest]
        else:pool=self.index.get(key,[])
        c=max(pool,key=lambda a:self._rank(a,key)) if pool else None
        self.resolved[key]=c
        return c
    def matdef(self,name):
        c=self._resolve(name)
        return (c.mat,_stages(c.mat)[0]) if c else ({},{})
    def register_dae_materials(self,root,ns,path):
        """Read only COLLADA profile_COMMON diffuse map/factor references."""
        get=lambda e,q:e.findtext(ns+q)
        images={}
        for e in root.findall('.//'+ns+'library_images/'+ns+'image'):
            ref=e.findtext(ns+'init_from')
            if isinstance(ref,str) and ref.strip():images[e.get('id')]=ref.strip()
        effects={e.get('id'):e for e in root.findall('.//'+ns+'library_effects/'+ns+'effect')}
        for mat in root.findall('.//'+ns+'library_materials/'+ns+'material'):
            effect=mat.find(ns+'instance_effect')
            url=effect.get('url','') if effect is not None else ''
            if not url.startswith('#'):continue
            ef=effects.get(url[1:])
            if ef is None:continue
            profile=ef.find(ns+'profile_COMMON')
            if profile is None:continue
            diffuse=profile.find('.//'+ns+'diffuse')
            if diffuse is None:continue
            fallback={}
            color=diffuse.find(ns+'color')
            if color is not None:
                a=np.fromstring(color.text or '',sep=' ',dtype='f4')
                if len(a)>=3 and np.isfinite(a[:3]).all():fallback['baseColorFactor']=a[:4].clip(0,1).tolist()
            tex=diffuse.find(ns+'texture')
            if tex is not None:
                sid=tex.get('texture','')
                params={x.get('sid'):x for x in profile.findall(ns+'newparam')}
                sampler=params.get(sid);surface_id=sampler.findtext(ns+'sampler2D/'+ns+'source') if sampler is not None else ''
                surface=params.get(surface_id);img=surface.findtext(ns+'surface/'+ns+'init_from') if surface is not None else ''
                if img in images:fallback['baseColorMap']=images[img]
            if not fallback:continue
            for alias in (_alias(mat.get('name')),_alias(mat.get('id'))):
                if alias:self.dae[alias]=(fallback,pathlib.Path(path).parent);self._textured.pop(alias,None)
    def texture(self,raw,base=None):
        if not isinstance(raw,str) or not raw:return None
        p=self._path(raw,base)
        if p is None:self.missing.add(raw);return None
        cooked=_cooked_alias(raw,p)
        # Prevent a renamed PNG (or other file) posing as cooked DDS. Decoder
        # type and complete load still validated below, including DDS BC formats.
        if cooked:
            try:
                with open_data(p) as source:
                    if source.read(4)!=b'DDS ':raise ValueError('not a DDS file')
            except (OSError,ValueError):
                self.missing.add(raw);return None
        if p in self.cache:
            self.cache.move_to_end(p);a=self.cache[p]
        else:
            a=None
            try:
                with open_data(p) as source, Image.open(source) as im:
                    if cooked and im.format!='DDS':raise ValueError('Cooked asset is not a DDS image')
                    if not (0<im.width*im.height<=64*1024*1024):raise ValueError('image size cap')
                    # RGBA is important: source alpha masks must not become RGB-only.
                    im=im.convert('RGBA');im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
                    a=np.asarray(im,dtype='u1').copy()
            except (OSError,ValueError,Image.DecompressionBombError):a=None
            self.cache[p]=a
            if a is not None:self.cache_bytes+=a.nbytes
            while self.cache_bytes>80*1024*1024 and len(self.cache)>1:
                _,old=self.cache.popitem(last=False)
                if old is not None:self.cache_bytes-=old.nbytes
        if a is None:self.missing.add(raw)
        else:
            self.sampled.add(raw)
            self.texture_sources[raw]=p.relative_to(self.root).as_posix()
            if cooked:
                path=p.relative_to(self.root).as_posix()
                self.cooked_texture_aliases[(raw,path)]={'reference':raw,'resolved':path,'rule':'exact-stem cooked DDS, original PNG absent, DDS decoder checked'}
        return a
    @staticmethod
    def sample(img,U,*,linear_rgb=False):
        h,w=img.shape[:2];U=np.asarray(U,dtype='f4')
        x=np.mod(U[:,0],1)*w-.5;y=np.mod(1-U[:,1],1)*h-.5
        xi=np.floor(x).astype('i8');yi=np.floor(y).astype('i8')
        dx=(x-xi).astype('f4')[:,None];dy=(y-yi).astype('f4')[:,None]
        def px(y,x):
            a=img[y%h,x%w]
            if linear_rgb:return SRGB8[a[...,:3]]
            return a.astype('f4')/255
        return ((px(yi,xi)*(1-dx)+px(yi,xi+1)*dx)*(1-dy)+(px(yi+1,xi)*(1-dx)+px(yi+1,xi+1)*dx)*dy).astype('f4')
    def _constant(self,name,mat,stage,fallback):
        l=(_alias(name)+' '+_alias(mat.get('name')))
        if _number(stage.get('metallicFactor'),0)>.5 and 'chrome' in l and not any(x in l for x in ('black','carbon')):
            self.approximations.add('Opaque metallic chrome proxy: '+name);return np.array([.78,.80,.83],'f4')
        if any(x in l for x in ('rubber','tire','tyre','blackplastic','plastic_black')):return np.array([.11,.115,.12],'f4')
        if 'mirror' in l and 'glass' in l:
            self.approximations.add('Opaque reflective mirror proxy: '+name);return np.array([.64,.72,.75],'f4')
        # A defined PBR material without a color factor has white base color.
        return WHITE if mat else self.valid_color(fallback,[.58,.58,.58])
    @staticmethod
    def _paint_index(name,raw):
        l=(_alias(name)+' '+_alias(raw))
        if re.search(r'(?:^|[_ .-])(3rd|third|paint3|maskb|tertiary)(?:$|[_ .-])',l):return 2
        if re.search(r'(?:^|[_ .-])(2nd|second|paint2|maskg|secondary)(?:$|[_ .-])',l):return 1
        return 0
    @staticmethod
    def _paint_name(name):
        return bool(re.search(r'(^|[_ .-])paint([_ .-]|$)|bodypaint|bodycolour|body_color',_alias(name)))
    def _mask(self,raw,U,base):
        im=self.texture(raw,base) if U is not None else None
        return self.sample(im,U) if im is not None else None
    def _stage_color(self,stage,mat,name,U,base,fallback,count,implicit=False):
        color_ref=_map(stage,*COLOR_KEYS);detail_ref=_map(stage,'detailMap')
        tex=self.texture(color_ref,base) if color_ref and U is not None else None
        detail=self.texture(detail_ref,base) if detail_ref and U is not None else None
        declared=stage.get('baseColorFactor',stage.get('diffuseColor'))
        explicit=isinstance(declared,(tuple,list,np.ndarray))
        factor=self.valid_color(declared,WHITE) if explicit else WHITE
        if tex is None and detail is None and not explicit and not implicit and not _map(stage,'colorPaletteMap') and not stage.get('instanceDiffuse'):
            factor=self._constant(name,mat,stage,fallback)
        if color_ref and tex is None and not explicit and not implicit:
            self.approximations.add('Missing local base color: '+name)
            factor=self.valid_color(fallback,[.58,.58,.58])
        result=np.broadcast_to(srgb_to_linear(factor),(count,3)).copy()
        if tex is not None:result*=self.sample(tex,U,linear_rgb=True)
        if detail is not None:
            scale=stage.get('detailScale',[1,1])
            try:scale=np.asarray(scale[:2],'f4');assert scale.shape==(2,) and np.isfinite(scale).all();scale=np.clip(scale,.001,128)
            except (ValueError,TypeError,IndexError,AssertionError):scale=np.ones(2,'f4')
            dc=self.sample(detail,U*scale,linear_rgb=True)
            result*=dc if tex is None else np.clip(dc/max(float(srgb_to_linear(.5)),1e-6),0,2)
            self.detail_used.add(name)
        mask_ref=_map(stage,'colorPaletteMap')
        use_paint=bool(mask_ref or stage.get('instanceDiffuse') or implicit)
        coverage=np.ones((count,1),'f4')
        if use_paint:
            mask=self._mask(mask_ref,U,base) if mask_ref else None
            if mask is not None:
                w=mask[:,:3].clip(0,1);s=w.sum(1,keepdims=True)
                w=w/np.maximum(s,1);coverage=np.minimum(s,1)
                # RGB mask is data: channel selection is NOT gamma decoded.
                # Preserve unpainted region and blend paint colors in linear light.
                tint=(1-coverage)+w@self.paint_linear
            else:
                channel=self._paint_index(name,mask_ref);tint=self.paint_linear[channel]
                if mask_ref:self.approximations.add('Palette unavailable; explicit paint channel %d: %s'%(channel+1,name))
            result*=tint;self.paint_used.add(name)
        opacity=np.full((count,1),np.clip(_number(stage.get('opacityFactor'),1),0,1),'f4')
        om=self._mask(_map(stage,'opacityMap'),U,base)
        if om is not None:opacity*=om[:,0:1]
        if explicit and len(declared)>=4 and (mat.get('translucent') or mat.get('alphaTest')):
            opacity*=np.clip(_number(declared[3],1),0,1)
        if tex is not None and tex.shape[2]>=4 and (mat.get('translucent') or mat.get('alphaTest')):opacity*=self.sample(tex,U)[:,3:4]
        return result.clip(0,1),opacity,coverage,use_paint
    def _material(self,name,fallback):
        c=self._resolve(name)
        if c:
            mat=c.mat;stages=_stages(mat);base=c.file.parent
            self.material_sources[name]={'name':mat.get('name',c.key),'mapTo':mat.get('mapTo',c.key),'file':c.file.relative_to(self.root).as_posix(),'layers':len(stages)}
            return mat,stages,base
        d=self.dae.get(_alias(name))
        self.fallback.add(name)
        if d:
            st,base=d
            self.material_sources[name]={'name':name,'file':'COLLADA profile_COMMON','layers':1}
            return {},[st],base
        return {},[{'baseColorFactor':self.valid_color(fallback,[.58,.58,.58]).tolist()}],self.vehicle
    @staticmethod
    def _cabin_glass(name,mesh):
        l=_alias(name)+' '+_alias(mesh)
        return any(k in l for k in ('glass','windscreen','windshield','backlight','window')) and not any(k in l for k in ('headlight','taillight','brakelight','foglight','lamp','led','instrument','broken','damage','mirror','signal'))
    def colors(self,name,U,mesh,fallback,count):
        from autoport_optics import lamp_mesh
        assembly=lamp_mesh(mesh)
        authored=getattr(self,'lamp_off_sources',{}).get(name.casefold()) if assembly else None
        off=authored if authored and self._resolve(authored) else name
        mat,stages,base=self._material(off,fallback)
        if off!=name:self.material_sources[name]=dict(self.material_sources[off],glowMap_off=off)
        if U is not None:
            U=np.asarray(U,'f4')
            if U.ndim!=2 or len(U)!=count or U.shape[1]<2 or not np.isfinite(U).all():U=None
            else:U=U[:,:2]
        # Visit all declared color/opacity maps on the material actually used,
        # even if missing UV would otherwise short-circuit the sampling path.
        for stage in stages:
            for field in USED_MAPS:
                ref=_map(stage,field)
                if ref:
                    image=self.texture(ref,base)
                    if U is None and image is not None:self.missing_uv.add(name+': '+field+' ('+ref+')')
        explicit_paint=any(_map(s,'colorPaletteMap') or s.get('instanceDiffuse') for s in stages) or bool(mat.get('instanceDiffuse'))
        first,alpha,coverage,paint=self._stage_color(stages[0],mat,name,U,base,fallback,count,bool(mat.get('instanceDiffuse')) or (self._paint_name(name) and not explicit_paint))
        result=first
        for s in stages[1:]:
            if not (_map(s,*COLOR_KEYS,'colorPaletteMap','detailMap') or isinstance(s.get('baseColorFactor',s.get('diffuseColor')),list) or s.get('instanceDiffuse')):continue
            layer,op,cov,ispaint=self._stage_color(s,mat,name,U,base,fallback,count)
            if ispaint:op=op*cov
            result=result*(1-op)+layer*op
        if not assembly and self._cabin_glass(name,mesh):
            # SCAR v1 has no transmission. Approximate tinted/clear cabin panes
            # with a dark interior proxy and a restrained source-color reflection.
            # Unlike the old uniform cap, UV color/opacity and selected tint survive.
            tinted='tint' in _alias(mat.get('name')) or (float(np.mean(first))<.003 and _number(stages[0].get('opacityFactor'),0)>.5)
            cabin=srgb_to_linear([.038,.052,.066] if tinted else [.065,.10,.125])
            result=cabin+result*.018*(.4+.6*alpha)
            self.glass_used.add(name);self.approximations.add('Opaque cabin glass (no transmission): '+name)
        elif 'glass' in _alias(name) and any(x in (_alias(mesh)+' '+_alias(name)) for x in ('headlight','taillight','lamp','light')):
            # The physical cover always survives. SCAR 1 has no transmission:
            # combine the authored transmission/colour with a dark neutral
            # backing so an 8%-opaque clear lens doesn't export as white plastic.
            a=np.clip(alpha,.06,.55)
            backing=srgb_to_linear([.24,.27,.29])
            result=(result*a+backing*(1-a)) if assembly else (srgb_to_linear([.30,.35,.38])*.55+result*.45)
            self.approximations.add('Opaque lamp glass fallback: '+name)
        c=linear_to_srgb(result)
        if not count:return c.astype('f4')
        if U is None or float(np.max(np.ptp(c,axis=0)))<.003:self.solid.add(name)
        st=self.stats.setdefault(name,{'count':0,'sum':np.zeros(3,'f8'),'min':np.ones(3,'f4'),'max':np.zeros(3,'f4')})
        st['count']+=len(c);st['sum']+=c.sum(0,dtype='f8');st['min']=np.minimum(st['min'],c.min(0));st['max']=np.maximum(st['max'],c.max(0))
        return c.astype('f4')
    def has_texture(self,name):
        k=_alias(name)
        if k in self._textured:return self._textured[k]
        mat,stages,base=self._material(name,[.58,.58,.58])
        found=False
        for st in stages:
            for field in USED_MAPS:
                im=self.texture(st.get(field),base)
                if im is None:continue
                if field=='opacityMap':var=im[...,0].max()-im[...,0].min()
                elif field=='colorPaletteMap':var=np.max(np.ptp(im[...,:3].reshape(-1,3),axis=0))
                else:var=np.max(np.ptp(im[...,:3].reshape(-1,3),axis=0))
                if var>1:found=True;break
            if found:break
        self._textured[k]=found;return found
    def alpha_visibility(self,name,U):
        if U is None:return None
        c=self._resolve(name)
        if not c or not c.mat.get('alphaTest'):return None
        st=_stages(c.mat)[0];base=c.file.parent
        tex=self.texture(_map(st,*COLOR_KEYS),base);op=self.texture(_map(st,'opacityMap'),base)
        if tex is None and op is None:return None
        U=np.asarray(U,dtype='f4')
        if U.ndim!=2 or U.shape[1]<2 or not np.isfinite(U).all():return None
        a=np.full(len(U),np.clip(_number(st.get('opacityFactor'),1),0,1),'f4')
        if tex is not None:a*=self.sample(tex,U)[:,3]
        if op is not None:a*=self.sample(op,U)[:,0]
        ref=_number(c.mat.get('alphaRef'),128);ref=ref/255 if ref>1 else ref
        self.alpha_used.add(name)
        return a>=np.clip(ref,0,1)
    def should_omit_surface(self,name,mesh):
        mat,stage=self.matdef(name);l=_alias(name);m=_alias(mesh)
        # Clear lamp covers above a separate reflector/lens assembly cannot be
        # represented as opaque geometry; do not omit arbitrary textured lights.
        yes='glass' in l and 'glass' in m and any(x in m for x in ('headlight','taillight','lamp','light')) and _number(stage.get('opacityFactor'),1)<.27
        if yes:self.omitted.add(mesh+': '+name)
        return yes
    def report(self):
        stats={k:{'vertices':v['count'],'mean_rgb':(v['sum']/max(1,v['count'])).round(5).tolist(),
                   'min_rgb':v['min'].round(5).tolist(),'max_rgb':v['max'].round(5).tolist()} for k,v in sorted(self.stats.items())}
        return {'sampled_local_textures':sorted(self.sampled),'missing_or_unreadable_textures':sorted(self.missing),
                'missing_uv':sorted(self.missing_uv),'solid_materials':sorted(self.solid),'dae_fallback_materials':sorted(self.fallback),
                'paint_materials':sorted(self.paint_used),'selected_paints':[a.tolist() for a in self.paints],
                'resolved_materials':self.material_sources,'resolved_texture_refs':self.texture_sources,'cooked_texture_aliases':[self.cooked_texture_aliases[k] for k in sorted(self.cooked_texture_aliases)],'material_color_stats':stats,
                'detail_maps_baked':sorted(self.detail_used),'opaque_glass_materials':sorted(self.glass_used),
                'alpha_test_materials':sorted(self.alpha_used),'omitted_transparent_covers':sorted(self.omitted),
                'approximations':sorted(self.approximations),
                'color_pipeline':'Local sRGB/display RGB color maps and authored color factors decoded to linear for bilinear sampling/multiplication/layer composition; palette and opacity masks sampled as data. Encode result to SCAR v1 display RGB, opaque vertices only. No PBR, transparency, detailed normal maps or per-pixel alpha in current renderer.'}
