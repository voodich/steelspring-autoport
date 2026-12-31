/* SteelSpring AutoPort, entirely in this browser Web Worker.
 * Public pinned runtime packages are fetched only before mounting the user's ZIP.
 * No conversion network endpoint; source data is opened via read-only WORKERFS.
 */
'use strict';
const CDN='https://cdn.jsdelivr.net/pyodide/v0.28.2/full/';
const MODULES=['autoport.py','autoport_viewer.py','autoport_optics.py','autoport_visual_policy.py','autoport_glass.py','autoport_collision.py','autoport_family.py','autoport_geometry.py','autoport_materials.py','autoport_rig.py','autoport_wheel_frame.py','autoport_profile.py','autoport_audio.py','autoport_lod.py','autoport_dts.py','dae_stream.py','autoport_flex_transform.py','polygon_fix.py','carbin.py','procedural.py','web_archive.py','browser_backend.py','quality_gate.py','source_overlay.py'];
let busy=false,pyodide=null;
function emit(stage,message,pct,extra={}){self.postMessage({type:'progress',stage,message,pct,...extra});}
self.steelProgress=s=>{try{self.postMessage(JSON.parse(s));}catch(_){/* bounded converter text only */}};
async function init(){
 if(pyodide)return pyodide;
 emit('init','Загрузка локального вычислительного движка',1);
 let base=new URL('./runtime/',self.location.href).href;
 try{const response=await fetch(base+'pyodide.js',{method:'HEAD',cache:'no-store'});if(!response.ok||!/(javascript|ecmascript)/i.test(response.headers.get('content-type')||''))base=CDN;}catch(_){base=CDN;}
 // On an offline distribution runtime/ is included. Online deployment uses the pinned official Pyodide release.
 importScripts(base+'pyodide.js');
 pyodide=await loadPyodide({indexURL:base,stdout:s=>{},stderr:s=>{if(s)self.postMessage({type:'progress',stage:'log',message:String(s).slice(0,800)});}});
 emit('init','Подготовка NumPy, COLLADA и текстур',3);
 await pyodide.loadPackage(['numpy','pillow','lxml']);
 // Load actual SteelSpring meshoptimizer topology algorithm and its original coverage checks.
 importScripts('./backend/vendor/meshoptimizer/meshopt_simplifier.js?v=6.1.0','./backend/autoport_normal_lod.js?v=6.1.0','./lod-browser.js?v=6.1.0');
 if(!self.MeshoptSimplifier||!self.MeshoptSimplifier.supported)throw Error('WebAssembly meshoptimizer недоступен');
 await self.MeshoptSimplifier.ready;
 pyodide.FS.mkdir('/pipeline');
 await Promise.all(MODULES.map(async n=>{
   const res=await fetch(new URL('./backend/'+n+'?v=6.1.0',self.location.href),{cache:'no-cache'});
   if(!res.ok)throw Error('Неполный комплект конвертера: '+n);
   pyodide.FS.writeFile('/pipeline/'+n,new Uint8Array(await res.arrayBuffer()));
 }));
 pyodide.runPython("import sys\nsys.path.insert(0,'/pipeline')\nimport browser_backend, json, pathlib, dae_stream, autoport_lod\nfrom js import steelProgress\ndef send_progress(row): steelProgress(json.dumps(row,ensure_ascii=False))");
 // Reduce exact-data cache only (not model quality) on low-memory phones.
 if((navigator.deviceMemory||4)<=4)pyodide.runPython("dae_stream.MAX_FRAGMENTS=32*1024*1024\nautoport_lod.MAX_JOB_CACHE=12*1024*1024");
 return pyodide;
}
function wasmBytes(p){try{return p._module.HEAPU8.length;}catch(_){return null;}}
self.onmessage=async e=>{
 const {type,file,options={},dependencies=[]}=e.data||{};
 if(!['convert','scan'].includes(type)||busy)return;
 busy=true;let mounted=false,fs=null;
 try{
  if(!(file instanceof Blob)||!Number.isFinite(file.size)||file.size<=0||file.size>1073741824)throw Error('ZIP должен быть локальным файлом ненулевого размера, не больше 1 ГиБ');
  if(!Array.isArray(dependencies)||dependencies.length>4||dependencies.some(d=>!(d instanceof Blob)||d.size<=0)||dependencies.reduce((s,d)=>s+d.size,file.size)>1073741824)throw Error('До 4 дополнительных ZIP и суммарно до 1 ГиБ');
  const files=[{name:'input.zip',data:file},...dependencies.map((d,i)=>({name:'common'+i+'.zip',data:d}))];
  const begin=performance.now(),p=await init();fs=p.FS;
  emit('extract','Открываю ZIP только для чтения; без отправки и полной распаковки',6);
  try{fs.mkdir('/mod');}catch(_){}
  if(fs.filesystems.WORKERFS){fs.mount(fs.filesystems.WORKERFS,{blobs:files},'/mod');mounted=true;}
  else if(files.reduce((n,f)=>n+f.data.size,0)<=64*1024*1024){for(const f of files)fs.writeFile('/mod/'+f.name,new Uint8Array(await f.data.arrayBuffer()));}
  else throw Error('Браузер не поддерживает потоковое чтение больших локальных файлов. Используйте актуальный Chrome/Chromium.');
  p.globals.set('_asset_count',dependencies.length);p.globals.set('_steel_opts',JSON.stringify(options));p.globals.set('_steel_mode',type);
  const started=performance.now();
  const result=JSON.parse(await p.runPythonAsync(`
opts=json.loads(_steel_opts)
try:
    if _steel_mode=='scan':
        response={'type':'catalog', **browser_backend.catalog('/mod/input.zip',opts.get('vehicle'),send_progress)}
    else:
        _target,_report=browser_backend.convert('/mod/input.zip','/result',opts,send_progress,['/mod/common%d.zip'%i for i in range(_asset_count)])
        response={'type':'success','path':str(_target),'filename':_target.name,'report':_report}
except browser_backend.CatalogRequired as exc:
    response={'type':'catalog',**exc.catalog,'message':str(exc)}
except browser_backend.ConversionFailed as exc:
    response={'type':'error','message':str(exc),'report':exc.report}
except (ValueError,TypeError,KeyError,OSError) as exc:
    response={'type':'error','message':str(exc)}
json.dumps(response,ensure_ascii=False,allow_nan=False)
`));
  if(result.type==='success'){
   const report=result.report;report.browser={zip_bytes:file.size,elapsed_ms:Math.round(performance.now()-started),startup_ms:Math.round(started-begin),wasm_allocated_bytes:wasmBytes(p),archive_io:mounted?'WORKERFS (read-only local File/Blob)':'small MEMFS fallback'};
   const length=fs.stat(result.path).size;if(length!==report.bytes)throw Error('Размер итогового файла не совпал с отчётом');
   // Read local output in bounded blocks, not one 256-MiB Uint8Array plus
   // another Blob copy. Blob slices remain immutable after FS is freed.
   const stream=fs.open(result.path,'r'),chunks=[];let off=0;
   try{while(off<length){let a=new Uint8Array(Math.min(4*1024*1024,length-off));let n=fs.read(stream,a,0,a.length,off);if(n!==a.length)throw Error('Файл неполный');chunks.push(new Blob([a]));off+=n;}}finally{fs.close(stream);}
   const blob=new Blob(chunks,{type:'application/octet-stream'});
   fs.unlink(result.path);fs.rmdir('/result');
   self.postMessage({type:'success',blob,filename:result.filename,report});
  } else self.postMessage(result);
 }catch(err){
  self.postMessage({type:'error',message:String(err&&err.message||err).slice(0,1600)});
 }finally{
  if(fs){try{if(mounted)fs.unmount('/mod');else if(fs.analyzePath('/mod/input.zip').exists)fs.unlink('/mod/input.zip');fs.rmdir('/mod');}catch(_){}}
  busy=false;
 }
};
