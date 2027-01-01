/* Local output inspector. Edits are inputs to a real reconversion, never fake overlays in the download. */
(function(G){'use strict';
const by=id=>document.getElementById(id);
const panel=()=>by('ssvPanel'),out=()=>by('download');
let blob=null,report=null,list=[],sel=-1,groups=[],group=null,model=null,gl=null,token=0,request=null,rebuild=null,dirty=false,trackedHref='',baseTrack=0,baseClear=0,edits=new Map,zip=null;
const controls=()=>({crush_profile:by('ssvCrush').value,track_delta_m:+by('ssvTrack').value/100,clearance_delta_m:+by('ssvClear').value/100});
const field=(k)=>by('ssv'+k);
function say(s){field('Status').textContent=s}
function dirtySet(v){dirty=!!v;const a=out();if(!a)return;if(dirty){if(a.hasAttribute('href'))trackedHref=a.getAttribute('href');a.removeAttribute('href');a.setAttribute('aria-disabled','true');}
 else {if(trackedHref&&!a.hasAttribute('href'))a.href=trackedHref;a.removeAttribute('aria-disabled')}field('Apply').hidden=!v;}
function reset(whole=false){token++;gl?.dispose();gl=null;field('Canvas')?.replaceWith(field('Canvas').cloneNode(false));blob=null;report=null;model=null;group=null;groups=[];sel=-1;request=null;list=[];trackedHref='';dirty=false;
 if(panel()){panel().hidden=true;field('Apply').hidden=true;out().removeAttribute('aria-disabled')}
 if(whole){edits=new Map;zip=null;field('Crush').value='source';field('Track').value=0;field('Clear').value=0;readSliders()}}
function readSliders(){field('TrackN').textContent=field('Track').value+' см';field('ClearN').textContent=field('Clear').value+' см';}
function options(){let v=controls(),o={};for(const [k,n] of Object.entries(v))if(n!==0&&n!=='source')o[k]=n;
 if(edits.size)o.viewer_edits=Object.fromEntries([...edits].filter(([,v])=>v.length));return o;}
function apply(){if(!dirty||!request||!rebuild)return;const s=options();
 if(by('strictOption').checked&&(Object.keys(s).length)){say('Правки меняют исходные данные. Выбери совместимый режим и собери заново.');return}
 if((Object.values(s.viewer_edits||{}).flat().some(e=>e.role==='glass'))&&!['0.4.4','0.4.7','0.4.8'].includes(by('engineTarget').value)){say('Разрушаемые стеклянные зоны требуют формата SteelSpring 0.4.4. Выбери его перед пересборкой.');return}
 rebuild();}
function picked(t){let p=groups.find(g=>t>=g.first&&t<g.first+g.count);group=p||null;gl?.select(p?.first,p?p.first+p.count:undefined);
 field('Picked').textContent=p?p.name+' · '+p.material+' · '+p.count.toLocaleString('ru')+' тр.':t>=0?'Треугольник '+(t+1)+'. В пакете нет карты исходных деталей.':'Коснись видимой детали кузова.';
 field('Mark').disabled=!p;field('Role').disabled=!p;}
function mark(){if(!group||sel<0)return;const cfg=report.supported[sel].id,role=field('Role').value;
 if(role==='glass'&&!['0.4.4','0.4.7','0.4.8'].includes(by('engineTarget').value)){say('Разрушаемое стекло требует формата игры 0.4.4.');return}
 let e=[...(edits.get(cfg)||[])].filter(x=>!(x.name===group.name&&x.part===group.part&&x.material===group.material));
 if(role!=='auto')e.push({name:group.name,part:group.part,material:group.material,role});
 if(e.length>128){say('Лимит: 128 ручных исправлений на комплектацию.');return}
 if(e.length)edits.set(cfg,e);else edits.delete(cfg);dirtySet(true);say('Правка для «'+report.supported[sel].name+'» записана. Пересобери пакет, чтобы проверить результат и скачать.');}
async function load(i){let n=++token;sel=i;group=null;groups=[];picked(-1);try{const item=list[i];if(!item)throw Error('Комплектация не найдена');say('Читаю геометрию этой комплектации…');
 const bytes=new Uint8Array(await blob.slice(item.p,item.p+item.n).arrayBuffer());if(token!==n)return;let m=SSViewerData.parse(bytes);if(token!==n)return;gl=gl||SSViewerGL.create(field('Canvas'),picked);model=m;
 let row=report.supported[i]||{},raw=row.viewer_parts||[];groups=raw.map(x=>({name:x[0],part:x[1],material:x[2],first:x[3],count:x[4]})).filter(g=>g.count>0);
 if(groups.length&&(groups[groups.length-1].first+groups[groups.length-1].count!==m.ni/3||groups.some((q,i)=>q.first!==(i?groups[i-1].first+groups[i-1].count:0))))throw Error('Карта деталей не совпала с сеткой: ручное назначение отключено.');
 field('Glass').disabled=!m.paneCount;field('Shadow').disabled=!m.shadowMesh;field('Shadow').title=m.shadowMesh?'Показать геометрию SHDW':'В этой версии пакета нет отдельного теневого меша';
 gl.model(m);toggles();gl.view('iso');const wb=m.wheels.map(w=>w.c[2]);const low=Math.min(...m.wheels.map(w=>w.c[1]-w.r));field('Stats').textContent=m.nw+' кол. · база '+(Math.max(...wb)-Math.min(...wb)).toFixed(3)+' м · низ шин Y = '+low.toFixed(3)+' м · стеклянных зон: '+m.paneCount;
 field('Meta').textContent=m.name+' · '+(m.ni/3).toLocaleString('ru')+' тр. · оптика Л/П: '+m.lampCounts.map(x=>x?'есть':'нет').join(' / ');
 say(dirty?'Есть несохранённые правки: пересобери перед скачиванием.':'Геометрия из готового файла. Вращение пальцем, масштаб двумя пальцами; касание выбирает поверхность.');}
 catch(e){if(token!==n)return;model=null;gl?.dispose();gl=null;field('Canvas').replaceWith(field('Canvas').cloneNode(false));field('Meta').textContent='';field('Stats').textContent='';say('Предпросмотр недоступен: '+(e.message||e)+'. Корректный файл всё ещё можно скачать.');}}
function toggles(){if(!gl)return;let o=controls();gl.state({front:field('Front').checked,brake:field('Brake').checked,glass:field('Glass').checked,grid:field('Floor').checked,shadow:field('Shadow').checked&&!!model?.shadowMesh,track:o.track_delta_m-baseTrack,clearance:o.clearance_delta_m-baseClear})}
async function open(){if(!blob)return;field('Open').hidden=true;field('Body').hidden=false;const n=++token;try{const rows=await SSViewerData.catalog(blob);if(n!==token)return;list=rows;const s=field('Variant');s.replaceChildren(...rows.map((x,i)=>new Option(report.supported[i]?.name||('Вариант '+(i+1)),i)));s.disabled=rows.length<2;await load(0)}catch(e){if(n===token)say('Не удалось открыть: '+e.message)}}
function attach(data,req,cb){blob=data.blob;report=data.report||{supported:[]};request=req;rebuild=cb;baseTrack=req?.options?.track_delta_m||0;baseClear=req?.options?.clearance_delta_m||0;trackedHref=out().getAttribute('href');dirtySet(false);
 panel().hidden=false;field('Open').hidden=false;field('Body').hidden=true;say('');field('Variant').replaceChildren();field('Meta').textContent='';field('Stats').textContent='';picked(-1);}
function init(){const el=field('Panel');if(!el)return;field('Open').onclick=open;field('Variant').onchange=e=>load(+e.target.value);field('Mark').onclick=mark;field('Undo').onclick=()=>{const id=report?.supported?.[sel]?.id;if(id&&edits.delete(id)){dirtySet(true);say('Назначения сброшены. Пересобери пакет, чтобы вернуть исходную геометрию.')}};field('Apply').onclick=apply;
 for(let k of ['Front','Brake','Glass','Floor','Shadow'])field(k).onchange=toggles;
 for(let k of ['iso','front','back','side'])by('ssvView'+k).onclick=()=>gl?.view(k);
 for(let k of ['Track','Clear','Crush'])field(k).addEventListener('input',()=>{readSliders();toggles();if(blob){dirtySet(true);say('Настройки изменились. Чтобы скачать новые байты, пересобери пакет.')}});
 by('engineTarget').addEventListener('change',()=>{if(blob)dirtySet(true)});
 readSliders();}
 G.SSViewer={init,reset,options,attach};})(globalThis);