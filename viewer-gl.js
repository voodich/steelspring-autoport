/* On-demand orthographic inspection of the exported rest pose. No animation loop. */
(function(G){
'use strict';
const vs=`#version 300 es
precision highp float;
layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in vec3 c;
layout(location=3) in float lamp; layout(location=4) in float glass; layout(location=5) in vec2 uv;
uniform vec3 origin, scale, at, right, up, back; uniform vec2 extent;
out vec3 col,normal;out vec2 tex;flat out int slot, pane, face;
void main(){vec3 v=p*scale+origin-at;gl_Position=vec4(dot(v,right)/extent.x,dot(v,up)/extent.y,-dot(v,back)/(extent.y*8.+20.),1.);
normal=normalize(n/scale);col=c;tex=uv;slot=int(lamp);pane=int(glass);face=gl_VertexID/3;}`;
const fs=`#version 300 es
precision highp float;precision highp int;
in vec3 col,normal;in vec2 tex;flat in int slot,pane,face;
uniform int drawMode,pass,frontOn,brakes,glassOn,selStart,selEnd;uniform sampler2D maskMap;
out vec4 frag;
void main(){if(pass==1){int k=drawMode==0?face+1:0;frag=vec4(float(k&255),float((k>>8)&255),float((k>>16)&255),255.)/255.;return;}
vec3 n=normalize(normal);float light=.52+.43*max(dot(n,normalize(vec3(.48,.83,-.35))),0.)+.1*n.y;
vec3 rgb=clamp(col,0.,1.)*light;
if(drawMode==2){frag=vec4(.15,.24,.25,1.);return;}
if(drawMode==3){frag=vec4(.19,.62,.56,1.);return;}
if(drawMode==0){if(glassOn==1&&pane>0)rgb=mix(rgb,vec3(.10,.82,.99),.78);
if((slot==1||slot==2)&&frontOn==1){float gain=tex.x<0.?1.:texture(maskMap,tex).r;rgb=mix(rgb,vec3(1.,.98,.86),gain);}
if((slot==3||slot==4)&&brakes==1)rgb=vec3(1.,.085,.025);
if(face>=selStart&&face<selEnd)rgb=mix(rgb,vec3(.50,1.,.78),.36);}
frag=vec4(rgb,1.);}`;
function fallback(){const v=[];for(let i=0;i<32;i++){const a=i*Math.PI/16,b=(i+1)*Math.PI/16;
 const pos=(x,r,t)=>[x,r*Math.sin(t),r*Math.cos(t)],tri=(a,b,c,n,col)=>{for(const p of [a,b,c])v.push(...p,...n,...col)};
 const x=pos(-.5,1,a),y=pos(.5,1,a),z=pos(.5,1,b),w=pos(-.5,1,b),n=[0,Math.sin((a+b)/2),Math.cos((a+b)/2)],t=[.13,.14,.15];tri(x,y,z,n,t);tri(x,z,w,n,t);
 for(let s of [-1,1])tri([s*.5,0,0],pos(s*.5,1,a),pos(s*.5,1,b),[s,0,0],[.27,.28,.29]);}return new Float32Array(v)}
function grid(){let v=[];for(let i=-12;i<=12;i++){for(let [x,z] of [[i,-12],[i,12],[-12,i],[12,i]])v.push(x,0,z,0,1,0,0,0,0)}return new Float32Array(v)}
function create(canvas,onpick){
 const gl=canvas.getContext('webgl2',{alpha:false,antialias:false,preserveDrawingBuffer:false,powerPreference:'low-power'});if(!gl)throw Error('WebGL 2 недоступен. Скачивание пакета по-прежнему работает.');
 const program=gl.createProgram();for(const [kind,src] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){const s=gl.createShader(kind);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));gl.attachShader(program,s);gl.deleteShader(s)}
 gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 const u=Object.fromEntries(['origin','scale','at','right','up','back','extent','drawMode','pass','frontOn','brakes','glassOn','selStart','selEnd','maskMap'].map(k=>[k,gl.getUniformLocation(program,k)]));
 gl.useProgram(program);gl.uniform1i(u.maskMap,0);gl.enable(gl.DEPTH_TEST);gl.disable(gl.DITHER);
 const make=(arr,step)=>{const vao=gl.createVertexArray(),b=gl.createBuffer();gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,arr,gl.STATIC_DRAW);
 let off=0;for(let [j,size] of [3,3,3,1,1,2].entries()){if(off>=step)break;gl.enableVertexAttribArray(j);gl.vertexAttribPointer(j,size,gl.FLOAT,false,4*step,4*off);off+=size}gl.bindVertexArray(null);return {vao,b,count:arr.length/step}},
 drop=m=>{if(m){gl.deleteBuffer(m.b);gl.deleteVertexArray(m.vao)}};
 let floor=make(grid(),9),body=null,wh=null,sh=null,tex=gl.createTexture(),m=null,ra=0,dead=false,yaw=-.70,pitch=.20,zoom=1,selected=[-1,-1],state={front:false,brake:false,glass:false,shadow:false,grid:true,track:0,clearance:0};
 gl.bindTexture(gl.TEXTURE_2D,tex);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);for(let t of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,t,gl.CLAMP_TO_EDGE);
 const v3=(k,v)=>gl.uniform3fv(u[k],v), issue=(mesh,mode,type,o=[0,0,0],s=[1,1,1])=>{if(!mesh)return;gl.uniform1i(u.drawMode,mode);v3('origin',o);v3('scale',s);gl.bindVertexArray(mesh.vao);gl.drawArrays(type,0,mesh.count)};
 const draw=(pass=0)=>{if(!m||dead)return;
 const rect=canvas.getBoundingClientRect(),dpr=Math.min(devicePixelRatio||1,1.65),w=Math.max(1,Math.round(rect.width*dpr)),h=Math.max(1,Math.round(rect.height*dpr));
 if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
 gl.viewport(0,0,w,h);let v=pass?0:1;gl.clearColor(.055*v,.085*v,.10*v,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.useProgram(program);gl.bindTexture(gl.TEXTURE_2D,tex);
 const sy=Math.sin(yaw),cy=Math.cos(yaw),sp=Math.sin(pitch),cp=Math.cos(pitch);v3('back',[sy*cp,sp,-cy*cp]);v3('right',[-cy,0,-sy]);v3('up',[-sy*sp,cp,cy*sp]);
 const center=m.min.map((n,k)=>(n+m.max[k])*.5),diam=Math.hypot(...m.max.map((n,k)=>n-m.min[k]));
 v3('at',center);let range=diam*.54/zoom;gl.uniform2f(u.extent,range*Math.max(1,w/h),range*Math.max(1,h/w));
 for(let [k,n] of Object.entries({pass,frontOn:+state.front,brakes:+state.brake,glassOn:+state.glass,selStart:selected[0],selEnd:selected[1]}))gl.uniform1i(u[k],n);
 if(state.grid&&!pass)issue(floor,2,gl.LINES);
 if(state.shadow&&sh)issue(sh,3,gl.TRIANGLES);else issue(body,0,gl.TRIANGLES);
 for(let wheel of m.wheels){let {c,r,w}=wheel,side=c[0]<0?-1:1;issue(wh,1,gl.TRIANGLES,[c[0]+side*state.track*.5,c[1]-state.clearance,c[2]],[(m.wheelMesh?side:1)*w,r,r])}
 gl.bindVertexArray(null);};
 const request=()=>{if(!dead&&!ra)ra=requestAnimationFrame(()=>{ra=0;draw()})};const pointers=new Map;let dragged=false,lastSpan=0;
 const down=e=>{canvas.setPointerCapture(e.pointerId);if(!pointers.size)dragged=false;pointers.set(e.pointerId,[e.clientX,e.clientY]);if(pointers.size>1){dragged=true;lastSpan=0}};
 const move=e=>{let old=pointers.get(e.pointerId);if(!old)return;let x=e.clientX-old[0],y=e.clientY-old[1];
 if(pointers.size===1){if(!dragged&&Math.abs(x)+Math.abs(y)<4)return;dragged=true;yaw+=x*.012;pitch=Math.max(-1.3,Math.min(1.3,pitch+y*.009))}
 pointers.set(e.pointerId,[e.clientX,e.clientY]);if(pointers.size===2){let [a,b]=pointers.values(),dist=Math.hypot(a[0]-b[0],a[1]-b[1]);if(lastSpan>1)zoom=Math.max(.4,Math.min(6,zoom*dist/lastSpan));lastSpan=dist}request()};
 const up=e=>{if(!pointers.has(e.pointerId))return;pointers.delete(e.pointerId);if(!dragged&&e.type==='pointerup'&&m){const r=canvas.getBoundingClientRect();draw(1);const px=new Uint8Array(4);gl.readPixels(Math.max(0,Math.min(canvas.width-1,Math.floor((e.clientX-r.left)*canvas.width/r.width))),Math.max(0,Math.min(canvas.height-1,canvas.height-1-Math.floor((e.clientY-r.top)*canvas.height/r.height))),1,1,gl.RGBA,gl.UNSIGNED_BYTE,px);onpick((px[0]|(px[1]<<8)|(px[2]<<16))-1);draw()}};
 const onwheel=e=>{e.preventDefault();zoom=Math.max(.4,Math.min(6,zoom*Math.exp(-e.deltaY*.0017)));request()};
 const events=[['pointerdown',down],['pointermove',move],['pointerup',up],['pointercancel',up],['wheel',onwheel]];
 events.forEach(([n,f])=>canvas.addEventListener(n,f,{passive:false}));let ro=new ResizeObserver(request);ro.observe(canvas);
 return {model(o){m=o;drop(body);drop(wh);drop(sh);body=make(m.attrs,13);wh=make(m.wheelMesh||fallback(),9);sh=m.shadowMesh?make(m.shadowMesh,9):null;let n=m.texture?1024:1;gl.bindTexture(gl.TEXTURE_2D,tex);gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,n,n,0,gl.RED,gl.UNSIGNED_BYTE,m.texture||new Uint8Array([255]));selected=[-1,-1];request()},
 state(s){Object.assign(state,s);request()},select(a=-1,b=-1){selected=[a,b];request()},view(side){yaw=side==='side'?-Math.PI/2:side==='back'?Math.PI:side==='front'?0:-.70;pitch=side==='side'?.02:.19;zoom=1;request()},dispose(){dead=true;cancelAnimationFrame(ra);ro.disconnect();events.forEach(([n,f])=>canvas.removeEventListener(n,f));[body,wh,sh,floor].forEach(drop);gl.deleteTexture(tex);gl.deleteProgram(program);gl.getExtension("WEBGL_lose_context")?.loseContext();m=null;}}}
 G.SSViewerGL={create};
})(globalThis);