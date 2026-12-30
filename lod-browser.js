// Generated browser binary adapters of the tested AutoPort topology/exposure algorithms.
(()=>{'use strict';
const R=112,NN=R*R;
function raster(P,I,axis,bounds){
  const u=(axis+1)%3,v=(axis+2)%3;
  const [lo,hi]=bounds;
  const scale=(R-6)/Math.max(hi[u]-lo[u],hi[v]-lo[v],1e-8);
  const sx=(R-(hi[u]-lo[u])*scale)/2,sy=(R-(hi[v]-lo[v])*scale)/2;
  const Q=new Float32Array(P.length);
  for(let j=0;j<P.length;j+=3){Q[j]=sx+(P[j+u]-lo[u])*scale;Q[j+1]=sy+(P[j+v]-lo[v])*scale;Q[j+2]=P[j+axis];}
  const min=new Float32Array(NN),max=new Float32Array(NN);
  min.fill(Infinity);max.fill(-Infinity);
  for(let f=0;f<I.length;f+=3){
    let a=3*I[f],b=3*I[f+1],c=3*I[f+2],
      ax=Q[a],ay=Q[a+1],bx=Q[b],by=Q[b+1],cx=Q[c],cy=Q[c+1];
    let d=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
    if(Math.abs(d)<1e-10)continue;
    let x0=Math.max(0,Math.floor(Math.min(ax,bx,cx))),x1=Math.min(R-1,Math.ceil(Math.max(ax,bx,cx)));
    let y0=Math.max(0,Math.floor(Math.min(ay,by,cy))),y1=Math.min(R-1,Math.ceil(Math.max(ay,by,cy)));
    for(let y=y0;y<=y1;++y)for(let x=x0;x<=x1;++x){
      let l=((by-cy)*(x+.5-cx)+(cx-bx)*(y+.5-cy))/d, q=((cy-ay)*(x+.5-cx)+(ax-cx)*(y+.5-cy))/d, r=1-l-q;
      if(l< -1e-6||q< -1e-6||r< -1e-6)continue;
      let z=l*Q[a+2]+q*Q[b+2]+r*Q[c+2],i=y*R+x;
      if(z<min[i])min[i]=z;if(z>max[i])max[i]=z;
    }
  }
  return {min,max};
}
function bbox(P){
  const l=[Infinity,Infinity,Infinity],h=[-Infinity,-Infinity,-Infinity];
  for(let j=0;j<P.length;j++) {let k=j%3;l[k]=Math.min(l[k],P[j]);h[k]=Math.max(h[k],P[j]);}
  return [l,h];
}
function compare(src,dst,tol){
  let count=0,interior=0,loss=0,lossInterior=0,extra=0,badDepth=0,overlap=0;
  for(let y=1;y<R-1;y++)for(let x=1;x<R-1;x++){
    let i=y*R+x, a=Number.isFinite(src.min[i]),b=Number.isFinite(dst.min[i]);
    if(a){
      count++;let inner=true;
      for(let oy=-1;oy<=1&&inner;oy++)for(let ox=-1;ox<=1;ox++)if(!Number.isFinite(src.min[i+oy*R+ox])){inner=false;break;}
      if(inner)interior++;
      if(!b){loss++;if(inner)lossInterior++;}
      else if(inner){overlap++;if(Math.abs(src.min[i]-dst.min[i])>tol||Math.abs(src.max[i]-dst.max[i])>tol)badDepth++;}
    } else if(b)extra++;
  }
  if(count<24)return [0,0,0];
  return [lossInterior/Math.max(1,count),badDepth/Math.max(1,overlap),Math.max(loss,extra)/Math.max(1,count)];
}
function gate(P,I,orig,idx,bounds,tol){
  let mx=[0,0,0];
  for(let axis=0;axis<3;axis++){
    if(!orig[axis])orig[axis]=raster(P,I,axis,bounds);
    let dst=raster(P,idx,axis,bounds),k=compare(orig[axis],dst,tol);
    for(let j=0;j<3;j++)mx[j]=Math.max(mx[j],k[j]);
  }
  return mx;
}

function lod(input){const m=globalThis.MeshoptSimplifier;const buf=input instanceof Uint8Array?input:new Uint8Array(input);const dv=new DataView(buf.buffer,buf.byteOffset,buf.byteLength);let U=o=>dv.getUint32(o,true),F=o=>dv.getFloat32(o,true);let off=0,out=[],jobs=0;
  while(off<buf.length){
    if(off+20>buf.length)throw Error('short LOD header');
    let nv=U(off),ni=U(off+4),goal=U(off+8),kind=U(off+12),eps=F(off+16);off+=20;
    if(nv<3||nv>900000||ni<3||ni%3||ni>6000000||goal<3||goal>ni||goal%3||kind>2||!Number.isFinite(eps)||eps<=0||off+12*nv+4*ni>buf.length)throw Error('invalid LOD job');
    const P=new Float32Array(buf.buffer,buf.byteOffset+off,3*nv);off+=12*nv;
    const I=new Uint32Array(buf.buffer,buf.byteOffset+off,ni);off+=4*ni;
    let best=I,error=0,metrics=[0,0,0],attempts=0;
    if(goal<ni&&ni>192){
      const bounds=bbox(P),orig=[null,null,null];
      // Surface thresholds are in source coordinates: normal car units=m.
      // Compare both min/max depth over 3 orthogonal views (six directions).
      let tol=kind===2?Math.max(.004,eps*1.25):kind===1?Math.max(.006,eps*1.35):Math.max(.022,eps*1.70);
      let limits=kind===2?[.012,.045,.035]:kind===1?[.022,.075,.065]:[.085,.25,.19];
      // The first pass locks borders. If exporter wedges prevent reasonable
      // simplification, allow only topological edge contractions (not vertex
      // relocation), with the same strict source coverage/depth gate. UV/
      // material seams remain separate source indices and each block stays
      // separate. No point clustering, pruning, or deleted material block.
      const opts=[
        [goal,eps,['LockBorder','ErrorAbsolute']],
        [goal,eps,['ErrorAbsolute']],
        [Math.min(ni,Math.max(goal,3*Math.floor(ni/3*.30))),eps*.75,['ErrorAbsolute']],
        [Math.min(ni,Math.max(goal,3*Math.floor(ni/3*.48))),eps*.55,['ErrorAbsolute']],
        [Math.min(ni,Math.max(goal,3*Math.floor(ni/3*.68))),eps*.4,['ErrorAbsolute']],
      ];
      for(let [target,tolerance,flags] of opts){
        let [idx,er]=m.simplify(I,P,3,target,tolerance,flags);
        attempts++;
        if(!idx.length||idx.length>=best.length)continue;
        let q=gate(P,I,orig,idx,bounds,tol);
        if(q.every((x,j)=>x<=limits[j])){best=idx;error=er;metrics=q;if(best.length<=goal*1.1)break;}
      }
    }
    const hdr=new Uint8Array(28),hdv=new DataView(hdr.buffer);hdv.setUint32(0,best.length,true);hdv.setUint32(4,best.length===I.length?1:0,true);hdv.setUint32(8,attempts,true);hdv.setFloat32(12,error,true);
    metrics.forEach((v,i)=>hdv.setFloat32(16+4*i,v,true));
    out.push(hdr,new Uint8Array(best.buffer,best.byteOffset,best.byteLength));jobs++;
  }
  if(off!==buf.length)throw Error('LOD stream suffix');

 let len=out.reduce((s,x)=>s+x.length,0),result=new Uint8Array(len),at=0;for(let v of out){result.set(v,at);at+=v.length;}return result;
}
function exposure(input){const buf=input instanceof Uint8Array?input:new Uint8Array(input);const dv=new DataView(buf.buffer,buf.byteOffset,buf.byteLength);let U=o=>dv.getUint32(o,true);let off=0,meshes=[];
while(off<buf.length){
 if(off+8>buf.length)throw Error('short exposure job');
 let nv=U(off),ni=U(off+4);off+=8;
 if(nv<3||nv>900000||ni<3||ni%3||ni>6000000||off+12*nv+4*ni>buf.length)throw Error('invalid exposure job');
 const P=new Float32Array(buf.buffer,buf.byteOffset+off,3*nv);off+=12*nv;
 const I=new Uint32Array(buf.buffer,buf.byteOffset+off,ni);off+=4*ni;
 meshes.push({P,I});
}
if(meshes.length>20000)throw Error('exposure block count');
const R=256,NN=R*R,counts=new Uint32Array(meshes.length);
const norm=a=>{let l=Math.hypot(...a);return a.map(x=>x/l)};
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
for(const dir of [[1,0,0],[0,1,0],[0,0,1],[1,.55,1],[-1,.55,1],[1,.55,-1],[-1,.55,-1]]){
 let d=norm(dir),u=norm(cross(Math.abs(d[1])>.9?[0,0,1]:[0,1,0],d)),v=cross(d,u);
 let lo=[Infinity,Infinity],hi=[-Infinity,-Infinity],proj=[];
 for(const m of meshes){
  let P=m.P,Q=new Float32Array(P.length);
  for(let j=0;j<P.length;j+=3){
   let x=P[j],y=P[j+1],z=P[j+2];
   Q[j]=x*u[0]+y*u[1]+z*u[2];Q[j+1]=x*v[0]+y*v[1]+z*v[2];Q[j+2]=x*d[0]+y*d[1]+z*d[2];
   lo[0]=Math.min(lo[0],Q[j]);lo[1]=Math.min(lo[1],Q[j+1]);hi[0]=Math.max(hi[0],Q[j]);hi[1]=Math.max(hi[1],Q[j+1]);
  }
  proj.push(Q);
 }
 let scale=(R-4)/Math.max(hi[0]-lo[0],hi[1]-lo[1],1e-8),cx=(R-(hi[0]-lo[0])*scale)/2,cy=(R-(hi[1]-lo[1])*scale)/2;
 const low=new Float32Array(NN),high=new Float32Array(NN),lm=new Int32Array(NN),hm=new Int32Array(NN);
 low.fill(Infinity);high.fill(-Infinity);lm.fill(-1);hm.fill(-1);
 for(let mi=0;mi<meshes.length;mi++){
  let Q=proj[mi],I=meshes[mi].I;
  for(let j=0;j<Q.length;j+=3){Q[j]=cx+(Q[j]-lo[0])*scale;Q[j+1]=cy+(Q[j+1]-lo[1])*scale;}
  for(let f=0;f<I.length;f+=3){
   let a=3*I[f],b=3*I[f+1],c=3*I[f+2],
     ax=Q[a],ay=Q[a+1],bx=Q[b],by=Q[b+1],cx=Q[c],cy=Q[c+1];
   let den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);if(Math.abs(den)<1e-10)continue;
   let x0=Math.max(0,Math.floor(Math.min(ax,bx,cx))),x1=Math.min(R-1,Math.ceil(Math.max(ax,bx,cx)));
   let y0=Math.max(0,Math.floor(Math.min(ay,by,cy))),y1=Math.min(R-1,Math.ceil(Math.max(ay,by,cy)));
   for(let y=y0;y<=y1;++y)for(let x=x0;x<=x1;++x){
    let l=((by-cy)*(x+.5-cx)+(cx-bx)*(y+.5-cy))/den,q=((cy-ay)*(x+.5-cx)+(ax-cx)*(y+.5-cy))/den,r=1-l-q;
    if(l< -1e-6||q< -1e-6||r< -1e-6)continue;
    let z=l*Q[a+2]+q*Q[b+2]+r*Q[c+2],i=y*R+x;
    if(z<low[i]){low[i]=z;lm[i]=mi;}if(z>high[i]){high[i]=z;hm[i]=mi;}
   }
  }
 }
 for(let i=0;i<NN;i++){if(lm[i]>=0)counts[lm[i]]++;if(hm[i]>=0&&hm[i]!==lm[i])counts[hm[i]]++;}
}

return new Uint8Array(counts.buffer);
}
globalThis.steelBinaryJob=(name,input)=>{if(name==='autoport_lod.cjs')return lod(input);if(name==='autoport_exposure.cjs')return exposure(input);if(name==='autoport_normal_lod.js')return globalThis.steelNormalJob(input);throw Error('Unsupported binary job');};
})();
