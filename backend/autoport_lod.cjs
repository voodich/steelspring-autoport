// Bounded offline topology-aware LOD. Uses the locally vendored upstream MIT meshoptimizer.
// Job u32 Nv, Ni, target index count, kind, f32 absolute error, then XYZ float32 + uint32 indices.
// Output u32 Ni, source-retained(0/1), attempted count; f32 error, loss, depth mismatch, original coverage loss; indices.
const fs=require('fs');
const m=require('./vendor/meshoptimizer/meshopt_simplifier.js');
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
(async()=>{
  await m.ready;
  const buf=fs.readFileSync(0);let off=0,out=[],jobs=0;
  while(off<buf.length){
    if(off+20>buf.length)throw Error('short LOD header');
    let nv=buf.readUInt32LE(off),ni=buf.readUInt32LE(off+4),goal=buf.readUInt32LE(off+8),kind=buf.readUInt32LE(off+12),eps=buf.readFloatLE(off+16);off+=20;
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
    const hdr=Buffer.alloc(28);hdr.writeUInt32LE(best.length,0);hdr.writeUInt32LE(best.length===I.length?1:0,4);hdr.writeUInt32LE(attempts,8);hdr.writeFloatLE(error,12);
    metrics.forEach((v,i)=>hdr.writeFloatLE(v,16+4*i));
    out.push(hdr,Buffer.from(best.buffer,best.byteOffset,best.byteLength));jobs++;
  }
  if(off!==buf.length)throw Error('LOD stream suffix');
  fs.writeFileSync(1,Buffer.concat(out));
})().catch(err=>{console.error(err);process.exit(1)});



