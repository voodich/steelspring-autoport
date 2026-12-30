/* Conservative attribute-aware emergency LOD (browser or Node).
 * Original vertex positions, normals and colors are never changed.
 * Screen-space source silhouette/depth/normals/color gates in 3 orthogonal
 * directions (both visible sides) reject simplification that creates facets.
 */
(function(root){
'use strict';
const R=112,NN=R*R;
function bbox(P){let lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];for(let j=0;j<P.length;j++){let k=j%3;lo[k]=Math.min(lo[k],P[j]);hi[k]=Math.max(hi[k],P[j])}return [lo,hi]}
function raster(P,N,C,I,axis,bounds){
 const u=(axis+1)%3,v=(axis+2)%3,[lo,hi]=bounds,sc=(R-6)/Math.max(hi[u]-lo[u],hi[v]-lo[v],1e-8),sx=(R-(hi[u]-lo[u])*sc)/2,sy=(R-(hi[v]-lo[v])*sc)/2;
 const Q=new Float32Array(P.length);for(let j=0;j<P.length;j+=3){Q[j]=sx+(P[j+u]-lo[u])*sc;Q[j+1]=sy+(P[j+v]-lo[v])*sc;Q[j+2]=P[j+axis]}
 const min=new Float32Array(NN),max=new Float32Array(NN),nmin=new Float32Array(NN*3),nmax=new Float32Array(NN*3),cmin=new Float32Array(NN*3),cmax=new Float32Array(NN*3);min.fill(Infinity);max.fill(-Infinity);
 function attrs(i,a,b,c,l,q,r,nn,cc){let x=l*N[a]+q*N[b]+r*N[c],y=l*N[a+1]+q*N[b+1]+r*N[c+1],z=l*N[a+2]+q*N[b+2]+r*N[c+2],len=Math.hypot(x,y,z)||1;i*=3;nn[i]=x/len;nn[i+1]=y/len;nn[i+2]=z/len;for(let j=0;j<3;j++)cc[i+j]=l*C[a+j]+q*C[b+j]+r*C[c+j]}
 for(let f=0;f<I.length;f+=3){
  let a=3*I[f],b=3*I[f+1],c=3*I[f+2],ax=Q[a],ay=Q[a+1],bx=Q[b],by=Q[b+1],cx=Q[c],cy=Q[c+1],d=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
  if(Math.abs(d)<1e-10)continue;
  let x0=Math.max(0,Math.floor(Math.min(ax,bx,cx))),x1=Math.min(R-1,Math.ceil(Math.max(ax,bx,cx))),y0=Math.max(0,Math.floor(Math.min(ay,by,cy))),y1=Math.min(R-1,Math.ceil(Math.max(ay,by,cy)));
  for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
    let l=((by-cy)*(x+.5-cx)+(cx-bx)*(y+.5-cy))/d,q=((cy-ay)*(x+.5-cx)+(ax-cx)*(y+.5-cy))/d,r=1-l-q;if(l< -1e-6||q< -1e-6||r< -1e-6)continue;
    let z=l*Q[a+2]+q*Q[b+2]+r*Q[c+2],i=y*R+x;
    if(z<min[i]){min[i]=z;attrs(i,a,b,c,l,q,r,nmin,cmin)}if(z>max[i]){max[i]=z;attrs(i,a,b,c,l,q,r,nmax,cmax)}
  }
 }
 return {min,max,nmin,nmax,cmin,cmax}
}
function compare(src,dst,tol){
 let n=0,loss=0,innerLoss=0,extra=0,overlap=0,badDepth=0,shading=0,angles=0,badN=0,badC=0;
 function angular(i,a,b,c,d){let k=i*3,dp=a[k]*b[k]+a[k+1]*b[k+1]+a[k+2]*b[k+2],ang=Math.acos(Math.max(-1,Math.min(1,dp)))*180/Math.PI;angles+=ang;shading++;if(ang>12)badN++;if(Math.max(Math.abs(c[k]-d[k]),Math.abs(c[k+1]-d[k+1]),Math.abs(c[k+2]-d[k+2]))>.08)badC++}
 for(let y=1;y<R-1;y++)for(let x=1;x<R-1;x++){let i=y*R+x,a=Number.isFinite(src.min[i]),b=Number.isFinite(dst.min[i]);if(a){n++;let inner=true;for(let oy=-1;oy<=1&&inner;oy++)for(let ox=-1;ox<=1;ox++)if(!Number.isFinite(src.min[i+oy*R+ox])){inner=false;break}
 if(!b){loss++;if(inner)innerLoss++}
 else if(inner){overlap++;let dm=Math.abs(src.min[i]-dst.min[i]),dx=Math.abs(src.max[i]-dst.max[i]);if(dm>tol||dx>tol)badDepth++;
 if(dm<=tol)angular(i,src.nmin,dst.nmin,src.cmin,dst.cmin);if(dx<=tol)angular(i,src.nmax,dst.nmax,src.cmax,dst.cmax);}
 }else if(b)extra++}
 if(n<24)return [0,0,0,0,0,0];
 return [innerLoss/Math.max(1,n),badDepth/Math.max(1,overlap),Math.max(loss,extra)/Math.max(1,n),angles/Math.max(1,shading),badN/Math.max(1,shading),badC/Math.max(1,shading)];
}
function gate(P,N,C,I,newI,bounds,orig,tol){let max=[0,0,0,0,0,0];for(let axis=0;axis<3;axis++){if(!orig[axis])orig[axis]=raster(P,N,C,I,axis,bounds);let v=compare(orig[axis],raster(P,N,C,newI,axis,bounds),tol);for(let j=0;j<6;j++)max[j]=Math.max(max[j],v[j])}return max}
function run(input){
 const m=root.MeshoptSimplifier;if(!m||typeof m.simplifyWithAttributes!=='function')throw Error('Attribute LOD unavailable');m.useExperimentalFeatures=true;
 let buf=input instanceof Uint8Array?input:new Uint8Array(input),dv=new DataView(buf.buffer,buf.byteOffset,buf.byteLength),off=0,out=[],U=o=>dv.getUint32(o,true),F=o=>dv.getFloat32(o,true);
 while(off<buf.length){
  if(off+20>buf.length)throw Error('short normal LOD header');let nv=U(off),ni=U(off+4),goal=U(off+8),kind=U(off+12),eps=F(off+16);off+=20;
  if(nv<3||nv>900000||ni<3||ni%3||ni>6000000||goal<3||goal>ni||goal%3||kind>2||!Number.isFinite(eps)||eps<=0||off+36*nv+4*ni>buf.length)throw Error('Invalid normal LOD input');
  let P=new Float32Array(buf.buffer,buf.byteOffset+off,nv*3);off+=12*nv;
  let N=new Float32Array(buf.buffer,buf.byteOffset+off,nv*3);off+=12*nv;
  let C=new Float32Array(buf.buffer,buf.byteOffset+off,nv*3);off+=12*nv;
  let I=new Uint32Array(buf.buffer,buf.byteOffset+off,ni);off+=4*ni;
  let best=I,error=0,attempts=0,metrics=[0,0,0,0,0,0];
  if(goal<ni&&ni>192){
   let A=new Float32Array(nv*6);for(let j=0;j<nv;j++){for(let k=0;k<3;k++){A[j*6+k]=N[j*3+k];A[j*6+3+k]=C[j*3+k]}}
   const bounds=bbox(P),orig=[null,null,null],tol=Math.max(.006,eps*1.25),limits=kind===2?[.012,.045,.035,3.8,.025,.035]:[.022,.075,.065,5,.040,.050];
   const options=[[goal,eps,['LockBorder','ErrorAbsolute']],[goal,eps,['ErrorAbsolute']],[Math.min(ni,Math.max(goal,3*Math.floor(ni/3*.66))),eps*.75,['ErrorAbsolute']],[Math.min(ni,Math.max(goal,3*Math.floor(ni/3*.82))),eps*.55,['ErrorAbsolute']]];
   for(let [target,tolerance,flags] of options){
    let [idx,er]=m.simplifyWithAttributes(I,P,3,A,6,[.30,.30,.30,.20,.20,.20],null,target,tolerance,flags);attempts++;
    if(!idx.length||idx.length>=best.length)continue;
    let q=gate(P,N,C,I,idx,bounds,orig,tol);
    if(q.every((x,j)=>x<=limits[j])){best=idx;error=er;metrics=q;if(best.length<=goal*1.12)break}
   }
  }
  let h=new Uint8Array(40),v=new DataView(h.buffer);v.setUint32(0,best.length,true);v.setUint32(4,best.length===I.length?1:0,true);v.setUint32(8,attempts,true);v.setFloat32(12,error,true);metrics.forEach((x,j)=>v.setFloat32(16+j*4,x,true));out.push(h,new Uint8Array(best.buffer,best.byteOffset,best.byteLength));
 }
 let result=new Uint8Array(out.reduce((s,x)=>s+x.length,0)),at=0;for(let x of out){result.set(x,at);at+=x.length}return result;
}
root.steelNormalJob=run;
if(typeof module!=='undefined'&&module.exports&&typeof require==='function'){
 root.MeshoptSimplifier=require('./vendor/meshoptimizer/meshopt_simplifier.js');
 module.exports=run;
 if(require.main===module)root.MeshoptSimplifier.ready.then(()=>{const fs=require('fs');fs.writeFileSync(1,Buffer.from(run(fs.readFileSync(0))))}).catch(e=>{console.error(e);process.exit(2)})
}
})(typeof self!=='undefined'?self:globalThis);
