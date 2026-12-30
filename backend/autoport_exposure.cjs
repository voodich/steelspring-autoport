// Source mesh exposure classifier. Six orthographic directions + eight
// diagonal rays, real triangle depth. No colors, no asset code execution.
const fs=require('fs'),buf=fs.readFileSync(0);let off=0,meshes=[];
while(off<buf.length){
 if(off+8>buf.length)throw Error('short exposure job');
 let nv=buf.readUInt32LE(off),ni=buf.readUInt32LE(off+4);off+=8;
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
fs.writeFileSync(1,Buffer.from(counts.buffer));

