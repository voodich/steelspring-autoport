/* Parse only the selected variant; the full family is never copied into memory. */
(function(G){
'use strict';
const utf=new TextDecoder('utf-8',{fatal:true});
const id=(a,n)=>String.fromCharCode(a[n],a[n+1],a[n+2],a[n+3]);
function ok(v,s='Повреждён пакет предпросмотра'){if(!v)throw Error(s)}
const rd=a=>new DataView(a.buffer,a.byteOffset,a.byteLength);
function records(a){const d=rd(a);let p=8,out=new Map;ok(a.length>=8&&id(a,0)==='SSPK'&&d.getUint16(4,true)===1);
 for(let j=0;j<d.getUint16(6,true);j++){ok(p+12<=a.length);let k=id(a,p),n=d.getUint32(p+4,true);p+=12;ok(n>0&&n<=a.length-p&&!out.has(k));out.set(k,a.subarray(p,p+n));p+=n}ok(p===a.length);return out;}
async function catalog(blob){const head=async (p,n)=>new Uint8Array(await blob.slice(p,p+n).arrayBuffer());let h=await head(0,8);ok(h.length===8&&rd(h).getUint16(4,true)===1);
 if(id(h,0)==='SSPK'){ok(blob.size<=64*1048576);return [{p:0,n:blob.size}]}ok(id(h,0)==='SSPF'&&blob.size<=256*1048576);const count=rd(h).getUint16(6,true);ok(count>=3&&count<=129);
 let p=8,arr=[];for(let i=0;i<count;i++){h=await head(p,12);ok(h.length===12);let k=id(h,0),n=rd(h).getUint32(4,true);p+=12;ok(n&&n<=blob.size-p);if(k==='VARI'){ok(n<=64*1048576);arr.push({p,n})}else ok(i===0&&k==='FAMI'&&n<=96);p+=n}ok(p===blob.size&&arr.length===count-1);return arr;}
function parse(a){let chunks=records(a),car=chunks.get('CARB');ok(car&&car.length>=28&&id(car,0)==='SCAR');const d=rd(car),u=p=>d.getUint32(p,true),f=p=>d.getFloat32(p,true);
 const [nn,nb,nw,nv,ni]=[8,12,16,20,24].map(u);ok(nn<=512&&nb<=16384&&nw<=12&&nv<=120000&&ni<=600000&&ni%3===0);
 let ow=28+20*nn+24*nb,ov=ow+36*nw,oi=ov+68*nv;ok(oi+4*ni===car.length);let wheels=[];for(let i=0;i<nw;i++){let p=ow+36*i,anchor=u(p);ok(anchor<nn);let c=[0,1,2].map(j=>f(28+20*anchor+j*4)+f(p+4+j*4));wheels.push({c,r:f(p+16),w:f(p+20)})}
 let lamp=new Uint8Array(ni/3),glass=new Uint8Array(ni/3),uv=new Float32Array(nv*2).fill(-1),texture=null,lampCounts=[0,0,0,0],paneCount=0;
 let l=chunks.get('LAMP');if(l){let v=rd(l),p=40,get=()=>{ok(p+4<=l.length);const n=v.getUint32(p,true);p+=4;return n};ok(l.length>=56&&v.getUint32(4,true)===ni/3);
 for(let g=0;g<4;g++){let n=get();ok(n<=ni/3);lampCounts[g]=n;while(n--){let j=get();ok(j<lamp.length&&!lamp[j]);lamp[j]=g+1}}
 if(v.getUint32(0,true)===2){let n=get();ok(n<=nv);while(n--){let j=get(),b=get();ok(j<nv);uv[2*j]=(b&65535)/65535;uv[2*j+1]=(b>>>16)/65535}
 let runs=get(),k=0;ok(p+runs*3===l.length);texture=new Uint8Array(1048576);while(runs--){let n=v.getUint16(p,true),value=v.getUint8(p+2);p+=3;ok(n&&n<=texture.length-k);texture.fill(value,k,k+n);k+=n}ok(k===texture.length)}ok(p===l.length)}
 const g=chunks.get('GLAS');if(g){let v=rd(g),p=40,r=()=>{let n=v.getUint32(p,true);p+=4;return n};ok(g.length>=44&&v.getUint32(0,true)===1&&v.getUint32(4,true)===ni/3);paneCount=r();ok(paneCount<=ni/3);for(let z=0;z<paneCount;z++){let kind=r(),ns=r(),bs=r();p+=4;let nt=r();ok(ns<=nn&&bs<=nb&&nt<=ni/3);p+=4*(ns+bs);while(nt--){let t=r();ok(t<ni/3);glass[t]=kind+1}}ok(p===g.length)}
 // Expanded render vertices carry triangle-local lamp, glass and picking semantics. 
 const attrs=new Float32Array(ni*13),min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
 for(let k=0;k<ni;k++){let j=u(oi+4*k),t=(k/3)|0;ok(j<nv);let q=ov+68*j,b=13*k;for(let n=0;n<9;n++)attrs[b+n]=f(q+n*4);
 for(let n=0;n<3;n++){min[n]=Math.min(min[n],attrs[b+n]);max[n]=Math.max(max[n],attrs[b+n])}attrs[b+9]=lamp[t];attrs[b+10]=glass[t];attrs[b+11]=uv[2*j];attrs[b+12]=uv[2*j+1]}
 for(const z of wheels)for(let k=0;k<3;k++){let e=k?z.r:z.w*.5;min[k]=Math.min(min[k],z.c[k]-e);max[k]=Math.max(max[k],z.c[k]+e)}
 let wheelMesh=null,w=chunks.get('WHEL');if(w){let v=rd(w),n=v.getUint32(8,true),i=v.getUint32(12,true),p=16+36*n;ok(n<=60000&&i<=500000&&i%3===0&&p+i*4===w.length);wheelMesh=new Float32Array(i*9);
 for(let j=0;j<i;j++){let ix=v.getUint32(p+4*j,true);ok(ix<n);for(let c=0;c<9;c++)wheelMesh[9*j+c]=v.getFloat32(16+ix*36+c*4,true)}}
 let shadowMesh=null,sw=chunks.get('SHDW');if(sw){let sv=rd(sw);ok(sw.length>=44&&id(sw,0)==='SHDW'&&sv.getUint32(4,true)===1);let n=sv.getUint32(40,true);ok(n>0&&n<=ni/3&&sw.length===44+4*n);shadowMesh=new Float32Array(n*27);for(let i=0;i<n;i++){let t=sv.getUint32(44+4*i,true);ok(t<ni/3);for(let j=0;j<3;j++){let off=(3*t+j)*13;shadowMesh.set(attrs.subarray(off,off+9),i*27+j*9)}}}
 return {shadowMesh,name:utf.decode(chunks.get('NAME')),nw,ni,nv,nn,nb,wheels,wheelMesh,attrs,lampCounts,paneCount,min,max,texture,shadowChunk:chunks.get('SHDW')};}
 G.SSViewerData={catalog,parse};
})(globalThis);