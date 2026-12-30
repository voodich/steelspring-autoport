"""Optional private source SFX bank. Only selected local engine/exhaust WAV rows."""
import hashlib,math,pathlib,re,struct,wave
import numpy as np
from web_archive import open_data,data_size,hash_data
from autoport_geometry import safe_texture_ref
def require(x,msg):
    if not x:raise ValueError(msg)
def local_wav(root,raw):
    require(isinstance(raw,str) and len(raw)<=1024,'Bad source WAV path')
    s=raw.replace('\\','/')
    require(not s.startswith('//') and ':' not in s and '\x00' not in s,'External source WAV path')
    parts=s.lstrip('/').split('/')
    require(all(p not in ('','.', '..') for p in parts),'Unsafe source WAV reference')
    q=root.joinpath(*parts).resolve()
    require(q.is_relative_to(root.resolve()) and q.suffix.lower()=='.wav' and q.is_file() and data_size(q)<=32*1024*1024,'Source WAV unavailable in mod')
    return q
def converted_loop(f,target=36000):
    with open_data(f) as source,wave.open(source,'rb') as w:
        rate=w.getframerate();n=w.getnframes();channels=w.getnchannels()
        require(w.getsampwidth()==2 and channels in (1,2) and 16000<=rate<=96000 and .5*rate<n<12*rate,'Unsupported source WAV encoding/length')
        raw=np.frombuffer(w.readframes(n),'<i2').astype('f4').reshape(-1,channels)/32768.
    a=raw.mean(1);a-=float(a.mean())
    if rate!=target:
        # Basic anti-aliasing low-pass before interpolation when downsampling.
        if rate>target:
            cutoff=target/rate*.43;k=np.arange(-24,25);win=np.hanning(len(k));kernel=(2*cutoff*np.sinc(2*cutoff*k))*win;kernel/=kernel.sum();a=np.convolve(a,kernel,mode='same')
        count=int(len(a)*target/rate);a=np.interp(np.arange(count)*rate/target,np.arange(len(a)),a).astype('f4')
    s=int(.018*target);width=int(.045*target);margin=int(.018*target);shift=int(.10*target)
    head=a[s:s+width];window=a[len(a)-margin-width-shift:len(a)-margin]
    xy=np.correlate(window,head,'valid');sq=np.correlate(window*window,np.ones(width,'f4'),'valid')
    corr=xy/np.sqrt(np.maximum(1e-8,sq*np.dot(head,head)));k=int(np.argmax(corr + np.linspace(-.025,0,len(corr))))
    end=len(a)-margin-width-shift+k+width
    w=(.5-.5*np.cos(np.linspace(0,math.pi,width))).astype('f4')
    a=np.concatenate((a[s+width:end-width],a[end-width:end]*(1-w)+head*w));a-=a.mean()
    gain=min(.26/max(float(np.sqrt(np.mean(a*a))),.0001),.93/max(float(abs(a).max()),.0001))
    return np.rint((a*gain).clip(-.98,.98)*32767).astype('<i2')
def build_audio(root,files,names,load_relaxed):
    samples=[];report=[]
    root=root.resolve()
    for layer,name in enumerate(names):
        candidates=[q for q in files if q.name.casefold()==(name+'.sfxBlend2D.json').casefold() and q.is_relative_to(root)]
        require(len(candidates)==1,'Selected local blend table absent or ambiguous: '+name)
        blend=load_relaxed(candidates[0]);rows=blend.get('samples')
        require(isinstance(rows,list) and rows and isinstance(rows[0],list),'Unsupported source blend')
        # Runtime models throttle gain and filtering; first authored layer is
        # retained. If the second rows differ, mark approximation in report.
        first=rows[0];require(2<=len(first)<=64,'Source clip count outside supported range')
        unique={}
        for row in first:
            require(isinstance(row,list) and len(row)>=2,'Bad blend sample row')
            raw,rpm=row[:2];rpm=float(rpm)
            require(math.isfinite(rpm) and 300<=rpm<=15000,'Bad source sample RPM')
            unique.setdefault(rpm,raw)
        entries=sorted(unique.items())
        if len(entries)>32:entries=[entries[i] for i in np.linspace(0,len(entries)-1,32).round().astype(int)]
        require(len(entries)>=2,'Need distinct RPM samples')
        for rpm,raw in entries:
            f=local_wav(root,raw);pcm=converted_loop(f)
            m=re.search(r'(?:^|_)(\d{3,5})(?:[a-z]?)\.wav$',f.name,re.I)
            recorded=float(m.group(1)) if m else rpm
            if not (300<=recorded<=15000) or abs(recorded-rpm)>rpm*.33:recorded=rpm
            samples.append(struct.pack('<ffII',rpm,recorded,layer,len(pcm))+pcm.tobytes())
            report.append({'source':str(f.relative_to(root).as_posix()),'source_sha256':hash_data(f),'rpm':rpm,'recorded_rpm':recorded,'layer':layer,'frames':len(pcm),'first_load_layer_only':len(rows)>1 and rows[0]!=rows[1]})
    require(len(samples)<=64,'Too many source audio clips')
    data=struct.pack('<4sIII',b'SAUD',1,36000,len(samples))+b''.join(samples)
    require(len(data)<=16*1024*1024,'Audio bank too large')
    return data,{'selected_blends':names,'source_clips':report,'bytes':len(data),
                 'sha256':hashlib.sha256(data).hexdigest(),
                 'limits':'Local source WAV PCM16 only; no external game sound assets, music fetch or game scripts. Mono loop/resample and throttle approximation.'}

