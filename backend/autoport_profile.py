"""Literal-only BeamNG driveline reader and PWR1 wire encoder."""
import math
import numbers
import re
import struct

def num(v, var=None, default=None):
    if isinstance(v,str) and v.startswith("$") and var:
        # BeamNG vehicle wheel slots use a literal nil test for optional
        # track-width overrides. Only this bounded arithmetic subset is
        # supported; never execute Lua, evaluate arbitrary source or call functions.
        case=re.fullmatch(r'\$=\s*case\(\s*(\$[A-Za-z0-9_]+)\s*==\s*nil\s*,\s*(\$[A-Za-z0-9_]+(?:\s*[+*/-]\s*\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)?|[-+]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*(\$[A-Za-z0-9_]+)\s*\)',v)
        if case and case[1]==case[3]:
            if var.get(case[1]) is not None:return num(var[case[1]],default=default)
            fallback=case[2].strip()
            if fallback.startswith('$'):
                return num('$='+fallback if re.search(r'[+*/-]',fallback) else fallback,var,default)
            return num(float(fallback),default=default)
        unary=re.fullmatch(r'\$=\s*([+-])\s*(\$[A-Za-z0-9_]+)\s*',v)
        if unary:
            x=num(var.get(unary[2]))
            return default if x is None else (-x if unary[1]=='-' else x)
        m=re.fullmatch(r'\$=\s*(\$[A-Za-z0-9_]+)\s*([+*/-])\s*(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*',v)
        if m:
            x=num(var.get(m[1]));y=num(float(m[3]));op=m[2]
            v=default if x is None or y is None else x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x/y if y!=0 else default
        else:v=var.get(v,default)
    if not isinstance(v,numbers.Real) or isinstance(v,bool) or not math.isfinite(v):
        return default
    return float(v)

def clip(v,a,b):return max(a,min(b,v))

def variables(parts,config):
    out={}
    for p in parts.values():
        for r in table(p.get('variables',[])):
            name=r.get('name')
            val=num(r.get('default'))
            if isinstance(name,str) and val is not None:out[name]=val
    for k,v in (config.get('vars',{}) if isinstance(config.get('vars'),dict) else {}).items():
        if num(v) is not None:out[k]=num(v)
    return out

def table(t):
    if not isinstance(t,list):return
    h=None;props={}
    for item in t:
        if isinstance(item,dict):props.update(item);continue
        if not isinstance(item,list):continue
        if h is None:
            h=item;continue
        row=dict(props)
        for k,v in zip(h,item):
            if isinstance(k,str):row[k]=v
        for extra in item[len(h):]:
            if isinstance(extra,dict):row.update(extra)
        yield row

def value(obj,k,var,default=None):
    return num(obj.get(k),var,default) if isinstance(obj,dict) else default

def canonical_wheel(s):
    if not isinstance(s,str):return None
    s=s.lower().replace("front","f").replace("rear","r").replace("left","l").replace("right","r")
    m=re.search(r'(?:^|[_\s.-]|wheel|hub|tire|tyre)(fl|fr|rl|rr)(?:[12])?(?:$|[_\s.-])',s)
    if m:return m[1].upper()
    s=re.sub(r'[^a-z]','',s)
    return s[-2:].upper() if s[-2:] in ("fl","fr","rl","rr") and len(s)<=10 else None

def drive_graph(parts, all_outputs=False):
    devices={};connections={};output_nodes={}
    for p in parts.values():
        for r in table(p.get('powertrain')):
            name=r.get("name");typ=r.get("type")
            if not isinstance(name,str) or not isinstance(typ,str):continue
            devices[name]=(typ,r.get('inputName'),r)
            wheel=canonical_wheel(r.get('connectedWheel'))
            if wheel:
                connections[wheel]=name;output_nodes.setdefault(wheel,set()).add(name)
    # Some mods name shaft after wheel and declare connectedWheel in its dictionary.
    for p in parts.values():
        for n,o in p.items():
            if n in devices and isinstance(o,dict):
                w=canonical_wheel(o.get('connectedWheel'))
                if w:
                    connections[w]=n;output_nodes.setdefault(w,set()).add(n)
    # Single-output shafts use port 1 unless a selected JBeam override remaps
    # their output. Merely naming the parent does not transmit power to another
    # port (notably differential assemblies left installed on a passive axle).
    port_overrides={}
    for part in parts.values():
        for key,o in part.items():
            if key in devices and isinstance(o,dict) and 'outputPortOverride' in o:
                port_overrides[key]=o['outputPortOverride']
    def path(n):
        seen=set();route=[]
        while isinstance(n,str) and n in devices and n not in seen:
            seen.add(n);route.append(n);typ,parent,_=devices[n]
            if typ.lower() in ('combustionengine','electricmotor'):
                return route
            if isinstance(parent,str) and parent in devices and devices[parent][0].lower()=='shaft':
                selected=port_overrides.get(parent,devices[parent][2].get('outputPortOverride',[1]))
                index=devices[n][2].get('inputIndex',1)
                if (not isinstance(selected,list) or len(selected)!=1 or
                    type(selected[0]) is not int or type(index) is not int or index!=selected[0]):
                    return []
            n=parent
        return []
    if all_outputs:
        paths={(w if len(ns)==1 else w+':'+n):path(n) for w,ns in sorted(output_nodes.items()) for n in sorted(ns)}
    else:paths={w:path(n) for w,n in connections.items()}
    return devices,{w:p for w,p in paths.items() if p}

FIELDS=('reverse_ratio','final_drive','idle_rpm','redline_rpm','upshift_rpm','shift_seconds',
        'efficiency','shift_efficiency','converter_stall','boost_psi','boost_rise','drag_area','rolling_resistance')
def nominal_final_drive(config, driven_wheels, selected_parts=None):
    """Use only the explicit selected common part ID convention *_finaldrive_R_323.
    The ratio is inferred from its name, not a loaded JBeam numeric coefficient.
    All actually driven axles must declare the same ratio (runtime has one FDR).
    """
    parts=config.get('parts',{}) if isinstance(config,dict) else {}
    parts=parts if isinstance(parts,dict) else {}
    values=list(parts.values())
    # Active selected parts can supply defaults absent from .pc itself. An
    # explicit empty slot disables the default, just as resolve_parts does.
    for obj in (selected_parts or {}).values():
        for section in ('slots2','slots'):
            for row in table(obj.get(section)):
                slot=row.get('name',row.get('type',row.get('slotType')))
                if isinstance(slot,str) and slot not in parts:values.append(row.get('default'))
    ratios={}
    for v in values:
        if not isinstance(v,str):continue
        m=re.fullmatch(r'(?:[A-Za-z0-9._-]+_)?finaldrive_([FR])_(\d{3,4})',v,re.I)
        if not m:continue
        ratio=int(m[2])/100.;ax=m[1].upper()
        if .5<=ratio<=20:ratios.setdefault(ax,set()).add(ratio)
    wanted={w[0] for w in driven_wheels if isinstance(w,str) and w in ('FL','FR','RL','RR')}
    if not wanted or any(len(ratios.get(a,()))!=1 for a in wanted):return None
    vals={next(iter(ratios[a])) for a in wanted}
    return next(iter(vals)) if len(vals)==1 else None

def selected_final_drive(parts, config, objects, var, gearbox):
    """One fixed final ratio in PWR1: multiply each declared differential or
    shaft reduction once along *each* connected wheel-output route, never
    multiply parallel axles or reaction torque metadata. A missing ratio on
    an intermediate splitting differential is only an unparameterized unit
    splitter; require a numeric leaf-side differential or finalDriveRatio.
    Invalid/unequal/missing source reductions cannot claim source flag 4.
    """
    dev,paths=drive_graph(parts,all_outputs=True)
    evidence={};valid=True
    gb_raw=next((gearbox[k] for k in ('finalDriveRatio','finalDrive') if k in gearbox),None);gb=num(gb_raw,var)
    nominal=nominal_final_drive(config,{w[:2]:p for w,p in paths.items()},parts)
    for wheel,path in sorted(paths.items()):
        ratio=1.;stages=[];implicit=[];unresolved=[];proven_diff=False;object_ratio=False
        for name in path:
            kind,_,row=dev[name];kind=kind.lower();props=objects.get(name,{})
            if 'gearbox' in kind:break # selected gear ratios have their own fields
            if kind not in ('differential','shaft'):
                # Explicit torsion-reactor gearRatio can be a reaction torque
                # multiplier, not a second speed ratio. Do not double-count.
                continue
            keys=('gearRatio','finalDriveRatio','finalDrive') if kind=='differential' else ('gearRatio',)
            key=next((k for k in keys if k in props),None)
            rowkey=next((k for k in keys if k in row),None)
            raw=props[key] if key else row.get(rowkey)
            if raw is None:
                if key or rowkey:unresolved.append(name)
                elif kind=='differential':
                    if proven_diff:implicit.append(name)
                    else:unresolved.append(name)
                continue
            q=num(raw,var)
            if q is None or not .05<=q<=20:unresolved.append(name);continue
            ratio*=q;stages.append({'device':name,'ratio':q,'source':'selected JBeam object' if key else 'powertrain row'})
            proven_diff|=kind=='differential'
            object_ratio|=kind=='differential' and key is not None
        # An explicit gearbox finalDriveRatio is used only when there is no
        # separate numeric differential stage; never count a duplicate pair.
        if not proven_diff and gb_raw is not None and gb is not None and .5<=gb<=20:
            ratio*=gb;stages.append({'device':'gearbox.finalDriveRatio','ratio':gb,'source':'selected JBeam object'});proven_diff=True;object_ratio=True
        # A unit hub row is not evidence that a selected missing final-drive
        # part has ratio 1. Keep the nominal ID fallback or an estimate.
        # A lone literal unity powertrain row is often a stock placeholder
        # overridden by unavailable default JBeam. With no separate object
        # proof or selected source final ratio, keep compatibility fallback.
        unit_placeholder=abs(ratio-1)<1e-8 and (not object_ratio or (nominal is not None and abs(nominal-1)>1e-8))
        if not proven_diff or unresolved or not .5<=ratio<=20 or unit_placeholder:valid=False
        evidence[wheel]={'ratio':ratio if proven_diff and not unresolved else None,'stages':stages,'implicit_splitters':implicit,'unresolved':unresolved}
    known=[q['ratio'] for q in evidence.values() if q['ratio'] is not None]
    equal=bool(known) and all(math.isclose(x,known[0],rel_tol=1e-6,abs_tol=1e-6) for x in known)
    return (known[0] if valid and equal and len(known)==len(paths) else None),evidence,('unequal driven-wheel ratios' if len(known)>1 and not equal else 'unresolved or missing driven-wheel reduction')


def _source_gears(raw,var):
    """Do not collapse an unresolved intermediate forward gear into its neighbour.
    PWR1 stores forward, reverse separately and does not encode a neutral ratio.
    """
    if isinstance(raw,dict):
        indexed={}
        for key,x in raw.items():
            label=str(key).strip().lower()
            if label in ('r','reverse','-1'):i=-1
            elif label in ('n','neutral','0'):i=0
            elif re.fullmatch(r'(?:d|gear)?[1-9][0-9]?',label):i=int(re.search(r'[0-9]+',label)[0])
            else:return None,None
            if i in indexed:return None,None
            indexed[i]=x
        if (not indexed or any(val is None or (i<0 and val>=0) or (i==0 and val!=0) or (i>0 and val<=0) for i,x in indexed.items() for val in [num(x,var)]) or
            sorted(i for i in indexed if i>0)!=list(range(1,max(indexed)+1))):return None,None
        raw=[indexed.get(-1,0),indexed.get(0,0),*(indexed[i] for i in range(1,max(indexed)+1))]
    if not isinstance(raw,list) or not raw:return None,None
    vals=[num(x,var) for x in raw]
    if any(v is None or abs(v)>20 or 0<abs(v)<.05 for v in vals):return None,None
    forward=[v for v in vals if v>0];reverse=next((v for v in vals if v<0),None)
    if not 1<=len(forward)<=12 or any(a<b for a,b in zip(forward,forward[1:])):return None,None
    return forward,reverse


def _shift_value(ctrl,box,keys):
    for obj in (ctrl,box):
        for k in keys:
            if k in obj:return obj[k]
    return None


def _threshold_values(raw,count,var):
    if not isinstance(raw,list):return [num(raw,var)]*count
    vals=[num(v,var) for v in raw]
    # Some configurations reuse a longer controller table from another selected
    # gearbox. BeamNG tables with leading R/N/D1 placeholders must not shift
    # the D2/D3 entries when trimming a longer source table to this gearbox.
    if len(vals)>=count+2:vals=vals[2:]
    elif len(vals)==count+1:vals=vals[1:]
    return (vals+[None]*count)[:count]


def _shift_schedule(p,ctrl,box,var,warnings,max_rpm=None):
    idle,limit,count=p['idle_rpm'],p['redline_rpm'],len(p['forward'])
    if max_rpm is not None and idle+500<=max_rpm<limit:limit=max_rpm
    floor=idle+300;safe_max=limit-180 # engine positive torque taper starts here
    target=clip(.88*limit,floor,safe_max)
    raw=_shift_value(ctrl,box,('highShiftUpRPM','shiftUpRPM'))
    table=_threshold_values(raw,count,var)
    # PWR1 has a single upshift threshold: conservative projection of the
    # usable per-forward-gear thresholds (the top gear cannot upshift).
    valid=[v for v in table[:max(1,count-1)] if v is not None and v>=floor]
    requested=min(valid) if valid else None
    if requested is None or requested>=limit:up=target
    else:up=min(requested,safe_max)
    if requested is None or up!=requested or len(set(valid))>1:
        warnings.append('Gearbox upshift: selected '+str(requested)+'; runtime '+str(up)+' rpm (literal per-gear minimum if needed; 88% fallback for absent/unreachable threshold; before the 180 rpm torque taper)')
    p['upshift_rpm']=up
    raw_down=_shift_value(ctrl,box,('highShiftDownRPM','shiftDownRPM'))
    down=_threshold_values(raw_down,count,var)
    p['downshift_rpm']=[0.]+[clip(v if v is not None and v>=0 else limit*.45,0,up-1) for v in down[1:]]
    p['shift_strategy']={'selected_up_rpm':requested,'runtime_up_rpm':up,'torque_taper_start_rpm':safe_max,'fallback_down_rpm':min(limit*.45,up-1)}


def infer_profile(parts,config,mass,width,height,wheel_names,warnings):
    var=variables(parts,config);dev,paths=drive_graph(parts);flags=0
    if paths:flags|=32
    # Merge named dictionaries in selected traversal order: selected ECU patches override defaults.
    objects={}
    for p in parts.values():
        for k,v in p.items():
            if isinstance(v,dict):
                obj=objects.setdefault(k,{})
                for field,x in v.items():
                    # Selected JBeam parts can adjust earlier literal fields;
                    # supported numeric modifiers preserve the chosen ECU/tune.
                    if field.startswith(('$+','$-','$*')):
                        target=field[2:];base=num(obj.get(target),var);q=num(x,var)
                        if base is not None and q is not None:
                            obj[target]=base+q if field[1]=='+' else base-q if field[1]=='-' else base*q
                    else:obj[field]=x
    chosen_route=next(iter(paths.values()),[])
    motors=[n for n in chosen_route if dev[n][0].lower() in ('combustionengine','electricmotor')]
    if not motors:motors=[n for n,d in dev.items() if d[0].lower() in ('combustionengine','electricmotor')]
    motor=objects.get(motors[0],{}) if motors else objects.get('mainEngine',{})
    gear_names=[n for n in chosen_route if 'gearbox' in dev[n][0].lower()]
    if not gear_names:gear_names=[n for n,d in dev.items() if 'gearbox' in d[0].lower()]
    gearbox={**dev[gear_names[0]][2],**objects.get(gear_names[0],{})} if gear_names else objects.get('gearbox',{})
    diffs=[n for n in chosen_route if 'differential' in dev[n][0].lower()]
    differential=objects.get(diffs[0],{}) if diffs else {}
    p={};rpm=value(motor,'idleRPM',var)
    limit=value(motor,'revLimiterRPM',var,value(motor,'maxRPM',var))
    if rpm is not None and limit is not None and 200<=rpm<=6000 and rpm+500<=limit<=25000:
        flags|=8;p['idle_rpm']=rpm;p['redline_rpm']=limit
    else:
        p['idle_rpm']=850;p['redline_rpm']=6500;warnings.append('Idle/redline estimated; no usable literal engine RPM limits')
    ctrl=objects.get('vehicleController',{})
    curve={}
    for row in motor.get('torque',[]) if isinstance(motor.get('torque'),list) else []:
        if not isinstance(row,list) or len(row)<2:continue
        r,t=num(row[0],var),num(row[1],var)
        if r is not None and t is not None and 0<=r<=30000 and 0<=t<=8000:curve[r]=t
    if len(curve)>=2:
        c=sorted(curve.items())
        if c[0][0]>p['idle_rpm']:c.insert(0,(0,0))
        if c[-1][0]<p['idle_rpm']+300 or max(t for _,t in c)<=0:curve={}
        else:
            if len(c)>128:c=[c[round(i*(len(c)-1)/127)] for i in range(128)]
            p['torque']=c;flags|=1
    else:curve={}
    if not curve:
        peak=clip(mass*.18,105,620);lim=p['redline_rpm']
        p['torque']=[(0,0),(p['idle_rpm'],peak*.48),(lim*.4,peak*.88),(lim*.68,peak),(lim,peak*.73)]
        p['torque']=sorted(dict(p['torque']).items());warnings.append('Engine torque estimated from reduced mass; source dynamic/absent torque unsupported')
    # Use the selected powertrain device, not an arbitrary unselected file.
    ratios=gearbox.get('gearRatios')
    forward,reverse=_source_gears(ratios,var)
    if forward is not None:
        p['forward']=forward;p['reverse_ratio']=reverse if reverse is not None else -3.2
        if reverse is not None:flags|=2
        else:warnings.append('Selected forward ratios preserved; reverse ratio missing, estimated -3.2')
    else:
        p['forward']=[3.5,2.1,1.42,1.02,.82,.68];p['reverse_ratio']=-3.2
        warnings.append('Six-speed compatibility gearbox estimate: no complete supported forward ratio table (dynamic, missing, CVT or invalid); not a source gearbox')
    final,ratio_evidence,ratio_issue=selected_final_drive(parts,config,objects,var,gearbox)
    p['final_drive_paths']=ratio_evidence
    if final is not None:
        p['final_drive']=final;flags|=4;p['final_drive_provenance']='literal selected driven paths; per-output ratio products agree'
    else:
        # Preserve the old compatibility reduction where valid rather than
        # silently substitute another axle/average. No proof flag for unequal
        # axle ratios or incomplete paths in the single-ratio game format.
        previous=value(differential,'gearRatio',var,value(gearbox,'finalDriveRatio',var))
        nominal=nominal_final_drive(config,paths,parts)
        # Older transaxles specify a unit front differential and place the
        # author's intended final reduction directly on its upstream reaction
        # device. Prefer this to the generic 3.7 *only as an explicit estimate*.
        # Don't multiply reaction metadata into a non-unit differential or
        # claim exact speed ratio when stock engine device behaviour is absent.
        candidates=[]
        for wheel,path in paths.items():
            e=ratio_evidence.get(wheel,{})
            if e.get('unresolved') or e.get('ratio') is None or ':' in wheel:break
            candidate=e['ratio']
            if abs(candidate-1)<1e-8:
                if len(e['stages'])!=1:break
                leaf=e['stages'][0]['device'];parent=dev[leaf][1]
                if dev[leaf][0].lower()!='differential' or parent not in dev or dev[parent][0].lower()!='torsionreactor':break
                candidate=num(objects.get(parent,{}).get('gearRatio',dev[parent][2].get('gearRatio')),var)
                if candidate is None or not 1.01<=candidate<=20:break
                e['reaction_ratio_hint']={'device':parent,'ratio':candidate}
            candidates.append(candidate)
        reaction_hint=(bool(candidates) and len(paths)==len(ratio_evidence)==len(candidates)
                       and any('reaction_ratio_hint' in e for e in ratio_evidence.values())
                       and all(math.isclose(v,candidates[0],rel_tol=1e-6) for v in candidates))
        if reaction_hint and previous is None and nominal is None:
            p['final_drive']=candidates[0];p['final_drive_provenance']='compatibility estimate from unit differential and selected upstream reaction-device gearRatio, not a verified speed ratio'
        elif previous is not None and .5<=previous<=20:
            p['final_drive']=previous;p['final_drive_provenance']='compatibility single-ratio approximation: '+ratio_issue
        elif nominal is not None:
            p['final_drive']=nominal;p['final_drive_provenance']='nominal selected final-drive part code: '+ratio_issue
        else:
            p['final_drive']=3.7;p['final_drive_provenance']='estimated runtime fallback: '+ratio_issue
        warnings.append('Final drive not fully representable/proven: '+ratio_issue+'; using '+str(p['final_drive'])+' for compatibility only')
    _shift_schedule(p,ctrl,gearbox,var,warnings,value(motor,'maxRPM',var))
    duration=value(gearbox,'gearChangeTime',var,value(ctrl,'shiftTime',var))
    eff=value(gearbox,'shiftEfficiency',var)
    loss=value(gearbox,'torqueLossCoef',var)
    diffloss=value(differential,'torqueLossCoef',var,0)
    if duration is not None or eff is not None or loss is not None:flags|=64
    p['shift_seconds']=clip(duration if duration is not None else .25,.04,2)
    p['shift_efficiency']=clip(eff if eff is not None else .84,.1,1)
    p['efficiency']=clip((1-(loss if loss is not None else .04))*(1-diffloss),.25,1)
    conv=objects.get('torqueConverter',{})
    p['converter_stall']=clip(value(conv,'stallTorqueRatio',var,1.15),1,3)
    turbo=objects.get('turbocharger',objects.get('turboCharger',{}))
    boost=value(turbo,'wastegateStart',var)
    rise=value(turbo,'pressureRatePSI',var,value(turbo,'pressureRate',var))
    if boost is not None and 0<=boost<=45:flags|=16
    p['boost_psi']=clip(boost if boost is not None else 0,0,45)
    p['boost_rise']=clip(rise if rise is not None else 24,.1,200)
    p['drag_area']=clip(width*height*.82*.31,.22,4)
    p['rolling_resistance']=.013
    p['source_flags']=flags
    p['driven_wheels']=sorted(w for w in paths if w in wheel_names)
    if not p['driven_wheels']:warnings.append('Driven-wheel graph unavailable; estimated axle selection')
    if len(motors)>1 or any(dev[m][0].lower()=='electricmotor' for m in motors):
        warnings.append('Multiple motors/EV reduced to one torque curve; dynamic motor and electrical behavior not translated')
    if len(set(d for path in paths.values() for d in path if 'differential' in dev[d][0].lower()))>1:
        warnings.append('Multi-axle torque distribution reduced to driven-wheel flags and one final-drive ratio')
    return p

def named_tire_dimensions(config):
    """Nominal tire dimensions encoded in explicit source part names. Used
    only when missing game/common tire definitions contain no literal radius.
    Metric width/profile/rim and unambiguous imperial drag diameter/width/rim.
    """
    parts=config.get('parts',{}) if isinstance(config,dict) else {}
    out={};ambiguous=set()
    for val in parts.values() if isinstance(parts,dict) else ():
        if not isinstance(val,str):continue
        m=re.fullmatch(r'tire_([FR])_(\d{2,3})_(\d{1,2})_(\d{2})(?:_[A-Za-z0-9_]+)?',val,re.I)
        if not m:continue
        ax=m[1].upper();x,y,z=map(float,m.groups()[1:])
        if 125<=x<=455 and 20<=y<=95 and 12<=z<=30:
            width=x/1000;radius=(z*.0254+2*width*y/100)/2
        elif 20<=x<=45 and 5<=y<=20 and 12<=z<x and 'drag' in val.lower():
            width=y*.0254;radius=x*.0254/2
        else:continue
        key=(radius,width,val)
        if ax in out and out[ax][:2]!=key[:2]:ambiguous.add(ax)
        else:out[ax]=key
    return {k:v for k,v in out.items() if k not in ambiguous}

def wheel_setup(parts,config,order,raw=None,warnings=None):
    var=variables(parts,config);raw=raw or {};warnings=warnings if warnings is not None else []
    default=lambda:dict(friction=1.,sliding=1.,brake=-1.,parking=-1.,inertia=0.,generated_mass=0.,spring=None,damping=None,provenance=[])
    setup={n:default() for n in order};named_sizes=named_tire_dimensions(config)
    # Group axle-only property blocks by selected part/slot, not vehicle name.
    axle_props={'F':{},'R':{}};explicit_brakes={'F':{},'R':{}};hub_rows={n:{} for n in order};row_tires={n:{} for n in order};row_hubs={n:{} for n in order}
    tire={'F':{},'R':{}};hub={'F':{},'R':{}}
    keys=('frictionCoef','slidingFrictionCoef','brakeTorque','parkingTorque','radius','tireWidth','nodeWeight','hubNodeWeight','hubRadius','numRays')
    for name,obj in parts.items():
        slot=str(obj.get('slotType',''))+'_'+name
        match=re.search(r'(?:^|_)([FR])(?:_|$)',slot,re.I);ax=match[1].upper() if match else None
        b=obj.get('pressureWheels',[]);props={}
        if isinstance(b,list):
            for i in b:
                if isinstance(i,dict):props.update({k:v for k,v in i.items() if k in keys})
        if ax and props:
            if 'hubNodeWeight' in props or 'hubRadius' in props:hub[ax].update(props)
            elif 'radius' in props or 'tireWidth' in props:tire[ax].update(props)
            else:axle_props[ax].update({k:v for k,v in props.items() if k in ('brakeTorque','parkingTorque')})
        if ax and 'brake' in slot.lower():
            explicit_brakes[ax].update({k:v for k,v in props.items() if k in ('brakeTorque','parkingTorque')})
        for row in table(b):
            n=canonical_wheel(row.get('name'))
            if n not in setup:continue
            q=setup[n]
            for field in ('radius','tireWidth','frictionCoef','slidingFrictionCoef','nodeWeight'):
                if num(row.get(field),var) is not None:row_tires[n][field]=row[field]
            for field in ('numRays','hubNodeWeight','hubRadius'):
                if num(row.get(field),var) is not None:row_hubs[n][field]=row[field]
            endpoints=(row.get('node1:',row.get('node1')),row.get('node2:',row.get('node2')))
            if all(isinstance(x,str) for x in endpoints):
                hub_rows[n][str(row.get('name'))]=(tuple(sorted(endpoints)),num(row.get('wheelOffset'),var,0))
            for key,source in (('brake','brakeTorque'),('parking','parkingTorque')):
                v=num(row.get(source),var)
                if v is not None and 0<=v<=25000:q[key]=v;q['provenance'].append(source+' row')
        for row in table(obj.get('beams')):
            label=str(row.get('name','')).lower();n=canonical_wheel(label)
            if n not in setup or not (label.startswith('spring') or label.startswith(('damper','shock'))):continue
            q=setup[n];kind='spring' if label.startswith('spring') else 'damping';field='beamSpring' if kind=='spring' else 'beamDamp'
            v=num(row.get(field),var)
            if v is None or v<=0:continue
            if kind=='damping':v=(v+num(row.get('beamDampRebound'),var,v))*.5
            endpoints=[row.get('id1:',row.get('id1')),row.get('id2:',row.get('id2'))];axis2=1.
            if all(x in raw for x in endpoints):
                a,b=(raw[x]['pos'] for x in endpoints);dv=[float(a[i])-float(b[i]) for i in range(3)];d2=sum(x*x for x in dv)
                if d2>1e-8:axis2=dv[1]*dv[1]/d2
            if axis2<.15:continue
            q[kind]=clip(v*axis2,18000,120000) if kind=='spring' else clip(v*axis2,2200,9000)
            q['provenance'].append(label+': axial coefficient projected vertically (reduced wheel model)')
    for n,q in setup.items():
        ax=n[0];t={**row_tires[n],**tire[ax]};r={**row_hubs[n],**hub[ax]};br={**axle_props[ax],**explicit_brakes[ax]}
        for key,source in (('friction','frictionCoef'),('sliding','slidingFrictionCoef')):
            v=num(t.get(source),var)
            if v is not None and .1<=v<=3:q[key]=v;q['provenance'].append(source+' tire')
        for key,source in (('brake','brakeTorque'),('parking','parkingTorque')):
            v=num(br.get(source),var)
            if v is not None and 0<=v<=25000:q[key]=v;q['provenance'].append(source+' selected axle')
            elif source in explicit_brakes[ax]:
                q[key]=-1.;warnings.append(f'{n}: selected brake value unresolved; runtime brake fallback used instead of suspension placeholder')
        rays=num(r.get('numRays'),var);hm=num(r.get('hubNodeWeight'),var);tm=num(t.get('nodeWeight'),var);hr=num(r.get('hubRadius'),var);tr=num(t.get('radius'),var)
        if rays is not None and 4<=rays<=128 and hm is not None and 0<hm<=10 and tm is not None and 0<tm<=10 and hr is not None and .05<=hr<=1.2 and tr is not None and .15<=tr<=1.2:
            m=2*rays*(hm+tm);I=2*rays*(hm*hr*hr+tm*tr*tr)
            if 1<=m<=180 and .1<=I<=30:q['generated_mass']=m;q['inertia']=I;q['provenance'].append('estimated two source hub/tire ray rings')
        for key in ('radius','tireWidth'):
            v=num(t.get(key),var)
            if v is not None:q[key]=v
        if ax in named_sizes and ('radius' not in q or 'tireWidth' not in q):
            nominal_radius,nominal_width,source_name=named_sizes[ax]
            if 'radius' not in q:q['radius']=nominal_radius
            if 'tireWidth' not in q:q['tireWidth']=nominal_width
            q['provenance'].append('nominal tire dimensions from selected part code '+source_name)
        # Numbered twin tires on the same pair of hub nodes form one reduced wheel.
        dual=list(hub_rows[n].values())
        if len(dual)>1 and len({x[0] for x in dual})==1:
            q['dual_count']=len(dual)
            if q['generated_mass']>0:q['generated_mass']*=len(dual)
            if q['inertia']>0:
                q['inertia']=min(30.,q['inertia']*len(dual))
            width=q.get('tireWidth');offs=[x[1] for x in dual]
            if width is not None:q['tireWidth']=min(.8,width+max(offs)-min(offs))
            q['provenance'].append(f'{len(dual)} source tires share one hub; reduced combined width and rotational mass (bounded inertia)')
            warnings.append(f'{n}: twin tire pair shares one physical hub; merged into equivalent wheel; per-axle twin wheel visuals not reproduced')
    return setup

def fuel_mass_estimate(parts,config):
    var=variables(parts,config)
    for p in parts.values():
        for v in p.values():
            if not isinstance(v,dict) or v.get('energyType') not in ('gasoline','diesel'):continue
            capacity=num(v.get('fuelCapacity'),var);start=num(v.get('startingFuelCapacity'),var)
            if capacity is not None and start is not None and 0<=start<=capacity<=500:
                return start*(.745 if v['energyType']=='gasoline' else .835) # typical kg/L, reported estimate
    return 0.

def pack_powertrain(p):
    gear=list(p['forward']);down=list(p['downshift_rpm']);curve=list(p['torque'])
    if not (1<=len(gear)<=12 and len(down)==len(gear) and 2<=len(curve)<=128):
        raise ValueError('Invalid PWR1 counts')
    ss=p['source_flags']
    if type(ss)!=int or not 0<=ss<=127:raise ValueError('Invalid PWR1 flags')
    vals=[p[k] for k in FIELDS]
    ranges=[(-20,-.05),(.5,20),(200,6000),(1000,25000),(500,25000),(.04,2),(.25,1),(.1,1),(1,3),(0,45),(.1,200),(.1,8),(.002,.08)]
    if not all(num(x) is not None and a<=x<=b for x,(a,b) in zip(vals,ranges)):
        raise ValueError('Invalid PWR1 coefficients')
    if not vals[2]+500<=vals[3] or not vals[2]+300<=vals[4]<=vals[3]:raise ValueError('Invalid PWR1 RPM')
    if not all(num(x) is not None and .05<=x<=20 for x in gear) or any(a<b for a,b in zip(gear,gear[1:])):raise ValueError('Invalid gear order')
    if not all(num(x) is not None and 0<=x<=vals[4] for x in down):raise ValueError('Invalid downshift')
    if not all(num(r) is not None and num(t) is not None and 0<=r<=30000 and 0<=t<=8000 for r,t in curve) or any(a[0]>=b[0] for a,b in zip(curve,curve[1:])):raise ValueError('Invalid torque')
    if curve[0][0]>vals[2] or curve[-1][0]<vals[2]+300 or max(t for r,t in curve)<=0:raise ValueError('No usable torque')
    tune=p.get('wheel_tune',[])
    extra=b''
    if tune:
        if not 1<=len(tune)<=16:raise ValueError('Invalid PWR1 wheel count')
        extra=struct.pack('<I',len(tune))
        for q in tune:
            w=[q[k] for k in ('friction','sliding','brake','parking','inertia')]
            if not all(num(x) is not None and a<=x<=b for x,(a,b) in zip(w,((.1,3),(.1,3),(-1,25000),(-1,25000),(0,30)))) or any(-1<x<0 for x in w[2:4]):raise ValueError('Invalid PWR1 wheel tuning')
            extra+=struct.pack('<5f',*w)
    return struct.pack('<4s4I13f',b'PWR1',2 if tune else 1,ss,len(gear),len(curve),*vals)+struct.pack('<%df'%(len(gear)*2+len(curve)*2),*gear,*down,*[x for pair in curve for x in pair])+extra
