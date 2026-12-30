"""Safe exact-source polygon triangulation fallback.
Only zero-length/collinear boundary artifacts and numeric-scale issues are
recovered. Self-crossing boundaries remain unsupported. Collinear vertices
are reinserted into boundary-edge triangles to preserve authored attributes.
"""
import numpy as np
from carbin import triangles_poly,FormatError
def _side(a,b,c):
    return float((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
def _area(p):
    return float(np.sum(p[:,0]*np.roll(p[:,1],-1)-np.roll(p[:,0],-1)*p[:,1]))
def _between(a,b,c,eps):
    return abs(_side(a,b,c))<=eps and np.dot(b-a,b-c)<=eps
def _simple(plane,keep,eps):
    n=len(keep)
    for i in range(n):
        a,b=plane[keep[i]],plane[keep[(i+1)%n]]
        for j in range(i+1,n):
            if j==i+1 or (i==0 and j==n-1):continue
            c,d=plane[keep[j]],plane[keep[(j+1)%n]]
            ac,ad,ca,cb=_side(a,b,c),_side(a,b,d),_side(c,d,a),_side(c,d,b)
            if ac*ad<0 and ca*cb<0:return False
            if _between(a,c,b,eps) or _between(a,d,b,eps) or _between(c,a,d,eps) or _between(c,b,d,eps):return False
    return True
def source_polygon(points):
    """Return original corner indices and a recovery label (or None)."""
    p=np.asarray(points,'f8')
    try:return triangles_poly(p.tolist(),list(range(len(p)))),None
    except FormatError as original:
        if len(p)<3 or len(p)>256 or not np.isfinite(p).all():raise
        span=max(float(np.ptp(p,axis=0).max()),1e-30);q=(p-p.mean(0))/span
        sv=np.linalg.svd(q,compute_uv=False)
        if len(sv)<2 or sv[1]<=1e-10:return [],'zero-area-collinear'
        # Newell normal and dominant projection as the original ear clip.
        n=np.sum(np.cross(q,np.roll(q,-1,axis=0)),axis=0);axis=int(np.argmax(np.abs(n)))
        if abs(n[axis])<1e-10:raise original
        plane=q[:,[k for k in range(3) if k!=axis]]
        src_area=_area(plane)
        if abs(src_area)<1e-10:raise original
        # Exact adjacent positions only; zero-length edges have no area.
        cyc=[]
        for i in range(len(p)):
            if not cyc or not np.array_equal(p[i],p[cyc[-1]]):cyc.append(i)
        if len(cyc)>1 and np.array_equal(p[cyc[0]],p[cyc[-1]]):cyc.pop()
        if len(cyc)<3:return [],'zero-area-duplicate'
        clean=list(cyc);eps=1e-10
        # Remove only intermediate points on a straight original 3D edge.
        changed=True
        while changed and len(clean)>3:
            changed=False
            for j,b in enumerate(clean):
                a,c=clean[j-1],clean[(j+1)%len(clean)]
                ab=q[b]-q[a];bc=q[c]-q[b]
                if np.linalg.norm(np.cross(ab,bc))<=eps and np.dot(ab,bc)>=-eps:
                    clean.pop(j);changed=True;break
        if not _simple(plane,clean,eps):raise original
        try:raw=triangles_poly(q.tolist(),clean)
        except FormatError:raise original
        result=[tuple(clean[x] for x in tri) for tri in raw]
        # Put collinear source corners back into their own edge triangles;
        # no UV/normal/color interpolation vertex is discarded on that edge.
        pos={a:i for i,a in enumerate(cyc)}
        for j,a in enumerate(clean):
            c=clean[(j+1)%len(clean)];idx=(pos[a]+1)%len(cyc);inside=[]
            while cyc[idx]!=c:inside.append(cyc[idx]);idx=(idx+1)%len(cyc)
            if not inside:continue
            hit=None
            for k,tri in enumerate(result):
                for v in range(3):
                    x,y=tri[v],tri[(v+1)%3]
                    if (x,y)==(a,c) or (x,y)==(c,a):hit=(k,v,x,y,tri[(v+2)%3]);break
                if hit:break
            if hit is None:raise original
            k,v,x,y,op=hit;chain=[x]+(inside if x==a else inside[::-1])+[y]
            result[k:k+1]=[(j0,j1,op) for j0,j1 in zip(chain,chain[1:])]
        sign=1 if src_area>0 else -1
        areas=[_side(plane[a],plane[b],plane[c]) for a,b,c in result]
        if any(s*sign< -1e-8 for s in areas) or abs(sum(areas)-src_area)>max(1e-8,abs(src_area)*1e-5):raise original
        return result,'exact-boundary-cleanup' if len(clean)!=len(p) else 'numeric-scale-earclip'
