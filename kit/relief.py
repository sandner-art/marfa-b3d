"""Flat-sided objects from traced outlines: tools, props, blades, panels.
Trace the side view in picture pixels, give a half width for every point, and `relief` lifts the outline to a half body;
the other half is its mirror image. Use set_scale(...) first: metres per pixel and the pixel that becomes the origin."""
import math, numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
from .shape import piece,X,use,xf,R,Tr
S=.001; CX=CY=0.; MM=.001
def set_scale(metres_per_pixel,cx,cy):
    global S,CX,CY
    S,CX,CY=metres_per_pixel,cx,cy
# ---------- 2D helpers ----------
def path(pts, n=4, closed=True):
    """polygon with optional corner radius (x,y,r)"""
    out=[]; N=len(pts)
    for i,p in enumerate(pts):
        if len(p)==2 or (not closed and i in (0,N-1)): out.append((p[0],p[1])); continue
        a=np.array(pts[i-1][:2],float); b=np.array(p[:2],float); c=np.array(pts[(i+1)%N][:2],float); r=p[2]
        u=(a-b); lu=np.linalg.norm(u); u/=lu; v=(c-b); lv=np.linalg.norm(v); v/=lv
        ang=math.acos(max(-1,min(1,float(u@v)))); t=min(r/math.tan(ang/2),lu*.48,lv*.48); r=t*math.tan(ang/2)
        cen=b+(u+v)/np.linalg.norm(u+v)*(r/math.sin(ang/2))
        p0=b+u*t-cen; p1=b+v*t-cen
        a0=math.atan2(p0[1],p0[0]); a1=math.atan2(p1[1],p1[0]); da=(a1-a0+math.pi)%(2*math.pi)-math.pi
        for k in range(n+1):
            aa=a0+da*k/n; out.append((cen[0]+r*math.cos(aa),cen[1]+r*math.sin(aa)))
    return out
def spline(pts, step=8.0, closed=False):
    P=[np.array(p,float) for p in pts]; N=len(P); out=[]
    rng=range(N if closed else N-1)
    for i in rng:
        if closed: a,b,c,d=P[i-1],P[i],P[(i+1)%N],P[(i+2)%N]
        else:
            b,c=P[i],P[i+1]; a=P[i-1] if i>0 else 2*b-c; d=P[i+2] if i+2<N else 2*c-b
        # centripetal catmull-rom
        t0=0; t1=t0+max(np.linalg.norm(b-a),1e-6)**.5; t2=t1+max(np.linalg.norm(c-b),1e-6)**.5; t3=t2+max(np.linalg.norm(d-c),1e-6)**.5
        n=max(1,int(round(np.linalg.norm(c-b)/step)))
        for k in range(n):
            t=t1+(t2-t1)*k/n
            A1=(t1-t)/(t1-t0)*a+(t-t0)/(t1-t0)*b; A2=(t2-t)/(t2-t1)*b+(t-t1)/(t2-t1)*c; A3=(t3-t)/(t3-t2)*c+(t-t2)/(t3-t2)*d
            B1=(t2-t)/(t2-t0)*A1+(t-t0)/(t2-t0)*A2; B2=(t3-t)/(t3-t1)*A2+(t-t1)/(t3-t1)*A3
            q=(t2-t)/(t2-t1)*B1+(t-t1)/(t2-t1)*B2; out.append((q[0],q[1]))
    if not closed: out.append(tuple(P[-1]))
    return out
def resample(ch, n):
    A=np.array(ch,float); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(A,axis=0),axis=1))]
    t=np.linspace(0,L[-1],n) if np.isscalar(n) else np.asarray(n)*L[-1]
    return np.c_[np.interp(t,L,A[:,0]),np.interp(t,L,A[:,1])]
def ribbed(ch, teeth, depth, side):
    """put grooves into an open chain; side = +1/-1 for the direction of the cut"""
    fr=[]; dep=[]
    for i in range(teeth):
        for f,d in ((0,0),(.58,0),(.68,1),(.92,1)): fr.append((i+f)/teeth); dep.append(d)
    fr.append(1); dep.append(0)
    P=resample(ch,np.array(fr)); T=np.gradient(P,axis=0); 
    Q=resample(ch,np.clip(np.array(fr)+.01,0,1))-resample(ch,np.clip(np.array(fr)-.01,0,1)); Q/=np.linalg.norm(Q,axis=1)[:,None]
    N=np.c_[-Q[:,1],Q[:,0]]*side
    return [tuple(p) for p in P+N*(np.array(dep)*depth)[:,None]]
def dist(P, ch, closed=False):
    P=np.asarray(P,float); A=np.asarray(ch,float); B=np.roll(A,-1,0)
    if not closed: A,B=A[:-1],B[:-1]
    best=np.full(len(P),1e9)
    for a,b in zip(A,B):
        ab=b-a; l=ab@ab
        if l<1e-12: continue
        t=np.clip(((P-a)@ab)/l,0,1); d=P-(a+t[:,None]*ab); best=np.minimum(best,(d*d).sum(1))
    return np.sqrt(best)
def inside(P, poly):
    P=np.asarray(P,float); A=np.asarray(poly,float); B=np.roll(A,-1,0); r=np.zeros(len(P),bool); x,y=P[:,0],P[:,1]
    for (x0,y0),(x1,y1) in zip(A,B):
        if y0==y1: continue
        r^=((y0>y)!=(y1>y))&(x<(x1-x0)*(y-y0)/(y1-y0)+x0)
    return r
def sdf(P, poly): 
    d=dist(P,poly,True); return np.where(inside(P,poly),d,-d)
def area(poly):
    A=np.asarray(poly); B=np.roll(A,-1,0); return .5*(A[:,0]*B[:,1]-B[:,0]*A[:,1]).sum()
def offset(ch, d, closed, inpoly=None, sgn=None):
    """pieces of the inward offset of a chain, cleaned by distance"""
    A=np.array(ch,float); N=len(A)
    if sgn is None: sgn=1 if area(A)>0 else -1
    pts=[]
    for i in range(N):
        p=A[i]; a=A[i-1] if (closed or i>0) else None; b=A[(i+1)%N] if (closed or i<N-1) else None
        ns=[]
        for u,v in ((a,p),(p,b)):
            if u is None or v is None: continue
            e=v-u; l=np.linalg.norm(e)
            if l<1e-9: continue
            ns.append(np.array([-e[1],e[0]])/l*sgn)
        n=sum(ns); l=np.linalg.norm(n)
        if l<1e-6: continue
        n/=l; c=max(.5,float(n@ns[0])); pts.append(p+n*d/c)
    pts=np.array(pts); ok=dist(pts,A,closed)>=d*.97
    if inpoly is not None: ok&=inside(pts,inpoly)
    out=[]; M=len(pts)
    for i in range(M if closed else M-1):
        j=(i+1)%M
        if ok[i] and ok[j]:
            if np.linalg.norm(pts[i]-pts[j])<.05: continue
            m=(pts[i]+pts[j])[None]/2
            if dist(m,A,closed)[0]>=d*.85: out.append((tuple(pts[i]),tuple(pts[j])))
    return out
def circle(x,y,r,n): return [(x+r*math.cos(2*math.pi*k/n),y+r*math.sin(2*math.pi*k/n)) for k in range(n)]
def st(d,w): return np.clip(d/w,0,1)
def smooth(t): t=np.clip(t,0,1); return t*t*(3-2*t)
def tab(y,t): return np.interp(y,[a for a,_ in t],[b for _,b in t])


def w3(x_mm, px, py): return (x_mm*MM, (px-CX)*S, (CY-py)*S)
class Half:
    def __init__(s): s.v=[]; s.f=[]; s.pid=[]; s.grp=[]; s.uv=[]   # uv: None or list of metre coords
    def add(s, verts, faces, pid, grp, uvs):
        o=len(s.v); s.v+=verts
        for f,u in zip(faces,uvs):
            s.f.append([i+o for i in f]); s.pid.append(pid); s.grp.append(grp); s.uv.append(u)

def over(poly, fn, w, extra=(), closed=True):
    """inside poly the height becomes fn(h,P), blended over a wall of width w"""
    return dict(poly=[tuple(p) for p in poly], fn=fn, w=w, extra=list(extra))

def relief(H, outline, hf, pid, grp, holes=(), feats=(), lines=(), bevels=(), bw=2.0, bd=.5, grid=None, base=0.0, channel=None, soft=(), dish=None):
    """triangulate the outline with all feature lines and lift each vertex to x = height(p)"""
    outline=[tuple(p) for p in outline]; holes=[[tuple(p) for p in h] for h in holes]
    V=[];E=[]
    def seg(a,b): V.extend([a,b]); E.append((len(V)-2,len(V)-1))
    def ch(c,closed): 
        n=len(c)
        for i in range(n if closed else n-1): seg(c[i],c[(i+1)%n])
    ch(outline,True)
    for h in holes: ch(h,True)
    for c in lines: ch(c,False)
    def inb(P):
        r=inside(P,outline)
        for h in holes: r&=~inside(P,h)
        return r
    def bdist(P):
        d=dist(P,outline,True)
        for h in holes: d=np.minimum(d,dist(P,h,True))
        return d
    if bw:
        for a,b in offset(outline,bw,True): seg(a,b)
        for h in holes:
            for a,b in offset(h,bw,True,sgn=-1 if area(h)>0 else 1): seg(a,b)
    for c,w,d,sg in bevels:
        for a,b in offset(c,w,False,sgn=sg): seg(a,b)
    sg=1 if area(outline)>0 else -1
    for c,ds,s2 in soft:
        for dd in ds:
            for a,b in offset(c,dd,False,inpoly=outline,sgn=sg*s2): seg(a,b)
    for f in feats:
        ch(f['poly'],True)
        for a,b in offset(f['poly'],f['w'],True): seg(a,b)
        for c in f['extra']: ch(c,False)
    if grid:
        A=np.array(outline); g=[]
        y=A[:,1].min(); k=0
        while y<A[:,1].max():
            xs=np.arange(A[:,0].min()+(k%2)*grid/2,A[:,0].max(),grid); g+=[(x,y) for x in xs]; y+=grid*.87; k+=1
        g=np.array(g); g=g[inb(g)]; pv=[]
        for a,b in E:
            a=np.array(V[a]);b=np.array(V[b]); m=max(1,int(np.linalg.norm(b-a)/6)); pv+=[a+(b-a)*t/m for t in range(m+1)]
        pv=np.array(pv); dd=np.array([np.min(((pv-q)**2).sum(1)) for q in g])**.5
        V+= [tuple(q) for q in g[dd>grid*.5]]
    # weld input
    key={};mp=[];U=[]
    for p in V:
        k=(round(p[0]*20),round(p[1]*20))
        if k not in key: key[k]=len(U); U.append(p)
        mp.append(key[k])
    ES={tuple(sorted((mp[a],mp[b]))) for a,b in E if mp[a]!=mp[b]}
    r=delaunay_2d_cdt([Vector(p) for p in U],list(ES),[],0,1e-3)
    P=np.array([tuple(p) for p in r[0]],float); T=np.array([list(f) for f in r[2]])
    T=T[inb(P[T].mean(1))]
    a=P[T[:,1]]-P[T[:,0]]; b=P[T[:,2]]-P[T[:,0]]; ar=a[:,0]*b[:,1]-a[:,1]*b[:,0]; T=T[abs(ar)>1e-3]; ar=ar[abs(ar)>1e-3]
    T[ar>0]=T[ar>0][:,::-1]     # picture y points down: clockwise there faces +X
    h=hf(P)
    for f in feats:
        t=st(sdf(P,f['poly']),f['w']); h=h*(1-t)+f['fn'](h,P)*t
    drop=np.zeros(len(P))
    if bw: drop=bd*(1-st(bdist(P),bw))
    for c,w,d,sg in bevels: drop=np.maximum(drop,d*(1-st(dist(P,c),w)))
    h=np.maximum(h-drop,0)
    if grp!=0 or True: h=np.where(h<.02,0,h)
    keep=(h[T].max(1)>0); T=T[keep]
    used=np.unique(T); re=-np.ones(len(P),int); re[used]=np.arange(len(used)); P=P[used]; h=h[used]; T=re[T]
    verts=[w3(h[i],*P[i]) for i in range(len(P))]
    faces=[list(map(int,t)) for t in T]; uvs=[]
    for t in T:
        A,B,C=[np.array(verts[i]) for i in t]; n=np.cross(B-A,C-A); n/=max(np.linalg.norm(n),1e-15)
        uvs.append([(P[i][0]*S,-P[i][1]*S) for i in t] if n[0]>.45 else None)
    # walls on the open edges
    cnt={}
    for t in T:
        for i in range(3):
            a,b=int(t[i]),int(t[(i+1)%3]); cnt[(a,b)]=1
    bl={}
    def low(i,k,inn):
        if (i,k) not in bl:
            bl[(i,k)]=len(verts)
            bx=base(P[i][None])[0] if callable(base) else base
            q=P[i]
            if k==0: verts.append(w3(min(bx,h[i]),*q))
            else:
                c,dp=channel(P[i]); 
                q2=q+inn[i]*dp
                verts.append(w3(*{1:(min(c,h[i]),*q),2:(min(c,h[i]),*q2),3:(0,*q2)}[k]))
        return bl[(i,k)]
    bed=[(a,b) for (a,b) in cnt if (b,a) not in cnt]; inn={}
    for a,b in bed:
        e=P[b]-P[a]; n=np.array([e[1],-e[0]])/max(np.linalg.norm(e),1e-9)   # inward for clockwise-on-screen
        c=(P[a]+P[b])/2
        if not inb((c+n*.05)[None])[0]: n=-n
        inn[a]=inn.get(a,0)+n; inn[b]=inn.get(b,0)+n
    for i in inn: inn[i]=inn[i]/max(np.linalg.norm(inn[i]),1e-9)
    for a,b in bed:
        lv=[0]
        if channel and max(channel(P[a])[1],channel(P[b])[1])>0: lv=[1,2,3]
        pa,pb=a,b
        for k in lv:
            qa,qb=low(a,k,inn),low(b,k,inn)
            f=[pb,pa,qa,qb]; faces.append(f); uvs.append(None); pa,pb=qa,qb
    H.add(verts,faces,pid,grp,uvs)

def half_lathe(H, prof, axis_y, n, pid, grp, full=True):
    """half turn around the picture-horizontal axis; prof = [(px, r_mm)]"""
    verts=[];idx=[]
    for px,r in prof:
        row=[]
        for k in range(n+1):
            if r<1e-6 and k: row.append(row[0]); continue
            a=math.pi*k/n; row.append(len(verts)); verts.append((r*math.sin(a)*MM,(px-CX)*S,(CY-axis_y)*S+r*math.cos(a)*MM))
        idx.append(row)
    faces=[];uvs=[]
    for i in range(len(prof)-1):
        (x0,r0),(x1,r1)=prof[i],prof[i+1]; rm=max(r0,r1)*MM; cyl=abs(r1-r0)*MM<abs(x1-x0)*S*1.2
        for k in range(n):
            q=[(i,k),(i,k+1),(i+1,k+1),(i+1,k)]
            f=[];u=[]
            for a,b in q:
                v=idx[a][b]
                if v in f: continue
                f.append(v); u.append((prof[a][0]*S,math.pi*b/n*rm) if cyl else (verts[v][0],verts[v][2]))
            if len(f)>2: faces.append(f); uvs.append(u)
    # outward orientation: profile runs front (small px) to back on the outside
    H.add(verts,faces,pid,grp,uvs)

def ring_disc(H, x,y,r_mm,h,pid,grp,n=14,**k): plate(H,circle(x,y,r_mm/S*MM,n),h if callable(h) else (lambda P,h=h:np.full(len(P),float(h))),pid,grp,**k)


def add_parts(H,mats,bones,copies={},smooth=(),sharp={}):
    """turns the collected half bodies into parts. mats: {part id: material}; bones: {group: bone}; sharp: {part id: degrees} above which edges stay crisp;
    copies: {group: (count, matrix fn(k))} for sectors that repeat around an axis instead of being mirrored"""
    F={}
    for f,p,g in zip(H.f,H.pid,H.grp): F.setdefault((p,g),[]).append(f)
    V=np.array(H.v)
    for (p,g),fs in F.items():
        # weld inside the part
        key={}; ix={}; vs=[]
        for f in fs:
            for i in f:
                k=tuple(np.round(V[i]/2e-6).astype(np.int64))
                if k not in key: key[k]=len(vs); vs.append(V[i])
                ix[i]=key[k]
        ff=[]
        for f in fs:
            q=[]
            for i in f:
                if ix[i] not in q: q.append(ix[i])
            if len(q)>2: ff.append(q)
        kw=dict(orient=False,tag='soft' if p in smooth else None)
        if g in copies:
            n,fn=copies[g]
            for k in range(n):
                with use(fn(k),bone=bones[g],group=bones[g]): piece(vs,ff,mats[p],stack=f'{p}-{g}',**kw)
        else:
            with use(bone=bones[g],group=bones[g],mirror=True): P=piece(vs,ff,mats[p],**kw); P['sym']=True; P['cos']=math.cos(math.radians(sharp.get(p,52)))
