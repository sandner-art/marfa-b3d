"""Shapes. Every function adds parts to the current model; numbers are metres, Blender's Z is up and -Y is the front.

A part is a closed (or deliberately open) mesh with one material name and one bone. `use(...)` sets the frame, bone,
object group and mirroring for everything made inside it. Nothing here needs Blender, except the bevels (hook)."""
import math
import numpy as np

def V(*a): return np.array(a[0] if len(a)==1 else a,float)
def nrm(v): v=np.asarray(v,float); return v/max(np.linalg.norm(v),1e-12)
def Tr(*p):
    m=np.eye(4); m[:3,3]=V(*p); return m
def R(ax,deg):
    a=math.radians(deg); c,s=math.cos(a),math.sin(a); m=np.eye(4)
    i,j={'x':(1,2),'y':(2,0),'z':(0,1)}[ax]
    m[i,i]=c;m[j,j]=c;m[i,j]=-s;m[j,i]=s; return m
def Sc(*s): return np.diag([*s,1.0])
def frame(o,n,up=(0,0,1)):
    n=nrm(n); r=np.cross(up,n)
    if np.linalg.norm(r)<1e-6: r=np.cross((0,1,0),n)
    r=nrm(r); u=np.cross(n,r); m=np.eye(4); m[:3,0]=r;m[:3,1]=u;m[:3,2]=n;m[:3,3]=o; return m
def xf(M,p): p=np.asarray(p,float); return p@M[:3,:3].T+M[:3,3]
BEVEL_HOOK = [None]     # set by kit.scene: (verts, faces, width, segments) -> verts, faces, is_bevel_face
class Ctx: pass
X=Ctx()
RAWMATS=set()   # materials that are not baked (glass, screens, decals)
PIECES=[]; STACK={}; MARKS=[]; DECALS=[]; AREAS=[]; STENCILS=[]
def clear():
    X.M=np.eye(4); X.bone='Root'; X.group='Body'; X.atlas='A'; X.mirror=False; X.detail=1.
    PIECES.clear(); STACK.clear(); MARKS.clear(); AREAS.clear(); STENCILS.clear(); DECALS.clear()
clear()
class use:
    def __init__(s,M=None,**k): s.M=M; s.k=k
    def __enter__(s):
        s.o={k:getattr(X,k) for k in ('M','bone','group','atlas','mirror','detail')}
        if s.M is not None: X.M=X.M@s.M
        for k,v in s.k.items(): setattr(X,k,v)
    def __exit__(s,*a):
        for k,v in s.o.items(): setattr(X,k,v)
def swap(n): return n[:-2]+'.R' if n.endswith('.L') else n[:-2]+'.L' if n.endswith('.R') else n
def swapg(n): return n[:-2]+'_R' if n.endswith('_L') else n

def piece(v,f,mat,bevel=0,seg=1,stack=None,w=None,uv=None,orient=True,tag=None,bone=None,hi=None,sharp=None,flow=None,chart=None):
    """The one place where parts are made.
    mat     material name; bevel real bevel width in metres (thin ones are left to the baked rounding)
    stack   name: equal parts with this name share one piece of texture (bolts, links)
    w       per-vertex {bone: weight} for soft parts (hoses); sharp degrees above which an edge stays crisp (52); hi (verts, faces) dense form baked onto this part
    flow    per-vertex place in "strand space", metres (or a function of the vertices): moves fast across the strands, slowly along them. Pattern 'strands' follows it
    chart   a flat layout of its own: for every face the 2D places of its corners, in metres. Use it for folded or strongly bent grids, which the automatic unwrap lays on top of themselves"""
    v=np.asarray(v,float); f=[tuple(int(i) for i in q) for q in f]; flow=np.asarray(flow(v) if callable(flow) else flow,np.float32) if flow is not None else None
    if orient:
        c=v.mean(0); s=0.
        for q in f:
            a=v[q[0]]-c
            for i in range(1,len(q)-1): s+=np.dot(a,np.cross(v[q[i]]-c,v[q[i+1]]-c))
        if s<0:
            f=[q[::-1] for q in f]
            if uv is not None: uv=[u[::-1] for u in uv]
            if chart is not None: chart=[c[::-1] for c in chart]
            if hi is not None: hi=(hi[0],[tuple(q)[::-1] for q in hi[1]])
    edge=[False]*len(f)
    if bevel and BEVEL_HOOK[0] is not None and uv is None and w is None and chart is None: v,f,edge=BEVEL_HOOK[0](v,f,bevel,seg)
    M=X.M
    if np.linalg.det(M[:3,:3])<0:
        f=[q[::-1] for q in f]
        if uv is not None: uv=[u[::-1] for u in uv]
        if chart is not None: chart=[c[::-1] for c in chart]
        if hi is not None: hi=(hi[0],[q[::-1] for q in hi[1]])
    v=xf(M,v); hi=None if hi is None else (xf(M,hi[0]),hi[1])
    bone=bone or X.bone
    P=dict(v=v,f=f,mat=mat,bone=bone,group=X.group,atlas=X.atlas,w=w,uv=uv,src=None,tag=tag,rev=False,edge=edge,hi=hi,flow=flow,chart=chart,detail=X.detail,cos=sharp and math.cos(math.radians(sharp)))
    if stack:
        key=(stack,X.atlas,len(v),len(f),mat)
        if key in STACK: P['src']=STACK[key]
        else: STACK[key]=len(PIECES)
    i=len(PIECES); PIECES.append(P)
    if X.mirror:
        Q=dict(P); mv=v.copy(); mv[:,0]*=-1; Q['v']=mv; Q['f']=[q[::-1] for q in f]; Q['hi']=None
        if uv is not None: Q['uv']=[u[::-1] for u in uv]
        Q['bone']=swap(bone); Q['group']=swapg(X.group)
        if w is not None: Q['w']=[{swap(k):a for k,a in d.items()} for d in w]
        Q['sym']=False; Q['src']=P['src'] if P['src'] is not None else i; Q['rev']=True; PIECES.append(Q)
    return P

def mark(kind,pts,n,w=.004):
    """groove / gouge recorded in 3D on source pieces"""
    p=xf(X.M,np.atleast_2d(np.asarray(pts,float))); n=X.M[:3,:3]@np.asarray(n,float)
    MARKS.append((kind,X.atlas,p,nrm(n),w))
def patch(F,poly,mat,depth=1.,facing=.3,only=None):
    """gives the surface below a flat outline another material: leather panel, painted stripe, knurled patch.
    F: frame whose +Z looks at the surface; poly: outline in it; only: change just this material"""
    AREAS.append((X.atlas,np.linalg.inv(X.M@F),np.asarray(poly,float),mat,depth,facing,only))
def stencil(mask,cam,mat,only=None,facing=.15,size=None,tint=False):
    """lays a pattern from a picture onto the surface as another material: embroidery, damask, a printed sign. It costs no triangles.
    mask: 2D array 0..1 (kit.trace.traced gives one), values between 0 and 1 are its height, times the material's `lift`.
    cam: how the pattern is thrown onto the model, a 3x4 matrix that turns a place into picture pixels (kit.trace.camera), only: change just this material.
    tint: keep the material and only mix in the colour of `mat`, as strongly as the mask says: blush, eye shadow, a faded print"""
    m=np.asarray(mask,np.float32); STENCILS.append(dict(atlas=X.atlas,mask=m if tint else m/max(float(m.max()),1e-6),cam=np.asarray(cam,float)@np.linalg.inv(X.M),size=size or (m.shape[1]/4,m.shape[0]/4),mat=mat,only=only,facing=facing,tint=tint))
def loft(loops,mat,cap0=True,cap1=True,closed=False,**k):
    n=len(loops[0]); v=np.concatenate([np.asarray(l,float) for l in loops]); f=[]; m=len(loops)
    for a in range(m if closed else m-1):
        b=(a+1)%m
        for i in range(n):
            j=(i+1)%n; f.append((a*n+i,a*n+j,b*n+j,b*n+i))
    if not closed:
        if cap0: f.append(tuple(range(n))[::-1])
        if cap1: f.append(tuple((m-1)*n+i for i in range(n)))
    return piece(v,f,mat,**k)
def inset(poly,d):
    p=np.asarray(poly,float)
    if np.isscalar(d) and d==0: return p
    a=np.roll(p,1,0); c=np.roll(p,-1,0)
    ar=0.5*np.sum(p[:,0]*c[:,1]-c[:,0]*p[:,1]); s=1 if ar>0 else -1
    e0=p-a; e1=c-p
    e0/=np.linalg.norm(e0,axis=1)[:,None]+1e-12; e1/=np.linalg.norm(e1,axis=1)[:,None]+1e-12
    n0=np.stack([-e0[:,1],e0[:,0]],1)*s; n1=np.stack([-e1[:,1],e1[:,0]],1)*s
    b=n0+n1; b/=np.maximum((b*n0).sum(1)*1.0,.35)[:,None]
    return p+b*d
def on(axis,poly,a):
    p=np.asarray(poly,float); c=np.full(len(p),a)
    return {'x':lambda:np.stack([c,p[:,0],p[:,1]],1),'y':lambda:np.stack([p[:,0],c,p[:,1]],1),'z':lambda:np.stack([p[:,0],p[:,1],c],1)}[axis]()
def prism(axis,poly,st,mat="paint",bevel=.012,**k):
    """st: list of (pos,inset)"""
    st=[(s,0) if np.isscalar(s) else s for s in st]
    return loft([on(axis,inset(poly,i),a) for a,i in st],mat,bevel=bevel,**k)
def cpoly(w,h,c=0.0,cx=0,cy=0):
    w/=2;h/=2
    if c==0: return [(cx-w,cy-h),(cx+w,cy-h),(cx+w,cy+h),(cx-w,cy+h)]
    return [(cx-w+c,cy-h),(cx+w-c,cy-h),(cx+w,cy-h+c),(cx+w,cy+h-c),(cx+w-c,cy+h),(cx-w+c,cy+h),(cx-w,cy+h-c),(cx-w,cy-h+c)]
def box(c,s,mat="paint",bevel=.01,ch=0,axis='z',**k):
    c=V(c); s=V(s); i={'x':(1,2,0),'y':(0,2,1),'z':(0,1,2)}[axis]
    return prism(axis,cpoly(s[i[0]],s[i[1]],ch,c[i[0]],c[i[1]]),[c[i[2]]-s[i[2]]/2,c[i[2]]+s[i[2]]/2],mat,bevel,**k)
def lathe(o,d,prof,mat="steel",n=16,closed=False,cap0=True,cap1=True,**k):
    F=frame(o,d,(0,0,1) if abs(nrm(d)[2])<.9 else (0,1,0)); L=[]
    for t,r in prof:
        a=np.arange(n)*2*math.pi/n+math.pi/n
        L.append(xf(F,np.stack([r*np.cos(a),r*np.sin(a),np.full(n,t)],1)))
    return loft(L,mat,cap0,cap1,closed,**k)
def cyl(a,b,r,mat="steel",n=14,ch=.01,r2=None,**k):
    a=V(a);b=V(b);L=np.linalg.norm(b-a); r2=r if r2 is None else r2; ch=min(ch,r*.4,L*.4)
    prof=[(0,r-ch),(ch,r),(L-ch,r2),(L,r2-ch)] if ch>0 else [(0,r),(L,r2)]
    return lathe(a,b-a,prof,mat,n,**k)
def disc(o,d,r,h,mat="steel",n=18,hub=.45,**k):
    """joint cap: flange, recess, hub"""
    c=.012
    return lathe(o,d,[(0,r),(h*.6,r),(h*.6+c,r-c),(h*.6+c,r*.80),(h*.35,r*.76),(h*.35,r*hub+.01),(h-.01,r*hub),(h,r*hub-.012)],mat,n,cap0=False,**k)
def fillet(pts,rad,m=4):
    pts=[V(p) for p in pts]; out=[pts[0]]
    for i in range(1,len(pts)-1):
        a,b,c=pts[i-1:i+2]; u=a-b; w=c-b; lu,lw=np.linalg.norm(u),np.linalg.norm(w)
        d=min(rad,lu*.48,lw*.48); p=b+u/lu*d; q=b+w/lw*d
        for k in range(m+1):
            t=k/m; out.append((1-t)**2*p+2*t*(1-t)*b+t*t*q)
    out.append(pts[-1]); return out
def tube(pts,r,mat="steel",n=8,fil=0,m=3,closed=False,bones=None,caps=True,**k):
    P=[V(p) for p in (fillet(pts,fil,m) if fil else pts)]
    N=len(P); tan=[]
    for i in range(N):
        if closed: t=P[(i+1)%N]-P[i-1]
        else: t=P[min(i+1,N-1)]-P[max(i-1,0)]
        tan.append(nrm(t))
    u=np.cross(tan[0],(0,0,1));
    if np.linalg.norm(u)<.2: u=np.cross(tan[0],(1,0,0))
    u=nrm(u); L=[]; W=[]
    a=np.arange(n)*2*math.pi/n+math.pi/n
    rr=r if hasattr(r,'__len__') else [r]*N
    for i in range(N):
        u=nrm(u-tan[i]*np.dot(u,tan[i])); w=np.cross(tan[i],u)
        L.append(P[i]+rr[i]*(np.cos(a)[:,None]*u+np.sin(a)[:,None]*w))
        if bones:
            t=i/(N-1); t=t*t*(3-2*t); W+=[{bones[0]:1-t,bones[1]:t}]*n
    return loft(L,mat,caps,caps,closed,w=W or None,**k)
def helix(a,b,R_,r,turns,mat="steel",n=5,per=10,**k):
    a=V(a);b=V(b);F=frame(a,b-a,(0,0,1) if abs(nrm(b-a)[2])<.9 else (0,1,0));L=np.linalg.norm(b-a);N=int(turns*per)+1
    t=np.linspace(0,1,N);an=t*turns*2*math.pi
    return tube(xf(F,np.stack([R_*np.cos(an),R_*np.sin(an),t*L],1)),r,mat,n,**k)
def bolt(p,n,r=.019,h=.014,mat="steel",hexa=6):
    lathe(p,n,[(-.004,r),(h,r*.76)],mat,hexa,cap0=False,stack='bolt',tag='bolt')
def plate(F,poly,t=.03,mat="paint",bevel=.009,bolts=None,binset=.045,base=-.02,br=.019,groove=None):
    with use(F):
        prism('z',poly,[base,t],mat,bevel)
        q=inset(poly,binset)
        if bolts=='all': bolts=range(len(poly))
        for i in (bolts or []): bolt((*q[i],t),(0,0,1),br)
        if groove:
            g=inset(poly,groove); mark('groove',np.c_[np.r_[g,g[:1]],np.full(len(g)+1,t)],(0,0,1),.004)
def clip(poly,n,d):
    """keep points with dot(p,n)<=d"""
    out=[];n=V(n);P=[V(p) for p in poly]
    for i in range(len(P)):
        a,b=P[i],P[(i+1)%len(P)];da,db=a@n-d,b@n-d
        if da<=0: out.append(a)
        if da*db<0: out.append(a+(b-a)*da/(da-db))
    r=[]
    for p in out:
        if not r or np.linalg.norm(p-r[-1])>1e-4: r.append(p)
    return r
def subdiv(poly,mx=.12):
    o=[];P=[V(p) for p in poly]
    for i,a in enumerate(P):
        b=P[(i+1)%len(P)];n=max(1,int(math.ceil(np.linalg.norm(b-a)/mx)))
        o+=[a+(b-a)*k/n for k in range(n)]
    return np.array(o)
def tris_of(filt):
    A=[];
    for p in PIECES:
        if not filt(p): continue
        v=p['v']
        for q in p['f']:
            for i in range(1,len(q)-1): A.append((v[q[0]],v[q[i]],v[q[i+1]]))
    return np.array(A)
def raycast(T,o,d,maxd=1e9):
    e1=T[:,1]-T[:,0];e2=T[:,2]-T[:,0];h=np.cross(d,e2);a=(e1*h).sum(1)
    ok=np.abs(a)>1e-12;f=np.where(ok,1/np.where(ok,a,1),0);s=o-T[:,0];u=f*(s*h).sum(1);q=np.cross(s,e1);v=f*(q@d);t=f*(e2*q).sum(1)
    ok&=(u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)&(t>1e-6)&(t<maxd)
    if not ok.any(): return None
    i=np.where(ok)[0][np.argmin(t[ok])];n=nrm(np.cross(e1[i],e2[i]))
    return o+d*t[i],(n if n@d<0 else -n),t[i]
def decal(name,o,n,w,up=(0,0,1),grid=1,depth=.35,rot=0,flip=False):
    DECALS.append((name,xf(X.M,o),X.M[:3,:3]@V(n),w,X.M[:3,:3]@V(up),grid,depth,rot,X.group,X.bone,X.atlas))
# ---------- rig maths
def rotm(ax,deg):
    ax=nrm(ax);a=math.radians(deg);K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]);m=np.eye(4);m[:3,:3]=np.eye(3)+math.sin(a)*K+(1-math.cos(a))*K@K;return m
def about(p,m): return Tr(*p)@m@Tr(*(-V(p)))
def minrot(a,b):
    a=nrm(a);b=nrm(b);c=np.cross(a,b);s=np.linalg.norm(c)
    return np.eye(4) if s<1e-9 else rotm(c,math.degrees(math.atan2(s,a@b)))
def aimpair(D,cyl_,rod,pa,pb,a0,b0):
    a=xf(D[pa],a0);b=xf(D[pb],b0);R0=np.eye(4);R0[:3,:3]=D[pa][:3,:3];Q=minrot(R0[:3,:3]@(b0-a0),b-a)@R0
    D[cyl_]=Tr(*a)@Q@Tr(*-a0);D[rod]=Tr(*b)@Q@Tr(*-b0)
def ik2(hip,knee,foot,target,side=(1,0,0),bend=-1):
    """Two-bone leg or arm in its own bending plane. Returns deformation matrices for upper and lower bone that carry
    `foot` to `target`. `side` is the hinge axis at rest; bend=-1 keeps the knee on the side it is at rest."""
    hip,knee,foot,target,x=V(hip),V(knee),V(foot),V(target),nrm(side)
    a,b=np.linalg.norm(knee-hip),np.linalg.norm(foot-knee); d=target-hip; L=min(np.linalg.norm(d),a+b-1e-4)
    Q=minrot(foot-hip,d); y=nrm(foot-hip); x2=nrm(x-y*(x@y)); z=np.cross(x2,y); s=np.sign((knee-hip)@z) or 1.
    ca=(a*a+L*L-b*b)/(2*a*L); ca=max(-1,min(1,ca)); k=y*a*ca+z*s*a*math.sqrt(1-ca*ca)
    f=y*L; U=minrot(knee-hip,k); W=minrot(foot-knee,f-k)
    up=Tr(*hip)@Q@U@Tr(*-hip); kw=xf(up,knee); return up,Tr(*kw)@Q@W@Tr(*-knee)
def curve(t,keys):
    """smooth keyed value: keys [(time, value), ...]; repeats nothing outside its range"""
    if t<=keys[0][0]: return keys[0][1]
    for (a,x),(b,y) in zip(keys[:-1],keys[1:]):
        if t<=b: u=(t-a)/max(b-a,1e-9); return x+(y-x)*u*u*(3-2*u)
    return keys[-1][1]

# ---------- parts that nearly every machine needs
def vent(poly,depth,rim=.05,rec=.09,slats=3,back=.05,mat="paint",slat="steel",floor="black",vertical=False):
    """box with a rimmed opening towards local +Z, a recessed floor and slats"""
    st=[(-depth,back),(-depth+.07*min(1,depth/.2),0),(-.012,0),(0,.012),(0,rim-.008),(-.008,rim),(-rec,rim+.012)]
    prism('z',poly,st,mat,0); inn=inset(poly,rim+.005); prism('z',inn,[-rec-.001,-rec+.012],floor,0)
    ax=0 if vertical else 1; lo,hi=inn[:,ax].min(),inn[:,ax].max(); nn=(1,0) if vertical else (0,1)
    for k in range(slats):
        c=lo+(hi-lo)*(k+1)/(slats+1); w=min(.013,(hi-lo)/slats*.3); s=clip(clip(inn,nn,c+w),(-nn[0],-nn[1]),-(c-w))
        if len(s)>=3: prism('z',s,[-rec+.01,-.02*min(1,rec/.05)],slat,0)
def latch(h=.25,mat="paint",dark="black",metal="steel"):
    """toggle latch on local +Z, h long"""
    k=h/.25
    with use(Sc(k,k,k)):
        prism('z',cpoly(.15,.25,.03),[-.02,.02,(.028,.008)],mat,0); prism('z',cpoly(.085,.19,.02),[.02,.03],dark,0)
        box((0,-.03,.04),(.07,.10,.045),metal,.012); box((0,.05,.035),(.075,.045,.03),metal,0)
        for s in(-1,1): bolt((0,.108*s,.026),(0,0,1),.011)
def handle(a,b,out,h,r,mat="steel",fil=None):
    """bent bar from a to b that stands off by h along out"""
    a,b,o=V(a),V(b),nrm(out)*h; tube([a,a+o,b+o,b],r,mat,8,fil or h*.5,3)
    for p in(a,b): lathe(p,out,[(-.002,r*1.9),(r*.8,r*1.7),(r*.9,r*1.2)],mat,10,cap0=False)
def bolts(pts,n,r=.019,**k):
    for p in pts: bolt(p,n,r,**k)
def ring(o,d,r,k,rb,off=0.,h=None,mat="steel"):
    """k bolts on a circle of radius r around o, facing d"""
    F=frame(o,d,(0,0,1) if abs(nrm(d)[2])<.9 else (0,1,0))
    for i in range(k):
        a=off+i*2*math.pi/k; bolt(xf(F,(r*math.cos(a),r*math.sin(a),0)),d,rb,h or rb*.75,mat)
def joint(o,d,r,h,mat="steel",n=22,bolts_=8,dark="black"):
    """round joint cap with a stepped rim, a dark groove, a bolt circle and a hub"""
    s=r/.2; e=.012*min(1,s*1.2)
    lathe(o,d,[(0,r),(h*.55,r),(h*.55+e,r-e),(h*.55+e,r*.82),(h*.40,r*.80),(h*.40,r*.72),(h*.72,r*.70),(h*.72+e*.5,r*.66),(h*.72+e*.5,r*.40),(h*.6,r*.38),(h*.6,r*.26),(h-e*.5,r*.25),(h,r*.20)],mat,n,cap0=False)
    if bolts_: ring(V(o)+nrm(d)*(h*.72+e*.5),d,r*.53,bolts_,r*.065)
def surface_mesh(fn,lo,hi,step,mat,target=None,hi_step=None,smooth=0,**k):
    """Organic form from a signed distance function fn(points)->distance (negative inside).
    The game mesh is made at `step`; with hi_step a dense version is baked onto it as normals."""
    from skimage.measure import marching_cubes
    def mc(h):
        g=[np.arange(a-h,b+2*h,h) for a,b in zip(lo,hi)]; P=np.stack(np.meshgrid(*g,indexing='ij'),-1); D=fn(P.reshape(-1,3)).reshape(P.shape[:3])
        v,f,_,_=marching_cubes(D,0.); return v*h+np.array([a[0] for a in g]),f[:,::-1]
    v,f=mc(step); h=mc(hi_step) if hi_step else None
    if target and REDUCE_HOOK[0]: v,f=REDUCE_HOOK[0](v,f,target)
    return piece(v,f,mat,hi=h,**k)
REDUCE_HOOK=[None]
