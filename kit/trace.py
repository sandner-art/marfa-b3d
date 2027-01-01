"""Ornaments and faces taken from a picture.

traced(...)   outline of an ornament by its colour (embroidery, emblems, leaves), as a black and white mask
applique(...) that outline as a thin raised piece on any surface of the model
Field(...)    a symmetric relief (face, mask, shield) through measured places, with raised lines, areas and openings

The picture gives outlines only. Its light and colour stay out of the model: surfaces get materials of the kit."""
import math
import numpy as np, cv2
K=4     # masks are this many times larger than the picture, so that outlines are finer than a pixel
def traced(picture,inside,test,without=(),clean=3,smallest=28.,edge=.14):
    """mask of everything in the polygon `inside` (picture pixels) whose colour passes test(L,a,b), CIE Lab with a and b around 0
    (gold: b>12, red: a>12, blue: b<-3). `without`: polygons to leave out, e.g. a belt that covers the ornament.
    Pieces smaller than `smallest` square pixels go; so do pieces that run along the border, because they belong to something else."""
    im=cv2.imread(picture) if isinstance(picture,str) else picture
    if im is None: raise FileNotFoundError(picture)
    im=cv2.resize(im,None,fx=K,fy=K,interpolation=cv2.INTER_CUBIC); L=cv2.cvtColor(cv2.GaussianBlur(im,(0,0),1.6),cv2.COLOR_BGR2LAB).astype(int); S=im.shape[:2]
    def fill(P): m=np.zeros(S,np.uint8); cv2.fillPoly(m,[(np.array(P,float)*K).round().astype(np.int32)],1); return m
    M=fill(inside)
    for c in without: M[fill(c)>0]=0
    core=cv2.erode(M,np.ones((5,5),np.uint8)); g=(np.asarray(test(L[...,0],L[...,1]-128,L[...,2]-128))&(M>0)).astype(np.uint8)
    g=cv2.morphologyEx(cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((clean+2,)*2,np.uint8)),cv2.MORPH_OPEN,np.ones((clean,)*2,np.uint8)); n,l,s,_=cv2.connectedComponentsWithStats(g); o=np.zeros(S,np.uint8)
    for i in range(1,n):
        q=l==i; a=s[i,4]
        if a>=smallest*K*K and (q&(core==0)).sum()<=edge*8*math.sqrt(a): o[q]=1
    return o
def triangles(M,grid=5.,step=1.7,eps=1.1):
    """covers a mask with triangles: (points in picture pixels, depth inside the outline in pixels, triangles)"""
    from scipy.spatial import Delaunay
    D=cv2.distanceTransform(M,cv2.DIST_L2,5)/K; P=[]
    for c in cv2.findContours(M,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)[0]:
        q=cv2.approxPolyDP(c,eps,True)[:,0].astype(float)
        if cv2.contourArea(c)<90 or len(q)<4: continue
        for a,b in zip(q,np.roll(q,-1,0)): n=max(1,int(np.hypot(*(b-a))/(step*K))); P+=[a+(b-a)*i/n for i in range(n)]
    if not P: raise ValueError('the mask is empty')
    y,x=np.mgrid[0:M.shape[0]:max(1,int(grid*K*.87)),0:M.shape[1]:int(grid*K)]; x=x+(np.arange(len(x))%2)[:,None]*int(grid*K/2); g=np.c_[x.ravel(),y.ravel()]; g=g[g[:,0]<M.shape[1]]; g=g[D[g[:,1],g[:,0]]>grid*.38]
    P=np.unique(np.r_[np.array(P),g].round(1),axis=0); T=Delaunay(P).simplices; wide=cv2.dilate(M,np.ones((3,3),np.uint8)); at=lambda m,q:m[np.clip(q[...,1].round().astype(int),0,M.shape[0]-1),np.clip(q[...,0].round().astype(int),0,M.shape[1]-1)]>0
    T=T[at(M,P[T].mean(1))&at(wide,(P[T]+np.roll(P[T],-1,1))/2).all(1)]; u=np.unique(T); ix=np.full(len(P),-1); ix[u]=np.arange(len(u)); P=P[u]; T=ix[T]; a=P[T]; c=(a[:,1,0]-a[:,0,0])*(a[:,2,1]-a[:,0,1])-(a[:,1,1]-a[:,0,1])*(a[:,2,0]-a[:,0,0]); i=P.round().astype(int)
    return P/K,D[np.minimum(i[:,1],M.shape[0]-1),np.minimum(i[:,0],M.shape[1]-1)],np.where((c>0)[:,None],T[:,::-1],T)
def applique(M,place,mat,height=None,back=-.0015,grid=5.,step=1.7,**k):
    """raised piece with the outline of the mask. place(x,y,h): point of the model for a picture pixel, h metres in front of the surface.
    height(depth,x,y): metres in front; the default is a pillow 3 mm high. Keep it a few mm off a coarse surface or it sinks in."""
    from kit.shape import piece
    P,D,T=triangles(M,grid,step); height=height or (lambda d,x,y:.0016+.0016*min(1,d/2.5)); n=len(P); v=np.array([place(x,y,height(d,x,y)) for (x,y),d in zip(P,D)]+[place(x,y,back) for x,y in P],float); E={(a,b) for t in T.tolist() for a,b in zip(t,t[1:]+t[:1])}
    k={'tag':'soft','sharp':60,**k}; piece(v,[tuple(t) for t in T.tolist()]+[tuple(n+i for i in t[::-1]) for t in T.tolist()]+[(b,a,n+a,n+b) for a,b in E if (b,a) not in E],mat,**k)
def smooth(c,n=4):
    """a finer, rounded version of a traced line"""
    from scipy.interpolate import PchipInterpolator
    c=np.array(c,float)
    return c if len(c)<3 else np.stack([PchipInterpolator(np.arange(len(c)),c[:,i])(np.linspace(0,len(c)-1,(len(c)-1)*n+1)) for i in(0,1)],1)
def camera(job,view):
    """3x4 matrix of the camera that took this picture of job.json, for stencil(): place -> picture pixel. The places need xyz or a built model (places.json)"""
    import os
    from kit import views
    v=next(q for q in views.views(job) if q['name']==view); im=cv2.imread(os.path.join(job,v['reference'])); h,w=im.shape[:2]; e,f,R,t,_=views.match(v['points'],w,h)
    return np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])@np.c_[R,t]
def relief_of(M,width=2.5,low=.35):
    """turns a mask into heights: rounded threads, full height `width` picture pixels inside the outline"""
    d=cv2.distanceTransform((np.asarray(M)>0).astype(np.uint8),cv2.DIST_L2,5)/K; return np.where(d>0,low+(1-low)*np.sqrt(np.clip(d/width,0,1)),0).astype(np.float32)
class Field:
    """Relief that looks towards -Y and is the same left and right. Work on the side x>=0; all outlines are lists of (x,z).
    points: measured places (x,y,z), e.g. from `picture.py solve`; the surface runs smoothly through them.
    Leave out places on a nose or a horn and add those as `bump`, otherwise the whole surface swings towards them."""
    def __init__(s,points,x1,z0,z1,cell=.0005,stiff=.02):
        from scipy.interpolate import RBFInterpolator
        s.cell=cell; s.x=np.arange(0,x1+cell/2,cell); s.z=np.arange(z0,z1+cell/2,cell); s.X,s.Z=np.meshgrid(s.x,s.z,indexing='ij'); Q=np.array(points,float); Q=np.r_[Q,(Q*(-1,1,1))[Q[:,0]>1e-6]]; w=max(x1,(z1-z0)/2)/2
        s.Y=RBFInterpolator(Q[:,[0,2]]/w,Q[:,1],kernel='thin_plate_spline',smoothing=stiff)(np.c_[s.X.ravel(),s.Z.ravel()]/w).reshape(s.X.shape); s.R=np.zeros(s.X.shape); s.C=np.full(s.X.shape,-9.); s.f=None
    def along(s,line):
        """distance of every cell to a line, and how far along it (0..1)"""
        c=smooth(line); g=np.stack([s.X,s.Z],-1); d=np.full(s.X.shape,9.); t=np.zeros(s.X.shape); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
        for i,(a,b) in enumerate(zip(c[:-1],c[1:])): u=np.clip((g-a)@(b-a)/max((b-a)@(b-a),1e-12),0,1); e=np.linalg.norm(g-a-u[...,None]*(b-a),axis=-1); k=e<d; d[k]=e[k]; t[k]=(L[i]+u[k]*(L[i+1]-L[i]))/L[-1]
        return d,t
    def inside(s,outline,round_=True):
        """distance to an outline, negative inside. An outline that touches the middle may cross it a little"""
        c=smooth(outline) if round_ else np.array(outline,float); m=np.zeros(s.X.shape,np.uint8); cv2.fillPoly(m,[((c-(s.x[0],s.z[0]))/s.cell*16).round().astype(np.int32)[:,::-1]],1,shift=4); f=lambda a:cv2.distanceTransform(a,cv2.DIST_L2,5); return cv2.GaussianBlur((f(1-m)-f(m)).astype(np.float64)*s.cell,(0,0),1.)
    def line(s,line,width,height): d,_=s.along(line); s.R-=height*np.exp(-(d/width)**2); return s            # raised line; height<0: a groove
    def area(s,outline,height,soft=.004): s.R-=height*np.clip(-s.inside(outline)/soft+.3,0,1)**.7; return s     # raised area with a rounded border
    def bump(s,x,z,y,rx,rz,depth,blend=.004):
        """a round form of its own, tip at (x,y,z), falling back by `depth` at its rim: nose, nostril wing, boss"""
        d=np.hypot((s.X-x)/rx,(s.Z-z)/rz); b=np.where(d<1.4,y+depth*d**2.4,9.); h=np.clip(.5+.5*(b-s.Y)/blend,0,1); s.Y=b*(1-h)+s.Y*h-blend*h*(1-h); return s
    def ridge(s,line,width,depth,blend=.003,power=2.1,soft=0.):
        """a nose: `line` lists (z,y) from the brow down to the lip, `width` the half width at each of these heights, `depth` how far the flanks fall back there.
        soft: 0 a ridge with flanks that meet the face in a fold; above 0 it grows out of the face without an edge, this many metres of fading above its upper end (`depth` is not used then)"""
        o=np.argsort([a for a,_ in line]); from scipy.interpolate import PchipInterpolator as C; z=np.array(line)[o,0]; f=lambda v:C(z,np.broadcast_to(np.array(v,float),(len(z),))[o])(np.clip(s.Z,z[0],z[-1])); b=f([a for _,a in line])+f(depth)*(s.X/f(width))**power
        if soft:
            y0=np.array([np.interp(v,s.Z[0],s.Y[np.abs(s.X[:,0]).argmin()]) for v in s.Z[0]]); A=np.maximum(0,y0[None]-f([a for _,a in line])); t=np.clip((z[-1]+soft-s.Z)/soft,0,1); t=t*t*(3-2*t)*np.clip((s.Z-z[0])/.002+1,0,1); s.Y=s.Y-A*t*np.exp(-np.abs(s.X/f(width))**power); return s
        b=b+np.maximum(0,np.maximum(z[0]-s.Z,s.Z-z[-1]))*9; h=np.clip(.5+.5*(b-s.Y)/blend,0,1); s.Y=b*(1-h)+s.Y*h-blend*h*(1-h); return s
    def cut(s,outline): s.C=np.maximum(s.C,-s.inside(outline,False)); return s       # opening: eye, mouth
    def border(s,outline): s.C=np.maximum(s.C,s.inside(outline,False)); return s     # everything outside goes
    def _get(s):
        if s.f is None or s.f[0]!=(s.R.sum(),s.Y.sum(),s.C.sum()):
            from scipy.interpolate import RegularGridInterpolator as G
            H=s.Y+cv2.GaussianBlur(s.R,(0,0),.8); a=dict(bounds_error=False,fill_value=None); q=np.sqrt(1+np.gradient(H,s.cell,axis=0)**2+np.gradient(H,s.cell,axis=1)**2); s.f=((s.R.sum(),s.Y.sum(),s.C.sum()),G((s.x,s.z),H,**a),G((s.x,s.z),cv2.GaussianBlur(q,(0,0),1.),**a),G((s.x,s.z),s.C,**a))
        return s.f[1:]
    def y(s,x,z): return float(s._get()[0]((abs(x),z)))      # depth of the finished surface, to set teeth or rivets on it
    def solid(s,thick=.0075):
        """distance function of the relief as a shell of this thickness, for surface_mesh"""
        H,Q,C=s._get()
        def f(p): q=np.c_[np.abs(p[:,0]),p[:,2]]; h=H(q); m=np.maximum(Q(q),1); return np.maximum(np.maximum((h-p[:,1])/m,(p[:,1]-h)/m-thick),C(q))
        return f
    def mesh(s,mat,step=.0026,hi_step=.0011,target=12000,thick=.0075,**k):
        from kit.shape import surface_mesh
        H=s._get()[0].values; ok=s.C<0; surface_mesh(s.solid(thick),(-s.x[-1],H[ok].min()-.01,s.z[0]),(s.x[-1],H[ok].max()+thick*3,s.z[-1]),step,mat,target=target,hi_step=hi_step,**k)
def ribbon(line,width):
    """outline of a line with this half width, for patch(): gilding on a raised line"""
    c=smooth(line); t=np.gradient(c,axis=0); t/=np.linalg.norm(t,axis=1)[:,None]+1e-12; n=np.c_[-t[:,1],t[:,0]]*width; return np.r_[c+n,(c-n)[::-1]]
