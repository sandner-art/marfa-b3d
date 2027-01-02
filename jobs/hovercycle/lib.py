"""Helpers of the hovercycle and soldier jobs: swappable modules, folded plates, round glows."""
import math,json,os
import numpy as np
from kit.scene import *
from kit import scene
OFF={}; MODS={}; NOW=[None]
def module(name,slot,bone='Body',default=False,**meta):
    """Everything inside belongs to one swappable part. It is built far away from the others, so that neither shading nor
    the clean-up of hidden faces depends on parts that may be switched off later; finish puts it back."""
    i=len(OFF); OFF.setdefault(name,(0.,8.*(i%6),8.*(i//6)) if i else (0.,0.,0.)); MODS.setdefault(name,dict(slot=slot,default=default,nodes=[],**meta)); NOW[0]=name
    return use(Tr(*OFF[name]),bone=bone,group=name)
def on_bone(bone,side=False):
    """a moving part of the current module"""
    n=NOW[0]+'__'+bone.split('.')[0]; return use(bone=bone,group=n+('_L' if side else ''))
_obj=scene._objects
def _back(rig,name):
    for p in PIECES:
        m=p['group'].split('__')[0]; o=np.array(OFF.get(m,(0,0,0)))
        p['v']=p['v']-o
        g=p['group']; 
        if p['f'] and m in MODS and g not in MODS[m]['nodes']: MODS[m]['nodes'].append(g)
    json.dump(MODS,open(scene.OUT+'/modules.json','w'),indent=1)
    return _obj(rig,name)
scene._objects=_back
def facets(P,F,t,mat='paint',bevel=.006,**k):
    """folded sheet: corner points, faces, thickness inwards. Faces are listed so that they look outwards"""
    P=np.asarray(P,float); N=np.zeros_like(P); E={}
    for q in F:
        w=P[list(q)]; n=sum(np.cross(w[i]-w[0],w[i+1]-w[0]) for i in range(1,len(q)-1)); n=nrm(n)
        for i in q: N[i]+=n
        for a,b in zip(q,q[1:]+q[:1]): E[(a,b)]=1
    N=N/np.maximum(np.linalg.norm(N,axis=1),1e-9)[:,None]; m=len(P); f=[tuple(q) for q in F]+[tuple(i+m for i in q)[::-1] for q in F]
    for a,b in E:
        if (b,a) not in E: f.append((b,a,a+m,b+m))
    return piece(np.r_[P,P-N*t],f,mat,bevel=bevel,orient=False,**k)
def fan_(n,c): return [(i,(i+1)%n,c) for i in range(n)]
def outward(P,F,ref):
    """turns the faces away from the point ref"""
    P=np.asarray(P,float); o=[]
    for q in F:
        w=P[list(q)]; n=np.cross(w[1]-w[0],w[2]-w[0]); o.append(tuple(q) if n@(w.mean(0)-V(ref))>0 else tuple(q)[::-1])
    return o
def glowdisc(o,d,r,mat,n=18,dome=0.):
    F=frame(o,d,(0,0,1) if abs(nrm(d)[2])<.9 else (0,1,0)); a=np.arange(n)*2*math.pi/n
    v=xf(F,np.r_[[[0,0,dome]],np.c_[r*np.cos(a),r*np.sin(a),0*a]]); uv=lambda k:(.5+.49*math.cos(a[k]),.5+.49*math.sin(a[k]))
    piece(v,[(0,k+1,(k+1)%n+1) for k in range(n)],mat,uv=[[(.5,.5),uv(k),uv((k+1)%n)] for k in range(n)],orient=False,tag='soft')
def glowstrip(a,b,w,n,mat):
    """flat light from a to b, w wide, looking along n"""
    a,b=V(a),V(b); s=nrm(np.cross(n,b-a))*w/2; v=[a-s,b-s,b+s,a+s]; q=(0,1,2,3)
    if np.cross(v[1]-v[0],v[2]-v[0])@V(n)<0: q=q[::-1]
    u=[(.02,.3),(.98,.3),(.98,.7),(.02,.7)]; piece(v,[q],mat,uv=[[u[i] for i in q]],orient=False)
def sec(y,w,zb,zt,e=2.6,N=20,x=0.):
    """rounded cross-section at y"""
    a=np.arange(N)*2*math.pi/N+math.pi/N; c,s=np.cos(a),np.sin(a); k=lambda v:np.sign(v)*np.abs(v)**(2/e)
    return np.c_[x+w*k(c),np.full(N,y),(zb+zt)/2+(zt-zb)/2*k(s)]
def radial(col,hot,core=.35,ring=None,N=128):
    Y_,X_=(np.mgrid[0:N,0:N]+.5)/N*2-1; q=np.hypot(X_,Y_); a=np.clip(1.05-q,0,1)**.8; h=np.exp(-(q/core)**2)
    if ring: a=a+.5*np.exp(-((q-ring)/.05)**2)
    return np.clip(a[...,None]*np.array(col)+h[...,None]*np.array(hot),0,1)

_bolt=bolt
def bolt(p,n,r=.019,h=None,**k): return _bolt(p,n,r,h or r*.62,**k)
# ================= light version for phones (LITE=1), choice of parts (ONLY=a,b), one sheet (ONE=1)
LITE=os.environ.get('LITE')=='1'; HQ=float(os.environ.get('ROUND','.5'))
def _rdp(P,eps):
    P=np.asarray(P,float)
    if len(P)<3: return P
    a,b=P[0],P[-1]; d=b-a; L=np.linalg.norm(d); q=np.abs(np.cross(np.c_[P-a,np.zeros(len(P))],np.r_[d,0])[:,2])/L if L>1e-9 else np.linalg.norm(P-a,axis=1); i=int(q.argmax())
    return np.r_[_rdp(P[:i+1],eps)[:-1],_rdp(P[i:],eps)] if q[i]>eps else np.array([a,b])
if LITE:
    _lathe,_tube,_loft,_piece,_box=lathe,tube,loft,piece,box
    def _n(n,r): return max(4 if r<.009 else 5 if r<.016 else 6 if r<.03 else 8 if r<.07 else 10,int(round(n*HQ)))
    def loft(loops,mat,cap0=True,cap1=True,closed=False,**k):
        k['bevel']=0; return _loft(loops,mat,cap0,cap1,closed,**k)
    def piece(v,f,mat,**k): k['bevel']=0; return _piece(v,f,mat,**k)
    def prism(axis,poly,st,mat="paint",bevel=.012,**k):
        st=[(s,0) if np.isscalar(s) else tuple(s) for s in st]
        if len(st)>2: s=_rdp(st,.0045); st=[tuple(a) for a in s]
        return loft([on(axis,inset(poly,i),a) for a,i in st],mat,**k)
    def box(c,s,mat="paint",bevel=.01,ch=0,axis='z',**k): return _box(c,s,mat,0,ch,axis,**k)
    def lathe(o,d,prof,mat="steel",n=16,closed=False,cap0=True,cap1=True,**k):
        r=max(q[1] for q in prof); return _lathe(o,d,_rdp(prof,float(np.clip(.055*r,.0015,.0065))),mat,_n(n,r),closed,cap0,cap1,**k)
    def cyl(a,b,r,mat="steel",n=14,ch=.01,r2=None,**k): return _lathe(a,V(b)-V(a),[(0,r),(np.linalg.norm(V(b)-V(a)),r if r2 is None else r2)],mat,_n(n,r),**k)
    def tube(pts,r,mat="steel",n=8,fil=0,m=3,**k):
        rr=max(r) if hasattr(r,'__len__') else r; pts=[V(p) for p in pts]
        if k.get('closed') and len(pts)>12: pts=pts[::2]
        return _tube(pts,r,mat,3 if rr<.0062 else 4 if rr<.013 else 5 if rr<.02 else 6,fil,1,**k)
    def helix(a,b,R_,r,turns,mat="steel",n=5,per=10,**k): return cyl(a,b,R_,mat,8)
    def bolt(p,n,r=.019,h=None,**k):
        F=frame(p,n,(0,0,1) if abs(nrm(n)[2])<.9 else (0,1,0)); a=np.arange(7)*math.pi/3
        for s in((1,1),(-1,1))[:1+X.mirror]: mark('groove',xf(F,np.c_[r*np.cos(a),r*np.sin(a),0*a]),n,r*.45); break
    def ring(o,d,r,k,rb,off=0.,h=None,mat="steel"):
        F=frame(o,d,(0,0,1) if abs(nrm(d)[2])<.9 else (0,1,0)); [bolt(xf(F,(r*math.cos(a),r*math.sin(a),0)),d,rb) for a in(off+i*2*math.pi/k for i in range(k))]
    def glowdisc(o,d,r,mat,n=18,dome=0.,_f=glowdisc): return _f(o,d,r,mat,10 if r>.05 else 8,0.)
else: ring=ring
_finish=scene.finish
def finish(name,acts=None,**k):
    only=[a for a in os.environ.get('ONLY','').split(',') if a]; one=os.environ.get('ONE')=='1'
    for p in PIECES:
        if only and p['group'].split('__')[0] not in only: p['f']=[]
        if one: p['atlas']='A'
    from kit import marks
    DEC=marks.DECALS; DEC[:]=[(*d[:-1],'A' if one else d[-1]) for d in DEC if not only or d[8].split('__')[0] in only]
    if only: [MODS.pop(m) for m in list(MODS) if m not in only]
    if one: 
        from kit import shape
        MARKS[:]=[(m[0],'A',*m[2:]) for m in MARKS]; AREAS[:]=[('A',*m[1:]) for m in AREAS]
    return _finish(name,acts,sheet_size=int(os.environ.get('SHEET','2048')),**k)
