"""Markings. Text, stripes and symbols on one transparent sheet, projected onto the model as thin patches."""
import numpy as np
from .shape import *
from .shape import DECALS,PIECES,RAWMATS
from .paint import fbm,sst
RAWMATS.add('decal')
ITEMS={}; RECTS={}
G={'A':['0,0 0,5 1,6 3,6 4,5 4,0','0,3 4,3'],'B':['0,0 0,6 3,6 4,5 4,4 3,3 0,3','3,3 4,2 4,1 3,0 0,0'],'C':['4,5 3,6 1,6 0,5 0,1 1,0 3,0 4,1'],'D':['0,0 0,6 3,6 4,5 4,1 3,0 0,0'],
'E':['4,6 0,6 0,0 4,0','0,3 3,3'],'F':['4,6 0,6 0,0','0,3 3,3'],'G':['4,5 3,6 1,6 0,5 0,1 1,0 3,0 4,1 4,3 2.4,3'],'H':['0,0 0,6','4,0 4,6','0,3 4,3'],'I':['2,0 2,6'],'J':['4,6 4,1 3,0 1,0 0,1'],
'K':['0,0 0,6','4,6 0,2.6','1.6,3.6 4,0'],'L':['0,6 0,0 4,0'],'M':['0,0 0,6 2,2.4 4,6 4,0'],'N':['0,0 0,6 4,0 4,6'],'O':['1,0 0,1 0,5 1,6 3,6 4,5 4,1 3,0 1,0'],'P':['0,0 0,6 3,6 4,5 4,4 3,3 0,3'],
'Q':['1,0 0,1 0,5 1,6 3,6 4,5 4,1 3,0 1,0','2.4,1.6 4.2,-.2'],'R':['0,0 0,6 3,6 4,5 4,4 3,3 0,3','2,3 4,0'],'S':['4,5 3,6 1,6 0,5 0,4 1,3 3,3 4,2 4,1 3,0 1,0 0,1'],'T':['0,6 4,6','2,6 2,0'],
'U':['0,6 0,1 1,0 3,0 4,1 4,6'],'V':['0,6 2,0 4,6'],'W':['0,6 .8,0 2,4 3.2,0 4,6'],'X':['0,0 4,6','0,6 4,0'],'Y':['0,6 2,3 4,6','2,3 2,0'],'Z':['0,6 4,6 0,0 4,0'],
'0':['1,0 0,1 0,5 1,6 3,6 4,5 4,1 3,0 1,0'],'1':['1,5 2,6 2,0'],'2':['0,5 1,6 3,6 4,5 4,3.8 0,0 4,0'],'3':['0,5 1,6 3,6 4,5 4,4 3,3 1.5,3','3,3 4,2 4,1 3,0 1,0 0,1'],'4':['3,0 3,6 0,2 4,2'],
'5':['4,6 0,6 0,3.4 3,3.4 4,2.6 4,1 3,0 1,0 0,1'],'6':['4,5 3,6 1,6 0,5 0,1 1,0 3,0 4,1 4,2.5 3,3.4 0,3.4'],'7':['0,6 4,6 1.6,0'],'8':['1,3 0,4 0,5 1,6 3,6 4,5 4,4 3,3 1,3 0,2 0,1 1,0 3,0 4,1 4,2 3,3'],
'9':['0,1 1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,3.6 1,2.6 4,2.6'],'-':['.8,3 3.2,3'],'.':['1.9,0 2.1,0'],'/':['0,0 4,6'],' ':[],':':['2,1.4 2,1.6','2,4 2,4.2']}
def seg_d(X_,Y_,a,b):
    a=np.array(a,float);b=np.array(b,float);d=b-a;L=max(d@d,1e-9);t=np.clip(((X_-a[0])*d[0]+(Y_-a[1])*d[1])/L,0,1)
    return np.hypot(X_-a[0]-d[0]*t,Y_-a[1]-d[1]*t)
def text(img,s,x,y,h,w=None,th=.17,gap=.42,stencil=False):
    """draws into float image (rows from the bottom); x left, y baseline; h cap height"""
    u=h/6; gw0=(w or .60*h)/4; t=th*h/2; cx=x
    for ch in s:
        gw=gw0*(1.32 if ch in 'MW' else .5 if ch in 'I1' and not w else 1)
        g=G.get(ch,[]); 
        x0,x1=int(cx-t-2),int(cx+4*gw+t+3); y0,y1=int(y-t-3),int(y+h+t+3)
        x0=max(x0,0);y0=max(y0,0);x1=min(x1,img.shape[1]);y1=min(y1,img.shape[0])
        if g and x1>x0 and y1>y0:
            Y_,X_=np.mgrid[y0:y1,x0:x1]+.5; d=np.full(X_.shape,1e9)
            for st in g:
                p=[tuple(map(float,q.split(','))) for q in st.split()]
                p=[(cx+t+a*(4*gw-2*t)/4,y+t+b*(h-2*t)/6) for a,b in p]
                for a,b in zip(p[:-1],p[1:]): d=np.minimum(d,seg_d(X_,Y_,a,b))
            v=np.clip(t-d+.5,0,1)
            if stencil and ch in 'O0D9682AUBPRQ': v=v*np.clip(np.abs(X_-(cx+2*gw))-h*.035+.5,0,1)
            img[y0:y1,x0:x1]=np.maximum(img[y0:y1,x0:x1],v)
        cx+=4*gw+gap*gw0*2.0
    return cx-gap*gw0*2-x
def textc(img,s,y,h,**k):
    t=np.zeros((4,4)); w=text(t,s,0,0,h,**k); text(img,s,(img.shape[1]-w)/2,y,h,**k)
WHITE=(.80,.80,.75); YEL=(.80,.57,.09); BLK=(.05,.05,.05); RED=(.62,.13,.09)
def tri(X_,Y_,P):
    P=np.array(P,float); d=np.full(X_.shape,1e9); ar=np.cross(np.r_[P[1]-P[0],0],np.r_[P[2]-P[0],0])[2]; s=np.sign(ar)
    for i in range(3):
        a,b=P[i],P[(i+1)%3]; e=(b-a)/np.linalg.norm(b-a); d=np.minimum(d,s*(e[0]*(Y_-a[1])-e[1]*(X_-a[0])))
    return d   # inside distance
def _put(n,a,c): ITEMS[n]=(np.asarray(a,float),np.ones(a.shape+(3,))*np.asarray(c,float)); return n
def text_mark(name,lines,color=WHITE,h=60,width=None,stencil=False,frame_=False,bar=None,thick=.18,on=None):
    """lines: strings or (string, height in pixels). bar: colour of a stripe at the left; on: background colour (a label)"""
    L=[(l,h) if isinstance(l,str) else l for l in lines]; t=np.zeros((4,4)); w=max(text(t,s,0,0,q,th=thick) for s,q in L); pad=26 if (frame_ or on is not None) else 12
    W=int(max(w+2*pad+(44 if bar is not None else 0),width or 0)); H=int(sum(q*1.36 for _,q in L)+2*pad-.3*L[-1][1]); a=np.zeros((H,W)); y=H-pad
    for s,q in L: y-=q; (text(a,s,pad+40,y,q,th=thick) if bar is not None else textc(a,s,y,q,th=thick,stencil=stencil)); y-=.36*q
    if frame_: a[:6]=a[-6:]=1; a[:,:6]=a[:,-6:]=1
    c=np.ones(a.shape+(3,))*np.array(color)
    if bar is not None: a[8:-8,8:32]=1; c[:,:36]=bar
    if on is not None: k=a[...,None]; return _put(name,np.ones(a.shape),np.asarray(on)*(1-k)+c*k)
    return _put(name,a,c)
def hazard(name,w=620,h=110,pitch=120,colors=(YEL,BLK),slant=1):
    Y_,X_=np.mgrid[0:h,0:w]+.5; s=((slant*X_+Y_)/pitch)%1; e=np.clip((.25-np.abs(s-.5))*pitch*.7+.5,0,1)[...,None]; return _put(name,np.ones((h,w)),e*np.array(colors[0])+(1-e)*np.array(colors[1]))
def symbol(name,w,h,strokes=(),polys=(),color=WHITE,thick=8):
    """strokes: point lists drawn as lines; polys: filled outlines. Pixels, y up"""
    Y_,X_=np.mgrid[0:h,0:w]+.5; a=np.zeros((h,w))
    for p in strokes:
        for q,r in zip(p[:-1],p[1:]): a=np.maximum(a,np.clip(thick-seg_d(X_,Y_,q,r)+.5,0,1))
    import cv2
    for p in polys: m=np.zeros((h,w),np.uint8); cv2.fillPoly(m,[np.round(np.array(p)*8).astype(np.int32)],255,cv2.LINE_AA,3); a=np.maximum(a,m/255.)
    return _put(name,a,color)
def warning(name,color=YEL,down=False,mark_=True):
    P=[(8,8),(162,8),(85,142)] if not down else [(85,8),(162,142),(8,142)]; Y_,X_=np.mgrid[0:150,0:170]+.5; d=tri(X_,Y_,P); a=np.clip(d+.5,0,1); c=np.ones(a.shape+(3,))*np.array(color); f=-1 if down else 1; y=lambda v:v if not down else 150-v
    if mark_: m=np.clip(9-seg_d(X_,Y_,(85,y(48)),(85,y(96)))+.5,0,1)+np.clip(9-seg_d(X_,Y_,(85,y(27)),(85,y(28)))+.5,0,1); c=c*(1-np.clip(m,0,1)[...,None])
    return _put(name,a,c)
def marking_sheet(N=2048,wear=.5):
    """packs all markings; returns an RGBA picture (rows from the bottom)"""
    RECTS.clear(); H=N//2; A=np.zeros((H,N),np.float32); C=np.full((H,N,3),.5,np.float32); x=y=8; sh=0
    used={d[0] for d in DECALS}; miss=used-set(ITEMS)
    if miss: raise KeyError(f'markings used but not defined: {sorted(miss)}')
    for n,(a,c) in sorted(((k,v) for k,v in ITEMS.items() if k in used),key=lambda k:-k[1][0].shape[0]):
        h,w=a.shape
        if x+w+8>N: x=8; y+=sh+12; sh=0
        if y+h>H: raise ValueError('the marking sheet is full; make some markings smaller')
        A[y:y+h,x:x+w]=a; C[max(y-6,0):y,x:x+w]=c[:1]; C[y+h:y+h+6,x:x+w]=c[-1:]; C[y:y+h,x:x+w]=c; RECTS[n]=(x/N,y/H,(x+w)/N,(y+h)/H,h/w); x+=w+12; sh=max(sh,h)
    Y_,X_=np.mgrid[0:H,0:N]; P=np.stack([X_,Y_,np.zeros_like(X_)],-1).reshape(-1,3)/100.; n1=fbm(P,1.2,3,3.).reshape(A.shape); n2=fbm(P,9.,3,8.).reshape(A.shape); n3=fbm(P,3.,3,5.,(1,.12,1)).reshape(A.shape)
    k=wear*.16; A=A*(1-.9*sst(.68-k,.76-k,n2*.62+n1*.42))*(1-.6*sst(.74-k*.5,.78-k*.5,n3))*.95; return np.dstack([np.clip(C*(.80+.35*n1[...,None]),0,1),A])
def project(unit=1.,log=print):
    """turns every decal(...) call into a patch that lies on the parts below it"""
    cache={}; whole=[]
    def tris_all():
        if not whole: whole.append(tris_of(lambda p:p['tag']!='bolt' and p['mat'] not in RAWMATS))
        return whole[0]
    for name,o,n,w,up,grid,depth,rot,g,b,at in DECALS:
        if (g,b) not in cache: cache[g,b]=tris_of(lambda p:p['group']==g and p['bone']==b and p['tag'] not in('bolt','noray') and p['mat'] not in RAWMATS)
        T=cache[g,b]; F=frame(o,n,up); n=nrm(n); depth=depth*unit
        if rot: F=F@R('z',rot)
        r=RECTS[name]; h=w*r[4]; hit=raycast(T,o+n*depth,-n,2*depth)
        if hit is None: log(f'marking {name} hits nothing at {np.round(o,3)}'); continue
        gx,gy=(grid,max(1,round(grid*r[4]))) if grid>1 else (1,1); P=[];UV=[]; miss=0
        for j in range(gy+1):
            for i in range(gx+1):
                a,c=i/gx,j/gy; p=F[:3,3]+F[:3,0]*(a-.5)*w+F[:3,1]*(c-.5)*h; q0=raycast(T,p+n*depth,-n,2*depth)
                if q0 is None or abs((q0[0]-hit[0])@n)>.25*w: miss+=1
                if grid==1: hp,hn,_=hit; q=p+n*(((hp-p)@hn)/(n@hn))+hn*.0035*unit
                else: q=(q0[0] if q0 else p+n*((hit[0]-p)@n))+n*.005*unit
                P.append(q);UV.append((r[0]+(r[2]-r[0])*a,r[1]+(r[3]-r[1])*c))
        if miss: log(f'marking {name}: {miss} of {len(P)} corners hang over an edge or run onto another part (it will look cut) at {np.round(o,3)}')
        A_=tris_all(); cov=sum(raycast(A_,q+n*.012*unit,n,.24*unit) is not None for q in P)
        if cov: log(f'marking {name}: {cov} of {len(P)} corners are covered by another part at {np.round(o,3)}')
        f=[(j*(gx+1)+i,j*(gx+1)+i+1,(j+1)*(gx+1)+i+1,(j+1)*(gx+1)+i) for j in range(gy) for i in range(gx)]
        with use(group=g,bone=b,atlas='decal',mirror=False): M=X.M; X.M=np.eye(4); piece(P,f,'decal',uv=[[UV[k] for k in q] for q in f],orient=False); X.M=M
