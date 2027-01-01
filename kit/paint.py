"""Surfaces. Turns baked position, normal and mask maps into base colour, occlusion/roughness/metal and height.

Every material is a small dictionary; `material(name, like, **changes)` makes a new one. Amounts run from 0 to 1.
All pattern sizes are relative to the model (a 5 m machine is the reference), so a 24 cm prop gets fine grain too."""
import numpy as np, cv2

BASE=dict(color=(.4,.4,.4),rough=.5,metal=0.,vary=.3,hue=.06,       # flat look and how much it drifts
    peel=.3,grain=0.,brushed=0.,cast=0.,                            # fine relief: paint skin, noise, brushed lines, casting
    wear=0.,bare=(.72,.71,.69),primer=None,chips=0.,patches=0.,                # what shows on worn convex edges and in chips; patches: 0..1 rust breaking through on open faces
    rust=0.,dirt=.6,dust=.3,streaks=0.,oil=0.,scratch=.4,           # what lies on top
    pattern=None,pscale=.021,pdepth=.004,                           # grille, knurl, ribs, leather, weave, veins, lace, strands (hair, follows piece(flow=...))
    round=True,                                                     # baked rounding of edges; off for thin sheets close together (feathers, lace, hair), where it only makes noise
    follow=False,                                                   # lay a flat pattern along piece(flow=...), such as the length and width of a pleated frill, instead of along the axes
    lift=0.,                                                        # metres that a stencilled or patched material stands out (embroidery)
    heat=None,cavity=None,cavity_amount=.8)                         # heat tint along z (z0,z1); colour of the recesses
MATS={}
def material(name,like=None,**k):
    d=dict(BASE); d.update(MATS.get(like or name,{})); d.update(k); MATS[name]=d; return name
def defaults():
    MATS.clear()
    material('paint',color=(.372,.377,.328),rough=.5,metal=.0,wear=.7,chips=.6,primer=(.20,.19,.17),rust=.8,streaks=.6,scratch=.6,dust=.35)
    material('steel',color=(.55,.55,.54),rough=.38,metal=.95,vary=.35,peel=.1,cast=.5,wear=.6,bare=(.78,.78,.77),rust=.3,dirt=.75,oil=.4,scratch=.4)
    material('bright',color=(.76,.76,.75),rough=.25,metal=1.,vary=.12,hue=.02,peel=0,brushed=.5,wear=.2,bare=(.85,.85,.84),dirt=.5,oil=.6,scratch=.5,dust=.1)
    material('black',color=(.07,.07,.07),rough=.72,metal=0.,peel=.2,grain=.4,wear=0.,scratch=.1,dust=.35,dirt=.4)
    material('rubber',color=(.075,.075,.078),rough=.8,metal=0.,grain=.6,peel=0,scratch=.1,dust=.3,dirt=.4)
    material('heat','steel',color=(.50,.45,.38),rough=.32,metal=1.,heat=(0,1),rust=.25,brushed=.2)
    material('copper','steel',color=(.60,.36,.22),rough=.36,metal=1.,bare=(.80,.52,.36),rust=0)
    material('grille','steel',pattern='grille',color=(.30,.30,.30),wear=.3)
    material('tissue',color=(.74,.42,.38),rough=.30,vary=.35,hue=.10,peel=0,dust=0,dirt=0,scratch=0,pattern='veins',cavity=(.42,.10,.10),cavity_amount=.8)
    material('bone',color=(.80,.74,.60),rough=.42,vary=.25,peel=0,cast=.3,dust=0,dirt=0,scratch=0,cavity=(.45,.30,.18))
defaults()

# ---------- noise
_LAT=np.random.RandomState(7).rand(64,64,64).astype(np.float32)
def vnoise(p):
    p=np.asarray(p,np.float32); n=len(p)
    if n<=CHUNK: return _vnoise(p)
    r=np.empty(n,np.float32)      # small blocks stay in the processor's cache: same numbers, several times faster
    for a in range(0,n,CHUNK): r[a:a+CHUNK]=_vnoise(p[a:a+CHUNK])
    return r
CHUNK=8192
def _vnoise(p):
    b=np.floor(p); f=p-b; f=f*f*(3-2*f); i=b.astype(np.int32)&63; j=(i+1)&63; fx,fy,fz=f.T
    x0,x1=i[:,0]<<12,j[:,0]<<12; y0,y1=i[:,1]<<6,j[:,1]<<6; z0,z1=i[:,2],j[:,2]; t=_LAT.ravel().take
    def row(yz): a=t(x0+yz); return a+(t(x1+yz)-a)*fx
    a=row(y0+z0); a+=(row(y1+z0)-a)*fy; c=row(y0+z1); c+=(row(y1+z1)-c)*fy; return a+(c-a)*fz
KEPT={}     # noise of the sheet being painted; colour versions of a sheet use the same noise again
def fbm(p,s,o=3,off=0.,st=(1,1,1)):
    if p is KEPT.get('p'):
        k=(s,o,off,st)
        if k not in KEPT: KEPT[k]=_fbm(p,s,o,off,st); KEPT[k].flags.writeable=False
        return KEPT[k]
    return _fbm(p,s,o,off,st)
def _fbm(p,s,o,off,st):
    p=np.asarray(p,np.float32)*np.array(st,np.float32); r=0;a=1.;t=0
    for k in range(o): r=r+a*vnoise(p*(s*2**k)+off+17.3*k); t+=a; a*=.55
    return r/t
def sst(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def cells(p,s,off=0.):
    """distance to the two nearest random points: f2-f1 gives leather-like creases"""
    p=np.asarray(p,np.float32)*s+off; i=np.floor(p).astype(np.int32); f1=np.full(len(p),9.,np.float32); f2=f1.copy()
    for a in(-1,0,1):
        for b in(-1,0,1):
            for c in(-1,0,1):
                q=i+np.array((a,b,c)); k=q&63; o=np.stack([_LAT[k[:,0],k[:,1],k[:,2]],_LAT[k[:,1],k[:,2],k[:,0]-31],_LAT[k[:,2]-17,k[:,0],k[:,1]]],1)
                d=((q+o-p)**2).sum(1); m=d<f1; f2=np.where(m,f1,np.minimum(f2,d)); f1=np.where(m,d,f1)
    return np.sqrt(f1),np.sqrt(f2)
def dominant(p,n):
    """2D coordinates on the face a point lies on (for flat patterns)"""
    k=np.abs(n).argmax(1); u=np.where(k==0,p[:,1],p[:,0]); v=np.where(k==2,p[:,1],p[:,2]); return u,v

def _scratches(H,W,ppu,seed):
    rs=np.random.RandomState(seed+11); S=np.zeros((H,W),np.float32); k=W/1024
    for i in range(int(2800*k*k)):
        L=rs.exponential(.055)*ppu+4; an=rs.uniform(0,6.283); x,y=rs.uniform(0,W),rs.uniform(0,H); t=np.linspace(0,1,7); cu=rs.normal(0,.14)
        q=np.stack([x+np.cos(an)*L*t-np.sin(an)*cu*L*t*t,y+np.sin(an)*L*t+np.cos(an)*cu*L*t*t],1); v=rs.uniform(.25,1)**1.5
        cv2.polylines(S,[np.round(q*8).astype(np.int32)],False,float(v),1,cv2.LINE_AA,3)
    return S

def compose(P,N,ID,mats,ao,convex,cavity,flat,marks,ppm,unit=1.,seed=0,relief=None,tints=(),flow=None):
    """P,N: HxWx3; ID: HxW index into mats, -1 empty; ao, convex, cavity: HxW 0..1; flat: 1 on real bevel faces.
    Returns base colour (sRGB), occlusion/roughness/metal, height in metres, mask."""
    H,W=ID.shape; mask=ID>=0; ix=np.flatnonzero(mask.ravel()); g=lambda a:a.reshape(H*W,-1)[ix].squeeze()
    p0=g(P).astype(np.float32); p=p0/unit; n=g(N)
    if KEPT.get('P') is P and KEPT.get('unit')==unit: p=KEPT['p']
    else: KEPT.clear(); KEPT.update(P=P,unit=unit,p=p)
    a=g(ao); cx=g(convex); cv=g(cavity); d=g(ID).astype(int); bev=g(flat); ppu=ppm*unit
    par=lambda k:np.array([m[k] for m in mats],np.float32)[d]
    big=fbm(p,1.1,3,1.); med=fbm(p,6.,3,5.); fin=fbm(p,40.,3,9.); vf=fbm(p,130.,2,2.); rn=fbm(p,3.2,4,21.); chip=fbm(p,24.,3,31.); strk=fbm(p,16.,3,4.,(1,1,.09))
    side=1-np.clip(np.abs(n[:,2]),0,1)**2; up=np.clip(n[:,2],0,1); cav=np.clip(np.maximum(1-sst(.06,.60,a),(1-sst(.25,.80,cv))*.9),0,1)
    base=par('color').copy(); rough=par('rough'); met=par('metal'); h=np.zeros(len(ix),np.float32)
    def mix(c,k): k=np.clip(k,0,1)[:,None]; base[:]=base*(1-k)+np.asarray(c,np.float32)*k
    def to(arr,v,k): k=np.clip(k,0,1); arr[:]=arr*(1-k)+v*k
    lf=par('lift'); h+=lf if relief is None else lf*g(relief)
    for t,c_ in tints: mix(c_,g(t))
    va=par('vary'); base*=(1+va*(1.0*(big-.5)+.9*(med-.5)+.5*(fin-.5)))[:,None]
    base*=1+((fbm(p,2.3,2,44.)-.5)*par('hue')*1.6)[:,None]*np.array((1,.2,-1.2),np.float32); rough+=(.22*(med-.5)+.14*(fin-.5))*np.where(met>.5,1,.8)
    h+=unit*(par('peel')*.0022*(fin-.5)+par('grain')*.0022*(vf-.5)+par('cast')*(.0024*(fbm(p,75.,2,61.)-.5)+.003*(med-.5))+.0045*(med-.5)*par('peel'))
    b=par('brushed')
    if b.any():
        l=vnoise(p*np.array((260,260,9),np.float32)+3)-.5; h+=unit*b*.0007*l; rough+=b*.18*l; base*=(1+b*.14*l)[:,None]
    # ----- heat tint and patterns, per material
    for i,m in enumerate(mats):
        s=np.flatnonzero(d==i)
        if not len(s): continue
        if m['heat']:
            z0,z1=m['heat']; t=np.clip((p0[s,2]-z0)/(z1-z0),0,1)+.12*(med[s]-.5); xp=[0,.22,.40,.55,.68,.80,.90,1.]
            cs=np.array([(.40,.35,.31),(.55,.47,.36),(.60,.52,.38),(.60,.47,.32),(.54,.38,.30),(.42,.34,.40),(.34,.37,.46),(.24,.23,.23)]); base[s]=np.stack([np.interp(t,xp,cs[:,k]) for k in range(3)],1)*(.85+.35*fin[s])[:,None]
        k=m['pattern']; sc=m['pscale']; dp=m['pdepth']*unit
        if not k: continue
        u,v=dominant(p[s],n[s]) if flow is None or not m['follow'] else (g(flow)[s][:,:2]/unit).T; u,v=u/sc,v/sc
        if k=='grille':
            r=np.sqrt(3.); hd=lambda x,y:np.hypot((x+.5)%1-.5,(y/r+.5)%1*r-r/2); ho=1-sst(.34,.42,np.minimum(hd(u,v),hd(u+.5,v+r/2)))
            base[s]=base[s]*(1.3*(1-ho))[:,None]+.015*ho[:,None]; met[s]*=1-ho; h[s]-=dp*ho
        elif k=='knurl':
            t=lambda x:1-np.abs((x%1)*2-1); q=np.minimum(t(u+v),t(u-v)); h[s]+=dp*np.minimum(q*1.4,.9); cav[s]=np.maximum(cav[s],np.clip(.45-q,0,1)*1.4)
        elif k=='ribs':
            q=sst(.15,.35,np.abs((v%1)-.5)*2); h[s]+=dp*q; cav[s]=np.maximum(cav[s],.8*(1-q))
        elif k=='leather':
            f1,f2=cells(p[s],1/sc,5.); q=sst(.02,.30,f2-f1); h[s]+=dp*(q*(.8+.4*vf[s])); cav[s]=np.maximum(cav[s],.7*(1-q))
        elif k=='weave':
            q=np.where((np.floor(u)+np.floor(v))%2==0,np.sin(np.pi*(u%1)),np.sin(np.pi*(v%1))); h[s]+=dp*q; cav[s]=np.maximum(cav[s],.6*(1-q))
        elif k=='lace':     # a fine net with rosettes worked into it
            r=np.sqrt(3.); hd=lambda x,y:np.hypot((x+.5)%1-.5,(y/r+.5)%1*r-r/2); ho=1-sst(.22,.36,np.minimum(hd(u,v),hd(u+.5,v+r/2)))
            U,V_=u/9,v/9; V_=V_+.5*(np.floor(U)%2); x,y=(U%1)-.5,(V_%1)-.5; q=np.hypot(x,y); t=np.arctan2(y,x); full=np.maximum(1-sst(.0,.05,np.abs(q-.27)-.10*np.abs(np.cos(2.5*t))+.03),1-sst(.07,.10,q)); ho=ho*(1-full)
            base[s]*=(1-.30*ho-.07*(1-full))[:,None]; h[s]+=dp*(.55*full+.45*(1-ho)); cav[s]=np.maximum(cav[s],.30*ho)
        elif k=='strands':  # hair, fur, fringe: fine strands and broader locks along the direction given by piece(flow=...)
            q=(p0[s] if flow is None else g(flow)[s])/(sc*unit); f1=vnoise(q*.9+7); f2=vnoise(q*2.1+19); lk=vnoise(q*.23+31); t=.45*f1+.35*f2+.20*lk; dk=1-sst(.22,.46,.55*f1+.45*lk)
            base[s]*=(1+.34*(t-.5)+.20*(lk-.5))[:,None]; h[s]+=dp*(t+.9*lk-.5*dk); cav[s]=np.maximum(cav[s],.85*dk); rough[s]+=.16*(f2-.5)
        elif k=='veins':
            wv=p[s]+.06*np.stack([fbm(p[s],7,2,o) for o in(3.,8.,13.)],1); q=np.abs(fbm(wv,9.,2,71.)-.5); w=(1-sst(.006,.022,q))*sst(.45,.6,med[s])
            mixc=np.array((.45,.08,.10),np.float32); base[s]=base[s]*(1-.6*w[:,None])+mixc*.6*w[:,None]; h[s]+=dp*.5*w; rough[s]-=.08*w
    c=[m['cavity'] for m in mats]
    for i,m in enumerate(mats):
        if m['cavity']: s=d==i; k=np.zeros(len(d),np.float32); k[s]=cav[s]*m['cavity_amount']; mix(m['cavity'],k)
    # ----- worn edges and chips
    wr=par('wear'); bare=par('bare'); pr=np.array([m['primer'] is not None for m in mats])[d]
    e=np.clip(np.maximum(cx,.55*bev*sst(.4,.8,cv)),0,1); k=e*.95+1.0*(chip-.5)+.70*(rn-.5)+.25*(vf-.5); lo=.88-.46*wr
    ew=sst(lo,lo+.16,k)*(wr>0)*(1-.55*cav); chf=fbm(p,48.,3,77.); cc=par('chips')
    ch=sst(0,.02,chf*.66+rn*.30+.10*(med-.5)+.18*np.minimum(e*2,1)-(.80-.12*cc))*(cc>0); w=np.clip(np.maximum(ew,ch*.95),0,1)
    halo=np.clip(np.maximum(sst(lo-.14,lo+.02,k),sst(-.035,-.01,chf*.66+rn*.30+.10*(med-.5)+.18*np.minimum(e*2,1)-(.80-.12*cc))*(cc>0))-w,0,1)*pr*(wr>0)
    if pr.any(): prc=np.array([m['primer'] or (0,0,0) for m in mats],np.float32)[d]; base[:]=base*(1-.6*halo[:,None])+prc*.6*halo[:,None]
    ww=(w*.95)[:,None]; base[:]=base*(1-ww)+bare*(.78+.45*fin)[:,None]*ww; to(rough,.34+.2*(fin-.5),w*.9); to(met,1.,w*.95); h-=unit*.0011*w*pr
    # ----- rust seeps from recesses and worn edges and runs down
    ra=par('rust')
    if ra.any():
        ru=np.clip(sst(.50,.64,rn+.13*cav+.05*np.minimum(e,1)+.03*w)*sst(.40,.62,med+.12*cav),0,1)*np.clip(.12+cav*.9+e*.15+.25*w,0,1)
        ru=np.maximum(ru,sst(.62,.76,strk)*sst(.52,.68,rn)*side*.6)*np.clip(ra*1.15,0,1); pt=par('patches'); q_=.6*rn+.4*chip+.04*(vf-.5); ru=np.maximum(ru,np.where(pt>0,sst(.68-.20*pt,.72-.20*pt,q_),0)); rc=np.stack([.285+.14*(chip-.3),.175+.09*(chip-.4),.10+.02*fin],1)*(.6+.8*fin)[:,None]
        k=np.clip(ru,0,.8)[:,None]; base[:]=base*(1-k)+rc*k; to(rough,.9,ru); to(met,.0,ru); h+=unit*.0012*ru*(vf-.35)*2
    # ----- drawn marks: groove, slot, gouge, dent, weld
    for kind,at,pts,nn,wd in marks:
        lo_=pts.min(0)-.03*unit-wd*2; hi_=pts.max(0)+.03*unit+wd*2; c=np.flatnonzero(((p0>lo_)&(p0<hi_)).all(1)); c=c[(n[c]@nn)>.7]
        if not len(c): continue
        D=np.full(len(c),1e9,np.float32); A=np.zeros(len(c),np.float32); run=0.
        for A_,B_ in zip(pts[:-1],pts[1:]):
            q=B_-A_; L=max(q@q,1e-12); t=np.clip((p0[c]-A_)@q/L,0,1); v=p0[c]-A_-t[:,None]*q; v=v-(v@nn)[:,None]*nn; dd=np.linalg.norm(v,axis=1)/(1-.8*np.abs(2*t-1) if kind=='gouge' else 1.)
            m=dd<D; D[m]=dd[m]; A[m]=run+t[m]*np.sqrt(L); run+=np.sqrt(L)
        px=1/ppm
        def put(col,k): k=np.clip(k,0,1)[:,None]; base[c]=base[c]*(1-k)+np.asarray(col,np.float32)*k
        if kind in('groove','slot'):
            k=1-sst(wd*.6,wd*.6+px*1.3,D); h[c]-=.004*unit*k; put((.05,.048,.042),k*.86); rough[c]=rough[c]*(1-k)+.9*k; met[c]*=1-k
            k=sst(wd*.6,wd+px,D)*(1-sst(wd+px,wd+3.2*px,D))*sst(.45,.6,chip[c])*wr[c]*.8; put((.50,.49,.47),k); put((.26,.16,.09),(1-sst(wd,.03*unit,D))*sst(.45,.7,rn[c])*.5*side[c]*ra[c])
        elif kind=='weld':
            k=1-sst(wd*.7,wd,D); r=.6+.4*np.sin(A/wd*3.6-2.2*(D/wd)**2); h[c]+=.7*wd*k*np.sqrt(np.clip(1-(D/wd)**2,0,1))*(.75+.25*r); put((.36,.34,.32),k*(.45+.4*r)); put((.2,.14,.12),(1-sst(wd,wd*2.6,D))*(1-k)*.35); met[c]=met[c]*(1-k)+.9*k
        else:
            D=D+(.35*wd)*(chip[c]-.5)*2; k=1-sst(wd*.35,wd*.8+px,D); h[c]-=(.0045 if kind=='gouge' else .009)*unit*k; put((.27,.265,.25),k*.8); met[c]=met[c]*(1-k)+.95*k; rough[c]=rough[c]*(1-k)+.40*k
            r=sst(wd*.6,wd,D)*(1-sst(wd+px,wd*1.5+2*px,D)); put((.55,.54,.52),r*.45*sst(.3,.6,chip[c])); h[c]+=.0018*unit*r
    # ----- grime
    di=par('dirt'); mix((.078,.072,.062),np.clip(cav*di*1.05*(.6+.8*med),0,.9)); to(rough,.86,cav*di*.8); to(met,.1,cav*di*.6)
    gr=sst(.50,.70,fbm(p,13.,4,91.)*.7+.3*big); mix((.16,.145,.12),gr*di*.42*(par('metal')<.5)); to(rough,.72,gr*di*.4)   # broken-up film of grime on open faces
    st=par('streaks'); mix((.13,.115,.095),sst(.52,.74,strk)*side*sst(.35,.6,big)*.65*st)
    oi=par('oil'); k=sst(.50,.62,rn+.35*cav)*oi*.7; mix((.045,.04,.034),k*.8); to(rough,.20,k)
    du=sst(.4,.95,up)*sst(.35,.65,med)*par('dust'); mix((.43,.40,.34),du); to(rough,.92,du); low=(1-sst(0,.18,(p[:,2]-p[:,2].min())/5+.07*(med-.5)))*par('dust')*sst(.3,.7,rn+.1); mix((.36,.32,.26),low); to(rough,.9,low)
    # ----- fine scratches, drawn in texture space
    S=KEPT.get(('scratch',seed))
    if S is None: S=KEPT['scratch',seed]=_scratches(H,W,ppu,seed)
    s=S.ravel()[ix]*sst(.42,.60,med*.5+rn*.5)*par('scratch')*np.where(met>.5,.7,1); base[:]=base*(1-s[:,None])+(bare*1.08)*s[:,None]; to(rough,.36,s); to(met,.95,s*.8*(par('metal')+pr)); h-=unit*.0007*s
    out=lambda x,c:_full(x,ix,H,W,c); return out(np.clip(base,0,1),3),out(np.stack([.25+.75*np.clip(a,0,1)*(.6+.4*cv),np.clip(rough,.05,1),np.clip(met,0,1)],1),3),out(h,1)[...,0],mask
def _full(x,ix,H,W,c): o=np.zeros((H*W,c),np.float32); o[ix]=x.reshape(-1,c); return o.reshape(H,W,c)

def height_normal(h,mask,ID,ppm):
    """tangent-space slopes from a height map; never looks across the edge of an island"""
    def grad(ax):
        f=np.roll(h,-1,ax);b=np.roll(h,1,ax);mf=np.roll(mask,-1,ax);mb=np.roll(mask,1,ax); return (np.where(mf,f,h)-np.where(mb,b,h))*ppm/np.maximum(mf.astype(int)+mb.astype(int),1)
    n=np.dstack([-np.clip(grad(1),-1.6,1.6),-np.clip(grad(0),-1.6,1.6),np.ones(h.shape)]); return n/np.linalg.norm(n,axis=2)[...,None]
def blend_normals(a,b):
    """b is laid on top of a (both unit tangent normals)"""
    n=np.dstack([a[...,0]*b[...,2]+b[...,0]*a[...,2],a[...,1]*b[...,2]+b[...,1]*a[...,2],a[...,2]*b[...,2]]); return n/np.maximum(np.linalg.norm(n,axis=2),1e-6)[...,None]
def dilate(img,mask,n=8):
    """bleed colours past the island edges so that mip levels show no seams"""
    img=img.astype(np.float32).copy(); m=mask.astype(np.float32); k=np.ones((3,3),np.float32)
    for _ in range(n):
        c=cv2.filter2D(m,-1,k,borderType=cv2.BORDER_CONSTANT); s=cv2.filter2D(img*m[...,None],-1,k,borderType=cv2.BORDER_CONSTANT); new=(m==0)&(c>0); img[new]=s[new]/c[new][:,None]; m[new]=1
    img[m==0]=img[mask].mean(0) if mask.any() else .5; return img
