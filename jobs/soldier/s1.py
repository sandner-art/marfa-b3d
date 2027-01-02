import os, sys; sys.path.insert(0, os.path.abspath('../hovercycle'))
from kit.scene import *; from kit.marks import *; from lib import *; import lib
begin(); OFF.clear(); MODS.clear()
SCALE=1.08; K=Sc(SCALE,SCALE,SCALE)
mx=lambda v:V(v)*V(-1,1,1)
P0=dict(wear=.8,chips=.5,rust=.5,dust=.3,streaks=.45,vary=.4,hue=.10,dirt=.8,rough=.38,metal=.35,bare=(.66,.62,.55))
material('paint',color=(.30,.275,.215),**P0)
C0=dict(pattern='weave',pscale=.006,pdepth=.0006,rough=.88,metal=0.,wear=.25,dirt=.75,dust=.35,vary=.5,hue=.1,chips=0.,rust=0.)
material('cloth','rubber',color=(.205,.205,.145),**C0); material('web','rubber',color=(.20,.165,.12),**{**C0,'pscale':.008,'pdepth':.0009}); material('pack','rubber',color=(.225,.215,.145),**{**C0,'pscale':.009,'pdepth':.0009})
material('under','rubber',color=(.085,.082,.075),**C0); material('leather','rubber',color=(.215,.165,.125),pattern='leather',pscale=.02,pdepth=.0012,rough=.62,wear=.6,dirt=.8,dust=.4,vary=.4); material('sole','rubber',color=(.10,.09,.08),dust=.6)
material('gun','steel',color=(.34,.335,.32),wear=.6,rust=.3,rough=.42,metal=.85); material('dark','steel',color=(.22,.217,.205),wear=.5,rust=.2,rough=.5,metal=.7); material('mesh','grille',pattern='grille',pscale=.006) if False else material('mesh','dark',pattern='grille',pscale=.007,pdepth=.002)
def visorpic(W=256,H=128):
    y,x=np.mgrid[0:H,0:W]; x=x/W; y=y/H; g=.55+.45*np.exp(-((x-.5)/.30)**2-((y-.45)/.45)**2); c=np.stack([1.0*g,.36*g+.22*np.exp(-((x-.55)/.14)**2-((y-.4)/.25)**2),.03+.10*np.exp(-((x-.55)/.10)**2-((y-.4)/.2)**2)],-1)
    l=((np.abs(y-.22)<.012)&(x>.15)&(x<.45))|((np.abs(y-.80)<.012)&(x>.55)&(x<.85))|((np.abs(x-.15)<.005)&(y>.22)&(y<.5))|((np.abs(x-.85)<.005)&(y>.55)&(y<.8)); return np.clip(c+l[...,None]*np.array([.25,.22,.08]),0,1)
glow('glow_visor',(1,1,1),1.15,visorpic()); glow('glow_screen',(.20,.85,.45),1.0); glow('glow_lamp',(1.,.9,.68),1.3)
# ================= joints (design size, scaled by K)
SH,EL,WR=V(.212,.015,1.462),V(.424,.030,1.250),V(.610,.005,1.064); HD=nrm(WR-EL)
J={'Hips':(None,(0,0,.975),(0,0,1.07)),'Spine':('Hips',(0,0,1.07),(0,0,1.18)),'Spine1':('Spine',(0,0,1.18),(0,0,1.31)),'Spine2':('Spine1',(0,0,1.31),(0,0,1.50)),'Neck':('Spine2',(0,.01,1.525),(0,0,1.62)),'Head':('Neck',(0,0,1.62),(0,0,1.87)),
 'Shoulder.L':('Spine2',(.045,.01,1.455),SH),'Arm.L':('Shoulder.L',SH,EL),'ForeArm.L':('Arm.L',EL,WR),'Hand.L':('ForeArm.L',WR,WR+HD*.09),
 'UpLeg.L':('Hips',(.108,0,.945),(.128,-.018,.525)),'Leg.L':('UpLeg.L',(.128,-.018,.525),(.140,.018,.10)),'Foot.L':('Leg.L',(.140,.018,.10),(.155,-.115,.028)),'ToeBase.L':('Foot.L',(.155,-.115,.028),(.160,-.20,.025))}
# hand frame: +Z along the arm, +X = back of the hand towards the front of the body (thumb side), -Y... built below
hz=HD; hn=nrm(V(.70,-.10,.70)-hz*(V(.70,-.10,.70)@hz)); ht=np.cross(hz,hn); ht=ht if ht[1]<0 else -ht   # hn: back of the hand, ht: thumb side (front)
H=np.eye(4); H[:3,0]=ht; H[:3,1]=np.cross(hz,ht); H[:3,2]=hz; H[:3,3]=WR; BS=1 if H[:3,1]@hn>0 else -1   # local y*BS = back of the hand
GS=H@Tr(0,0,-.012)@Sc(1.13,1.13,1.08)   # thick gloves
def hp(t,b,l): return xf(GS,V(t,b*BS,l))
FI=[('Index',.030,.0,.095),('Middle',.0095,.0,.100),('Ring',-.011,.0,.096),('Pinky',-.030,.0,.088)]; FL=(.040,.030,.026)
def fpts(t,l0,bend=(14,22,18)):
    p=[V(t,-.002,l0)]; a=0
    for L,b in zip(FL,bend): a+=math.radians(b); p.append(p[-1]+V(0,-math.sin(a),math.cos(a))*L*(.9 if abs(t)>.025 else 1))
    return p
for n,t,_,l0 in FI[:2]:
    q=[hp(*p) for p in fpts(t if n=='Index' else -.010,l0)]; J[f'Hand{n}1.L']=('Hand.L',q[0],q[1]); J[f'Hand{n}2.L']=(f'Hand{n}1.L',q[1],q[3])
TH=[V(.032,-.012,.022),V(.056,-.026,.052),V(.064,-.036,.090)]; J['HandThumb1.L']=('Hand.L',hp(*TH[0]),hp(*TH[1])); J['HandThumb2.L']=('HandThumb1.L',hp(*TH[1]),hp(*TH[2]))
B={}
for k,(p,a,b) in J.items():
    B[k]=(p,V(a)*SCALE,V(b)*SCALE)
for k,(p,a,b) in J.items():
    if k.endswith('.L'): B[k[:-2]+'.R']=(p[:-2]+'.R' if p.endswith('.L') else p,mx(a)*SCALE,mx(b)*SCALE)
bones(B)
# ================= tools
def shell(fn,nu,nv,t,mat='paint',lip=0,lipmat=None,w=None,uv=False,us=None,sides=True,out=None,**k):
    """curved plate: fn(u,v) is its outer side for u,v from 0 to 1. lip: thickness of the rolled edge"""
    if out is not None:
        q=V(fn(.5,.5)); m=np.cross(V(fn(.52,.5))-q,V(fn(.5,.52))-q)@(q-V(out)); t=abs(t)
        if m<0: f0=fn; fn=lambda u,v:f0(1-u,v)
    if lib.LITE:
        nu,nv=max(3,round(nu*.5)) if nu>2 else nu,max(1,round(nv*.5)); lip=0
        if us is not None: us=[u for i,u in enumerate(us) if i%2==0 or i==len(us)-1]
    U=np.linspace(0,1,nu+1) if us is None else us; nu=len(U)-1; W=np.linspace(0,1,nv+1); P=np.array([[fn(u,v) for u in U] for v in W]); e=1e-3
    N=np.array([[nrm(np.cross(V(fn(min(u+e,1),v))-V(fn(max(u-e,0),v)),V(fn(u,min(v+e,1)))-V(fn(u,max(v-e,0))))+1e-12) for u in U] for v in W])
    c=P.reshape(-1,3).mean(0); I=lambda r,i:r*(nu+1)+i; m=(nu+1)*(nv+1)
    f=[(I(r,i),I(r,i+1),I(r+1,i+1),I(r+1,i)) for r in range(nv) for i in range(nu)]
    if t and sides:
        rim=[I(0,i) for i in range(nu)]+[I(r,nu) for r in range(nv)]+[I(nv,i) for i in range(nu,0,-1)]+[I(r,0) for r in range(nv,0,-1)]
        v=np.r_[P.reshape(-1,3),(P-N*t).reshape(-1,3)]; f=f+[tuple(i+m for i in q)[::-1] for q in f]+[(b,a,a+m,b+m) for a,b in zip(rim,rim[1:]+rim[:1])]
    else: v=P.reshape(-1,3)
    if lib.LITE and t and sides:   # only the outside and its edge
        f=[q for q in f if not all(i>=m for i in q)]
    UV=None
    if uv: q=[(u,w_) for w_ in W for u in U]; UV=[[q[i%m] for i in g] for g in f]
    p=piece(v,f,mat,orient=False,w=None if w is None else [w(x) for x in v],uv=UV,sharp=k.pop('sharp',50),**k)
    if lip:
        ed=[P[0,i] for i in range(nu)]+[P[r,nu] for r in range(nv)]+[P[nv,i] for i in range(nu,0,-1)]+[P[r,0] for r in range(nv,0,-1)]; 
        ed=[q for i,q in enumerate(ed) if np.linalg.norm(q-ed[i-1])>1e-4]; tube(ed,lip,lipmat or mat,5,closed=True,**({} if w is None else {}))
    return p
def rigid(d,*ps):
    """gives the last parts a fixed mix of joints"""
    for p in ps: p['w']=[dict(d)]*len(p['v'])
def since(n,d):
    for p in PIECES[n:]:
        dd=d
        if p['rev']: dd={swap(k):a for k,a in d.items()}
        p['w']=[dict(dd)]*len(p['v'])
def ss(x,a,b): return np.clip((x-a)/(b-a),0,1)**2*(3-2*np.clip((x-a)/(b-a),0,1))
TP=np.array([(.86,.170,.120,.150),(.95,.178,.128,.155),(1.03,.168,.124,.138),(1.12,.160,.122,.124),(1.22,.172,.134,.130),(1.33,.196,.150,.146),(1.42,.200,.146,.148),(1.49,.165,.115,.128),(1.54,.100,.082,.095),(1.60,.075,.072,.082)])
def tor(th,z,o=0.,e=2.35):
    """point round the trunk; th in degrees, 0 = front, 90 = left side, o = distance from the clothes"""
    a,bf,bb=[np.interp(z,TP[:,0],TP[:,i])+o for i in(1,2,3)]; t=math.radians(th); s,c=math.sin(t),math.cos(t); g=lambda q:math.copysign(abs(q)**(2/e),q); return V(a*g(s),-(bf if c>0 else bb)*g(c),z)
def tang(th,z,o=0.): return frame(tor(th,z,o),nrm(np.cross(tor(th+1,z,o)-tor(th-1,z,o),V(0,0,1)))*1.,(0,0,1))
def band(z,o,h,t,mat,n=28,a0=0,a1=360,tilt=0):
    an=np.linspace(a0,a1,n+1); L=[]
    for a in an:
        p=tor(a,z,o); q=tor(a,z,o+t); d=V(0,0,h/2); dz=V(0,0,tilt*math.cos(math.radians(a))); L.append([p-d+dz,q-d*.8+dz,q+d*.8+dz,p+d+dz])
    full=abs(a1-a0)>=359; return loft(L[:-1] if full else L,mat,closed=full,bevel=0,**({} if full else {}))
def limb(a,b,rs,mat,n=14,cap=True,bulge=None,**k):
    """ring loft from a to b with (place 0..1, radius x, radius y)"""
    F=frame(a,nrm(V(b)-V(a)),(0,-1,0)); L=np.linalg.norm(V(b)-V(a)); A=np.arange(n)*2*math.pi/n; return loft([xf(F,np.c_[rx*np.cos(A),ry*np.sin(A),np.full(n,s*L)]) for s,rx,ry in rs],mat,bevel=0,cap0=cap,cap1=cap,**k)
# ================= clothes: one body from a distance function
KN,AN,HP_=V(.128,-.018,.525),V(.140,.018,.10),V(.108,0,.945)
def cap(P,a,b,ra,rb):
    a,b=V(a),V(b); d=b-a; t=np.clip((P-a)@d/(d@d),0,1); return np.linalg.norm(P-a-t[:,None]*d,axis=1)-(ra+(rb-ra)*t),t
def smin(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
def body_sdf(P):
    Q=np.c_[np.abs(P[:,0]),P[:,1:]]; z=Q[:,2]; a,bf,bb=[np.interp(z,TP[:,0],TP[:,i]) for i in(1,2,3)]; b=np.where(Q[:,1]<0,bf,bb); r=((Q[:,0]/a)**2.35+(np.abs(Q[:,1])/b)**2.35)**(1/2.35); d=(r-1)*np.minimum(a,b)*.9
    d=np.maximum(d,.90-z); d=np.maximum(d,z-1.585)
    f=lambda x,s:np.sin(x)*s
    # legs
    l1,t1=cap(Q,HP_+V(.006,0,0),KN,.104,.074); l2,t2=cap(Q,KN,AN+V(0,0,.10),.074,.062); ang=np.arctan2(Q[:,1]-.0,Q[:,0]-.13)
    l1=l1-f(t1*38+1.6*np.sin(ang*1.0+1)+Q[:,0]*18,.0042)*(ss(t1,.55,.95)+.35*ss(t1,.35,.0))-f(t1*17+ang*2.,.0035); l2=l2-f(t2*44+1.8*np.sin(ang+.6),.0050)*(ss(t2,.45,.0)+.8*ss(t2,.5,.9))-f(t2*13-ang*2,.003)-.012*np.exp(-((t2-.80)/.16)**2)
    leg=smin(l1,l2,.03); d=smin(d,leg,.045)
    ct=cap(Q,(0,.01,.90),(.10,.02,.93),.095,.10)[0]; d=smin(d,ct,.05)
    # sleeves
    s1,t1=cap(Q,SH-V(.02,0,-.005),EL,.082,.064); s2,t2=cap(Q,EL,WR-HD*.02,.064,.046); q=Q-SH; u=q@nrm(EL-SH); ang=np.arctan2(q[:,1],q@nrm(V(1,0,1)))
    s1=s1-f(t1*26+1.5*np.sin(ang+.5),.0045)*(ss(t1,.45,.95))-f(t1*11+ang*2,.0035); s2=s2-f(t2*34+1.6*np.sin(ang+2),.0045)*ss(t2,.6,.05)-f(t2*12-ang,.0025)
    d=smin(d,smin(s1,s2,.03),.035)
    # cloth over the belly
    d=d-.0035*np.sin(z*95+2.2*np.sin(np.arctan2(Q[:,1],Q[:,0])*1.5))*np.exp(-((z-1.13)/.06)**2)
    return d
def body_w(p):
    x,y,z=p[0]/SCALE,p[1]/SCALE,p[2]/SCALE; s='L' if x>=0 else 'R'; ax=abs(x); q=V(ax,y,z); W={}
    sp=[('Hips',1.),('Spine',ss(z,1.02,1.11)),('Spine1',ss(z,1.12,1.23)),('Spine2',ss(z,1.24,1.36)),('Neck',ss(z,1.50,1.56))]
    T={}
    for i,(n,a) in enumerate(sp): T[n]=a*(1-sp[i+1][1] if i+1<len(sp) else 1)*(1 if i==0 else 1)
    k=sum(T.values()); T={n:a/k for n,a in T.items()}
    da=nrm(EL-SH); u=(q-SH)@da; arm=ss(u,-.065,.045)*ss(ax,.13,.20)*(1-ss(np.linalg.norm(q-SH-da*u),.105,.150)) if z>1.0 and ax>.12 else 0.; 
    if z<1.25 and ax>.27: arm=1.
    sh=.35*ss(ax,.06,.17)*ss(z,1.38,1.46)*(1-arm)
    L1=np.linalg.norm(EL-SH); L2=np.linalg.norm(WR-EL); fo=ss(u,L1-.05,L1+.05); ha=ss(u,L1+L2-.03,L1+L2+.02)
    leg=ss(-z,-1.0,-.84) if ax<.30 and arm<.5 else 0.; kn=ss(-z,-.585,-.465); ft=ss(-z,-.13,-.07)
    o='R' if s=='L' else 'L'; m=.5+.5*ss(ax,-.03,.03)*1. if ax<.03 else 1.; m=ss(ax,-.035,.035)
    def add(n,a):
        if a>1e-3: W[n]=W.get(n,0)+a
    tr=(1-arm)*(1-leg)
    for n,a in T.items(): add(n,a*tr*(1-sh))
    add('Shoulder.'+s,sh*tr)
    add('Arm.'+s,arm*(1-fo)); add('ForeArm.'+s,arm*fo*(1-ha)); add('Hand.'+s,arm*fo*ha)
    for side,mm in((s,m),(o,1-m)): add('UpLeg.'+side,leg*(1-kn)*mm*(1-arm)); add('Leg.'+side,leg*kn*(1-ft)*mm*(1-arm)); add('Foot.'+side,leg*kn*ft*mm*(1-arm))
    k=sum(W.values()); it=sorted(W.items(),key=lambda t:-t[1])[:4]; k=sum(a for _,a in it); return {n:a/k for n,a in it}
def clothes():
    with module('Body','body','Hips',True,required=True), use(K):
        X.atlas='B'; fast=os.environ.get('QUICK')=='1'
        # the sleeves are cut off above the wrist, the trousers inside the boots
        cut=lambda P:np.maximum(np.maximum(body_sdf(P),.27-P[:,2]),(np.abs(P[:,0])*HD[0]+P[:,1]*HD[1]+P[:,2]*HD[2]-(WR@HD-.035))*np.where(P[:,2]>1.0,1,0)-np.where(P[:,2]>1.0,0,1))
        p=surface_mesh(cut,(-.66,-.22,.25),(.66,.22,1.62),.016,'cloth',target=2300 if lib.LITE else 5600,hi_step=None if fast else .0065,sharp=80); p['w']=[body_w(v) for v in p['v']]
        # neck and hood under the helmet
        q=surface_mesh(lambda P:smin(np.linalg.norm((P-V(0,-.005,1.735))/V(.098,.118,.128),axis=1)*.11-.11,cap(P,(0,.012,1.53),(0,.0,1.68),.073,.066)[0]-.0025*np.sin(P[:,2]*260),.03),(-.14,-.16,1.50),(.14,.16,1.90),.016,'under',target=130 if lib.LITE else 420); q['w']=[dict(zip(('Neck','Head'),(1-a,a))) for a in(float(ss(v[2]/SCALE,1.58,1.66)) for v in q['v'])]
# ================= boots, gloves
def boots():
    with module('Body','body','Foot.L'), use(K):
        X.atlas='B'
        with use(mirror=True):
            A=V(.140,.018,.10)
            def sd(P):
                f1=cap(P,(.140,.045,.060),(.152,-.10,.050),.052,.047)[0]; f2=cap(P,(.152,-.10,.046),(.160,-.155,.040),.050,.042)[0]; d=smin(f1,f2,.03); sh=cap(P,(.140,.022,.06),(.134,.008,.35),.058,.073)[0]; d=smin(d,sh,.035); d=d-.003*np.sin(P[:,2]*70+P[:,1]*60)*np.exp(-((P[:,2]-.13)/.05)**2); return np.maximum(np.maximum(d,.022-P[:,2]),P[:,2]-.345)
            p=surface_mesh(sd,(.05,-.24,.0),(.25,.14,.36),.014,'leather',target=300 if lib.LITE else 760,hi_step=None if os.environ.get('QUICK')=='1' else .005); 
            ou=[(.128,.112),(.100,.085),(.090,.03),(.096,-.05),(.098,-.12),(.120,-.185),(.155,-.215),(.190,-.195),(.212,-.14),(.206,-.06),(.192,.03),(.184,.085),(.160,.112)]
            s=prism('z',ou[::-1],[(.0,.006),(.005,.0),(.024,.0),(.030,.006)],'sole',0)
            def W(v):
                z,y=v[2]/SCALE,v[1]/SCALE; t=float(ss(-y,.085,.14))*float(ss(-z,-.12,-.07)); l=float(ss(z,.075,.17))*(1-t); return {k:a for k,a in(('ToeBase.L',t),('Leg.L',l),('Foot.L',1-t-l)) if a>1e-3}
            n=len(PIECES)
            for i in range(-4,0):
                q=PIECES[i]; q['w']=[({swap(k):a for k,a in W(v).items()} if q['rev'] else W(v)) for v in q['v']]
            n=len(PIECES)   # toe cap, ankle joint cover, two buckled straps and the cuff
            shell(lambda u,v:V(.157,-.125,.032)+V(.056*math.sin((u-.5)*3.0)*(1-.18*v),-(.088*math.cos((u-.5)*2.9))*math.cos(v*1.25)-.004,.058*math.sin(v*1.25)+.004),10,4,.006,'leather'); since(n,{'ToeBase.L':1.}); n=len(PIECES)
            for z,r in((.325,.0745),(.245,.0705),(.185,.067)):
                c=V(.1345+(.35-z)*.02,.008+(.35-z)*.048,z); lathe(c,(0,0,1),[(-.015,r-.004),(-.013,r+.004),(.013,r+.0045),(.015,r-.003)],'web',18,cap0=False,cap1=False,sharp=40); a=math.radians(20); 
                with use(frame(c+V(math.cos(a)*(r+.004),-math.sin(a)*(r+.004),0),(math.cos(a),-math.sin(a),0))): prism('z',cpoly(.034,.038,.005),[-.004,.005,(.007,.003)],'gun',0); box((0,0,.008),(.010,.030,.004),'dark',0)
            lathe((.1345,.008,.345),(0,0,1),[(-.02,.073),(-.018,.079),(.0,.081),(.006,.078),(.004,.071)],'leather',18,cap0=False,cap1=False,sharp=40)
            since(n,{'Leg.L':1.}); n=len(PIECES)
            lathe((.190,.018,.108),(1,-.05,.1),[(0,.030),(.008,.030),(.012,.024),(.012,.012)],'gun',14,sharp=35); since(n,{'Foot.L':.5,'Leg.L':.5}); n=len(PIECES)
            shell(lambda u,v:V(.149,-.035-.075*v,.100-.006*v-.02*v*v)+V(.036*math.sin((u-.5)*2.4),-.0,.018*math.cos((u-.5)*2.4)+.004),6,4,.006,'paint'); since(n,{'Foot.L':1.})
def gloves():
    with module('Body','body','Hand.L'), use(K):
        X.atlas='B'
        with use(mirror=True):
            with use(GS):
                b=BS; e=lambda w,t,l,x=0,y=0,N=14:[(x+w*math.copysign(abs(math.cos(a))**.75,math.cos(a)),b*(y+t*math.copysign(abs(math.sin(a))**.75,math.sin(a))),l) for a in np.arange(N)*2*math.pi/N]
                n=len(PIECES); loft([e(.034,.030,-.045),e(.032,.027,-.012),e(.036,.022,.02),e(.043,.021,.055),e(.044,.019,.085),e(.041,.015,.102)],'leather',sharp=70); 
                lathe((0,0,-.052),(0,0,1),[(0,.044),(.004,.050),(.034,.046),(.038,.040)],'leather',16,cap0=False,cap1=False,sharp=40)
                box((0,b*.0195,.058),(.066,.010,.050),'web',.004); [box((t,b*.0195,l0-.004),(.0165,.011,.020),'leather',.003) for _,t,_,l0 in FI]; since(n,{'Hand.L':1.})
                for name,t,_,l0 in FI:
                    P=[V(a,y*b,c) for a,y,c in fpts(t,l0-.008)]; g='HandIndex' if name=='Index' else 'HandMiddle'; r=.0112 if name!='Pinky' else .0100
                    p=tube([P[0],P[0]*.5+P[1]*.5,P[1]*.93+P[0]*.07,P[1]*.93+P[2]*.07,P[2],P[2]*.4+P[3]*.6,P[3]],[r,r*1.08,r*1.05,r*1.05,r,r*.95,r*.72] if False else r,'leather',7); J1=hp(*fpts(t,l0-.008)[0]); J2=hp(*fpts(t,l0-.008)[1])
                    for q in PIECES[-2:]:
                        d=nrm(J2-J1); W=[]
                        for v in q['v']:
                            v=v/SCALE*(V(-1,1,1) if q['rev'] else 1); s=(v-J1)@d; L=np.linalg.norm(J2-J1); a=float(ss(s,-.004,.008)); c=float(ss(s,L-.006,L+.006)); S_='.R' if q['rev'] else '.L'; W.append({k+S_:x for k,x in(('Hand',1-a),(g+'1',a*(1-c)),(g+'2',a*c)) if x>1e-3})
                        q['w']=W
                T=[V(a,y*b,c) for a,y,c in TH]; n=len(PIECES); tube([T[0]-V(.012,0,.012),T[0]*.5+T[1]*.5,T[1]],.0145,'leather',7); since(n,{'HandThumb1.L':1.}); n=len(PIECES); tube([T[0]*.1+T[1]*.9,T[1]*.4+T[2]*.6,T[2]],.0125,'leather',7); since(n,{'HandThumb2.L':1.})
# ================= armour
def chest():
    with module('Armor_Chest','armor_chest','Spine2',True), use(K):
        X.atlas='A'
        def side(v,lo,hi): return lo+(hi-lo)*v**2.2
        def front(u,v):
            k=u*2-1; z=1.165+(1.488-1.165)*v; th=k*side(v,86,52); z+= (-.020*(1-(abs(k))**2)*v**3) -.018*(1-v)**2*(1-abs(k))*1.5; p=tor(th,z,.022+.010*math.exp(-((z-1.37)/.07)**2)); return p
        shell(front,20,10,.012,'paint',.0065); 
        def back(u,v):
            k=u*2-1; z=1.165+(1.498-1.165)*v; th=180+k*side(v,84,52); z+=-.02*(1-abs(k)**2)*v**3; return tor(th,z,.022+.008*math.exp(-((z-1.39)/.07)**2))
        shell(back,18,9,.012,'paint',.0065)
        # raised plates
        shell(lambda u,v:front(.5+(u-.5)*(.36+.16*v),.46+.36*v)+V(0,-.007,0),8,4,.010,'paint'); shell(lambda u,v:back(.5+(u-.5)*(.42+.10*v),.48+.34*v)+V(0,.007,0),8,4,.010,'paint',.004)
        for u,v in((.06,.05),(.94,.05),(.5,.03),(.10,.52),(.90,.52),(.30,.95),(.70,.95),(.25,.05),(.75,.05)): p=front(u,v*.9+.05); n=nrm(p*V(1,1,0)); bolt(p-n*.001,n,.0075)
        for u,v in((.06,.05),(.94,.05),(.10,.52),(.90,.52)): p=back(u,v*.9+.05); n=nrm(p*V(1,1,0)); bolt(p-n*.001,n,.0075)
        for s in(-1,1):
            p=front(.5+s*.17,.76); n=nrm(V(s*.25,-1,.10)); 
            with use(frame(p+n*.004,n)): prism('z',cpoly(.034,.034,.006),[-.006,.006],'gun',0); box((0,0,.007),(.018,.018,.004),'dark',0)
        mark('groove',[front(.5,v) for v in np.linspace(.04,.40,5)],(0,-1,0),.004); mark('groove',[front(.5,v) for v in np.linspace(.86,.97,3)],(0,-1,0),.004); mark('groove',[front(u,.40) for u in np.linspace(.2,.8,9)],(0,-1,0),.004)
        decal('unit',(.075,-.20,1.30),(.3,-1,0),.05,depth=.1,grid=2)
        # side straps with buckles
        for z in(1.215,1.285):
            for s in(0,180): 
                an=np.linspace(70,112,6) if s==0 else np.linspace(248,290,6); L=[]
                for a in an: d=V(0,0,.016); L.append([tor(a,z,.012)-d,tor(a,z,.022)-d,tor(a,z,.022)+d,tor(a,z,.012)+d])
                loft(L,'web',bevel=0)
            for a in(91,269): 
                F=frame(tor(a,z,.021),(1 if a<180 else -1,0,0))
                with use(F): prism('z',cpoly(.040,.042,.005),[-.003,.006,(.008,.003)],'gun',0); box((0,0,.009),(.012,.034,.004),'dark',0)
        # collar
        def col(u,v):
            a=math.radians(-158+316*u); r=.128-.018*v; c=math.cos(a); return V(r*1.02*math.sin(a),.008-r*1.02*c,1.486+.030*(1-c)*.5+(.056+.024*(1-c)*.5)*v)
        shell(col,22,3,.009,'paint',.005); [bolt(col(u,.45)*V(1.0,1,1),nrm(col(u,.45)-V(0,.008,col(u,.45)[2])),.007) for u in(.18,.34,.66,.82)]
        for s in(-1,1):
            p=col(.5+s*.20,.5); n=nrm(p-V(0,.008,p[2])); 
            with use(frame(p,n)): prism('z',cpoly(.030,.040,.005),[-.004,.007],'gun',0); cyl((0,0,.005),(0,0,.011),.008,'dark',10,0)
        # shoulder straps
        with use(mirror=True):
            pts=[front(.775,.74)+V(0,-.006,0),front(.79,.93)+V(0,-.008,.004),V(.122,-.085,1.520),V(.118,.0,1.540),V(.118,.085,1.528),back(.245,.93)+V(0,.008,0),back(.25,.80)+V(0,.007,0)]
            def strap(P,w,t,m):
                P=[V(p) for p in P]; L=[]; x=V(1,0,-.28); x=nrm(x)*w/2
                for i,p in enumerate(P): d=nrm(P[min(i+1,len(P)-1)]-P[max(i-1,0)]); n=nrm(np.cross(d,x)); n=n if n@(p-V(.11,0,1.42))>0 else -n; L.append([p-x-n*.002,p+x-n*.002,p+x+n*t,p-x+n*t])
                loft(L,m,bevel=0)
            strap(pts,.046,.008,'web'); strap(pts[2:5],.062,.016,'web')
            for p,n in((front(.775,.80),V(.35,-1,.15)),(back(.245,.84),V(.35,1,.15))):
                with use(frame(p+nrm(n)*.010,nrm(n))): prism('z',cpoly(.056,.040,.006),[-.004,.004,(.006,.003)],'gun',0); box((0,.006,.007),(.040,.010,.006),'dark',0); box((0,-.010,.007),(.040,.007,.006),'dark',0)
D1=nrm(EL-SH); N1=nrm(V(.72,0,.70)-D1*(V(.72,0,.70)@D1)); S1=V(0,-1,0)-D1*(V(0,-1,0)@D1); S1=nrm(S1)
def arm_pt(s,ph,r,ry=1.,o=SH,d=None,n=None): d=D1 if d is None else d; n=N1 if n is None else n; t=nrm(np.cross(n,d)); t=t if t[1]<0 else -t; a=math.radians(ph); return o+d*s+n*r*math.cos(a)+t*r*ry*math.sin(a)
def shoulders():
    with module('Armor_Shoulders','armor_shoulders','Arm.L',True), use(K), use(mirror=True):
        X.atlas='A'; n=len(PIECES)
        def pa(u,v):
            ph=(u-.5)*2*(92+18*v-20*v**4); s=-.078+.215*v+.022*math.cos((u-.5)*math.pi)*v**2; r=.064+.060*math.sin(min(1,v*1.9)*math.pi/2)+.006*v; return arm_pt(s,ph,r,1.12)
        shell(pa,16,10,.011,'paint',.0065); shell(lambda u,v:pa(.28+.44*u,.28+.36*v)+N1*.006,6,4,.008,'paint',.0035)
        for u,v in((.10,.90),(.90,.90),(.5,.95),(.10,.45),(.90,.45)): p=pa(u,v); q=SH+D1*((p-SH)@D1); bolt(p-nrm(p-q)*.001,nrm(p-q),.0085)
        since(n,{'Arm.L':.62,'Shoulder.L':.38}); n=len(PIECES)
        pb=lambda u,v:arm_pt(.118+.100*v+.016*math.cos((u-.5)*math.pi)*v,(u-.5)*2*(80-14*v),.100-.010*v,1.06); shell(pb,10,4,.008,'paint',.0045); since(n,{'Arm.L':1.}); n=len(PIECES)
        shell(lambda u,v:arm_pt(.175+.022*v,360*u,.078,1.),14,1,.006,'web'); since(n,{'Arm.L':1.})
D2=nrm(WR-EL); N2=nrm(V(.72,.10,.70)-D2*(V(.72,.10,.70)@D2))
def forearms():
    with module('Armor_Arms','armor_arms','ForeArm.L',True), use(K), use(mirror=True):
        X.atlas='A'; n=len(PIECES); f=lambda s,ph,r,ry=1.:arm_pt(s,ph,r,ry,EL,D2,N2)
        shell(lambda u,v:f(.070+.155*v,-160+320*u,.069-.012*v,1.02),16,4,.008,'paint',.005); shell(lambda u,v:f(.083+.125*v,-58+116*u,.078-.012*v,1.),8,3,.010,'paint',.004)
        for ph in(-46,46):
            for s in(.095,.195): r=.079-.012*(s-.083)/.125; p=f(s,ph,r); bolt(p-nrm(p-EL-D2*s)*.001,nrm(p-EL-D2*s),.0065)
        for s in(.095,.19): shell(lambda u,v:f(s-.010+.020*v,135+90*u,.070-.012*(s-.07)/.155,1.04),6,1,.006,'web')
        # elbow cap, points backwards
        nb=nrm(V(.35,.95,.25)-D2*(V(.35,.95,.25)@D2)); g=lambda u,v:arm_pt(-.068+.120*v,(u-.5)*2*(66*math.sin(math.pi*(.18+.64*v))+8),.052+.030*math.sin(math.pi*v)**.7*(1-.25*abs(2*u-1)),1.,EL,D2,nb)
        shell(g,8,6,.008,'paint',.005); bolt(g(.5,.5)-nb*.002,nb,.009); shell(lambda u,v:arm_pt(-.012+.022*v,360*u,.0685,1.,EL,D2,nb),12,1,.005,'web')
        since(n,{'ForeArm.L':1.}); 
def legs():
    with module('Armor_Knees','armor_knees','Leg.L',True), use(K), use(mirror=True):
        X.atlas='A'; n=len(PIECES); c=KN
        g=lambda u,v:V(c[0]+.004,c[1],c[2])+V((.083+.008*math.sin(math.pi*v))*math.sin((u-.5)*2*math.radians(58*math.sin(math.pi*(.20+.60*v))+14)),-(.083+.034*math.sin(math.pi*v)**.8)*math.cos((u-.5)*2*math.radians(50)),.095-.19*v)
        shell(g,10,8,.010,'paint',.0065); shell(lambda u,v:g(.25+.5*u,.27+.44*v)+V(0,-.007,0),6,4,.008,'paint',.0035); bolt(g(.5,.5)+V(0,-.007,0),(0,-1,0),.008); [bolt(g(u,v),nrm((g(u,v)-c)*V(1,1,0)),.0065) for u,v in((.12,.5),(.88,.5))]
        since(n,{'UpLeg.L':.5,'Leg.L':.5}); n=len(PIECES); lathe((.126,-.014,.585),(0,0,1),[(-.013,.080),(-.011,.088),(.011,.089),(.013,.081)],'web',18,cap0=False,cap1=False,sharp=40); since(n,{'UpLeg.L':.85,'Leg.L':.15}); n=len(PIECES); lathe((.129,-.010,.462),(0,0,1),[(-.013,.078),(-.011,.085),(.011,.086),(.013,.079)],'web',18,cap0=False,cap1=False,sharp=40); since(n,{'Leg.L':.85,'UpLeg.L':.15})
    with module('Armor_Shins','armor_shins','Leg.L',True), use(K), use(mirror=True):
        X.atlas='A'; n=len(PIECES); ax=lambda z:KN+(AN-KN)*((KN[2]-z)/(KN[2]-AN[2]))
        def g(u,v):
            z=.425-.285*v-.018*math.cos((u-.5)*math.pi)*(1-v)*-1.6; a=math.radians((u-.5)*2*(112-16*v)); r=.089-.006*v+.008*math.exp(-((v-.35)/.3)**2); q=ax(z); return V(q[0]+r*math.sin(a),q[1]-.004-r*(1.05+.10*max(0,math.cos(a))**4)*math.cos(a),z)
        shell(g,14,7,.010,'paint',.006); shell(lambda u,v:g(.30+.40*u,.12+.60*v)+V(0,-.008,0),6,4,.010,'paint',.004)
        for z in(.36,.25): q=ax(z); lathe(q+V(0,0,0),(0,0,1),[(-.012,.088),(-.010,.0915),(.010,.0915),(.012,.088)],'web',18,cap0=False,cap1=False,sharp=40)
        for z in(.36,.25):
            q=ax(z)
            with use(frame(q+V(.100,-.004,0),(1,0,0))): prism('z',cpoly(.036,.036,.005),[-.006,.005,(.007,.003)],'gun',0); box((0,0,.008),(.010,.028,.004),'dark',0)
        for u,v in((.08,.10),(.92,.10),(.10,.9),(.90,.9)): p=g(u,v); q=ax(p[2]); bolt(p-nrm(p-q)*.001,nrm((p-q)*V(1,1,0)),.007)
        since(n,{'Leg.L':1.})
def pouch(F,w,h,d,mat='web',flap=.45):
    with use(F):
        loft([cz(w*.94,h*.94,.01,-.004),cz(w,h,.012,.006),cz(w,h,.012,d-.008),cz(w*.90,h*.90,.010,d)],mat,bevel=0,sharp=60); q=cpoly(w*1.05,h*flap,.008); q=[(a,b+h*(.5-flap/2)+.004) for a,b in q]; prism('z',q,[.004,d+.005,(d+.009,.005)],mat,0); box((0,h*(.5-flap)+.004,d+.008),(w*.22,h*.20,.006),mat,0); box((0,h*(.5-flap)-.002,d+.011),(w*.16,.010,.006),'gun',0)
def cz(w,h,c,z): return np.c_[cpoly(w,h,c),np.full(8,z)]
def belt():
    with module('Belt','belt','Hips',True), use(K):
        X.atlas='A'; n=len(PIECES); band(1.035,.006,.054,.012,'web',30)
        with use(tang(0,1.035,.016)): prism('z',cpoly(.070,.058,.010),[-.004,.008,(.011,.004)],'gun',0); prism('z',cpoly(.040,.030,.005),[.010,.014],'dark',0)
        for a,w,h,d in((32,.056,.090,.040),(58,.060,.100,.046),(-32,.056,.090,.040),(-58,.060,.100,.046),(112,.068,.108,.048),(-112,.068,.108,.048),(148,.072,.112,.050),(-148,.072,.112,.050)): pouch(tang(a,1.018,.014),w,h,d)
        box((0,.158,1.03),(.07,.03,.07),'web',.006); since(n,{'Hips':.8,'Spine':.2})
    with module('Thigh_Bags','bags','UpLeg.L',True), use(K):
        X.atlas='A'
        for s in(1,-1):
            n=len(PIECES); S=Sc(s,1,1); z=.755; c=V(.117,-.008,z)
            with use(S): 
                for zz in(z+.055,z-.055): lathe((.117,-.008,zz),(0,0,1),[(-.014,.098-(z+.1-zz)*.05),(-.012,.106-(z+.1-zz)*.05),(.012,.107-(z+.1-zz)*.05),(.014,.099-(z+.1-zz)*.05)],'web',20,cap0=False,cap1=False,sharp=40)
                if s>0: pouch(frame((.216,.012,z),nrm((1,.08,.03))),.135,.185,.052,'web',.42)
                else: pouch(frame((.216,-.030,z+.01),nrm((1,-.25,.03))),.072,.150,.044); pouch(frame((.214,.050,z+.01),nrm((1,.30,.03))),.072,.150,.044)
                loft([[(.190,-.018,1.02),(.190,.022,1.02),(.198,.022,1.02),(.198,-.018,1.02)],[(.214,-.018,z+.09),(.214,.022,z+.09),(.222,.022,z+.09),(.222,-.018,z+.09)]],'web',bevel=0)
            since(n,{'UpLeg.L' if s>0 else 'UpLeg.R':1.})
            q=PIECES[-1]; q['w']=[({'Hips':1.} if v[2]/SCALE>.95 else {'UpLeg.L' if s>0 else 'UpLeg.R':1.}) for v in q['v']]
# ================= helmets; h = place relative to the middle of the head
HC=V(0,-.006,1.738)
def el(th,z,a=.146,b=.168,c=.158,e=2.15):
    """on the dome: th 0 = front, z = height above the middle"""
    k=(1-min(1,max(0,z)/c)**2.15)**(1/2.15) if z>0 else 1; t=math.radians(th); g=lambda q:math.copysign(abs(q)**(2/e),q); return HC+V(a*k*g(math.sin(t)),-b*k*g(math.cos(t)),z)
def ear(r,x,z=-.022,y=.012):
    with use(mirror=True):
        o=HC+V(x,y,z); k=r/.052; lathe(o,(1,0,0),[(-.03,.056*k),(.004,.056*k),(.008,.050*k),(.014,.050*k),(.018,.046*k),(.018,.039*k),(.014,.037*k),(.016,.034*k),(.024,.032*k),(.027,.026*k),(.027,.012*k)],'gun',24,sharp=32); ring(o+V(.0235,0,0),(1,0,0),.022*k,3,.0055); [box(o+V(.026,-.012,d),(.006,.020,.0035),'dark',0) for d in(-.007,0,.007)]
def snout(y0,sc=1.,vents=1):
    """breathing mask in the middle"""
    R=lambda y,w,wt,zt,zb,dz=0:[HC+V(x*sc,y,z*sc+dz) for x,z in((wt*.55,zt),(wt,zt-.014),(w,(zt+zb)/2-.008),(w*.80,zb+.010),(w*.5,zb),(-w*.5,zb),(-w*.80,zb+.010),(-w,(zt+zb)/2-.008),(-wt,zt-.014),(-wt*.55,zt))]
    loft([R(y0+.055,.070,.060,-.048,-.150),R(y0+.018,.064,.052,-.050,-.150),R(y0+.002,.050,.038,-.062,-.146),R(y0-.012,.036,.026,-.074,-.142)],'paint',bevel=.004); f=HC+V(0,y0-.012,-.108)
    with use(frame(f,(0,-1,0))): 
        prism('z',[(-.020,-.026),(.020,-.026),(.026,-.004),(-.026,-.004)],[-.004,.004],'gun',0); prism('z',[(-.016,-.023),(.016,-.023),(.021,-.007),(-.021,-.007)],[.0,.0055],'mesh',0); prism('z',[(-.026,.000),(.026,.000),(.018,.022),(-.018,.022)],[-.004,.004],'gun',0); prism('z',[(-.021,.003),(.021,.003),(.014,.019),(-.014,.019)],[.0,.0055],'mesh',0)
    with use(mirror=True):
        n=nrm((.62,-.75,.22)); c=HC+V(.041,y0+.001,-.082)
        for i in range(3): box(c+V(.003*i,.002*i,-.010*i)+n*.002,(.018,.018,.0035),'dark',0)
        lathe(HC+V(.055,y0+.008,-.120),(.75,-.65,-.05),[(-.01,.012),(.006,.012),(.008,.009),(.008,.004)],'gun',10,sharp=35)
def visor(a,b,z0,z1,sp,mat='glow_visor'):
    """glowing pane with a dark frame"""
    def g(u,v):
        k=u*2-1; lo=z0+.020*abs(k)**2.2-.000+(-.006 if abs(k)<.18 else 0)*0+.014*math.exp(-(k/.16)**2); hi=z1-.006*abs(k)**4; z=lo+(hi-lo)*v; t=math.radians(k*sp); return HC+V(a*math.sin(t),-b*math.cos(t)*(1+.03*math.sin(v*3.1)),z)
    shell(g,18,4,0,mat,uv=True,sides=False,tag='soft'); E=[g(u,0) for u in np.linspace(0,1,15)]+[g(1,.5)]+[g(u,1) for u in np.linspace(1,0,15)]+[g(0,.5)]; c=HC; tube([p+nrm((p-c)*V(1,1,0))*.0 for p in E],.0065,'dark',6,closed=True)
def helmet_a():
    with module('Helmet_Trooper','helmet','Head',True), use(K):
        X.atlas='C'; ze=lambda th:.016-.118*ss(abs(th),62,84)+.018*ss(abs(th),120,180)
        def dome(u,v):
            th=-180+360*u; z=ze(th); a=v*math.pi/2; zt=.158*math.sin(a) if v>0 else 0; h=z+(.158-z)*math.sin(a) if z>0 else (z+(0-z)*min(1,v/.3) if v<.3 else .158*math.sin((v-.3)/.7*math.pi/2)); return el(th,min(h,.1579))
        us=sorted(set([0,1]+[.5+s*t/360 for s in(-1,1) for t in(0,14,28,42,54,62,67,72,78,84,96,110,126,144,162,180)]))
        shell(dome,0,12,.010,'paint',us=us,sharp=60,tag=None)
        ed=[dome(.5+t/360,0) for t in(-84,-78,-72,-67,-62,-50,-36,-20,0,20,36,50,62,67,72,78,84)]; tube(ed,.0085,'paint',6)
        # flared neck guard
        def fl(u,v):
            k=u*2-1; q=abs(k); th=180+k*122; ou=(.004+.056*math.sin(v*1.35)**1.5)*(1-.62*q**4); z0=-.046-.075*q**4; z1=-.098-.040*q**2+.012*q**6; z=z0+(z1-z0)*v; p=el(th,0); d=nrm((p-HC)*V(1,1,0)); return HC+V(0,0,z)+(p-HC)+d*(ou-.002)+V(0,-.030*q**5*v,0)
        shell(fl,26,5,.008,'paint',.0055)
        for t in(-50,-18,18,50): p=el(t,.036); n=nrm((p-HC)*V(1,1,.3)); bolt(p-n*.001,n,.0065)
        for t in(100,140,-100,-140): p=el(t,.02); n=nrm((p-HC)*V(1,1,.2)); bolt(p-n*.001,n,.0065)
        for s in(-1,1): mark('groove',[el(s*t,z) for t,z in((66,.030),(64,.06),(60,.09),(50,.120),(0.1,.150))],(s*.6,-.5,.6),.0035)
        ear(.060,.140); visor(.128,.152,-.062,.012,64); snout(-.158)
        # cheek frame between visor and mask
        for s in(-1,1): shell(lambda u,v:HC+V(s*(.131+.002*v)*math.sin(math.radians(30+46*u)),-(.155-.004*v)*math.cos(math.radians(30+46*u)),-.055+.020*u-.055*v-.012*u*v),7,3,.008,'paint',out=HC)
    with module('Mask_Filters','mask','Head',True,needs=['Helmet_Trooper']), use(K), use(mirror=True):
        X.atlas='C'; c=HC+V(.082,-.118,-.112); d=nrm((.62,-.75,-.10)); lathe(c,d,[(-.030,.018),(-.022,.027),(.012,.028),(.016,.025),(.020,.025),(.022,.021),(.018,.019)],'gun',16,sharp=35); disc_=lathe(c+d*.017,d,[(-.004,.020),(.0015,.0195)],'mesh',14,sharp=35)
        a=HC+V(.082,-.128,-.088); b=HC+V(.128,-.060,-.050); k=nrm(b-a); tube([c+V(0,0,.015),a,b,HC+V(.145,-.020,-.035)],.0078,'dark',7,.02); helix(a+k*.006,a+k*.036,.0095,.002,5,'gun',4,8); box(a+k*.052,(.018,.026,.020),'gun',.003); lathe(HC+V(.066,-.150,-.128),(.5,-.8,-.1),[(-.01,.011),(.010,.011),(.012,.007)],'gun',10,sharp=35)
    with module('Mask_Plates','mask','Head',needs=['Helmet_Trooper']), use(K):
        X.atlas='C'
        for s in(-1,1):
            g=lambda u,v:HC+V(s*(.139-.004*v)*math.sin(math.radians(32+50*u)),-(.165-.006*v)*math.cos(math.radians(32+50*u)),-.062+.020*u-.058*v-.010*u); shell(g,7,3,.012,'paint',.004,out=HC); 
            for u,v in((.1,.25),(.9,.2),(.9,.8)): p=g(u,v); bolt(p,nrm((p-HC)*V(1,1,0)),.006)
            c=HC+V(s*.080,-.140,-.108); d=nrm((s*.62,-.75,-.05)); lathe(c,d,[(-.02,.026),(.006,.026),(.010,.022),(.010,.017)],'gun',14,sharp=35); 
            with use(frame(c+d*.010,d)): prism('z',cpoly(.022,.020,.004),[-.003,.004],'mesh',0)
            box(HC+V(s*.126,-.085,-.085),(.020,.060,.022),'paint',.005)
    with module('Helmet_Antenna','helmet_antenna','Head',needs=['Helmet_Trooper','Helmet_Pilot']), use(K):
        X.atlas='C'; o=HC+V(.172,.030,.0); box(o,(.018,.026,.052),'dark',.004); lathe(o+V(0,0,.024),(0,0,1),[(0,.0075),(.018,.0075),(.020,.0045),(.030,.0045),(.032,.003),(.100,.0025),(.102,.0042),(.122,.0042),(.124,.002)],'dark',8,sharp=35); tube([o+V(0,0,-.026),o+V(-.004,-.006,-.050),o+V(-.022,-.02,-.056)],.003,'rubber',5,.01)
    with module('Helmet_Lamp','helmet_lamp','Head',needs=['Helmet_Trooper','Helmet_Pilot']), use(K):
        X.atlas='C'; o=HC+V(-.158,-.055,.030); box(o+V(.008,.01,0),(.022,.05,.022),'dark',.004); lathe(o+V(0,.02,.0),(0,-1,0),[(0,.013),(.045,.014),(.05,.017),(.064,.017),(.064,.013),(.058,.012)],'gun',14,sharp=35); glowdisc(o+V(0,-.039,0),(0,-1,0),.012,'glow_lamp',12,.003)
def helmet_b():
    with module('Helmet_Pilot','helmet','Head'), use(K):
        X.atlas='C'; ze=lambda th:.030-.160*ss(abs(th),58,80)+.030*ss(abs(th),110,180)
        def dome(u,v):
            th=-180+360*u; z=ze(th); h=z+(.158-z)*math.sin(v*math.pi/2) if z>0 else (z+(0-z)*min(1,v/.34) if v<.34 else .158*math.sin((v-.34)/.66*math.pi/2)); p=el(th,min(h,.1579),.140,.166); return p-nrm((p-HC)*V(1,1,0))*(.016*ss(-h,.05,.14)) if h<0 else p
        us=sorted(set([0,1]+[.5+s*t/360 for s in(-1,1) for t in(0,14,28,42,52,58,63,69,75,80,94,110,126,144,162,180)])); shell(dome,0,13,.010,'paint',us=us,sharp=60)
        tube([dome(.5+t/360,0) for t in(-80,-75,-69,-63,-58,-44,-28,-14,0,14,28,44,58,63,69,75,80)],.008,'paint',6); tube([dome(.5+t/360,0) for t in(80,94,110,126,144,162,180,198,216,234,250,266,280)],.007,'dark',6)
        # ridge from the forehead to the neck, brow plate and side lines
        def rd(u,v): a=math.radians(8+150*v); k=(u-.5)*2; return HC+V(k*(.030-.006*v),-.1745*math.cos(a)*1.0,.1655*abs(math.sin(a))**.93-.004*k*k)
        shell(rd,4,14,.010,'paint',.0035)
        shell(lambda u,v:el((u-.5)*2*13,.032+.036*v,.150,.1765),4,2,.010,'accent2',.003)
        for s in(-1,1): mark('groove',[el(s*t,z,.140,.166) for t,z in((40,.045),(44,.08),(60,.105),(90,.115),(130,.105),(160,.07))],(s*.7,-.1,.7),.0035); mark('groove',[el(s*t,z,.140,.166) for t,z in((56,.040),(90,.046),(130,.040),(170,.020))],(s,.0,.2),.0035)
        for t in(-36,36,-110,110,150,-150): p=el(t,.05,.140,.166); n=nrm((p-HC)*V(1,1,.35)); bolt(p-n*.001,n,.0065)
        ear(.062,.134,-.030,.004); visor(.126,.150,-.058,.026,62); snout(-.154,.96)
        for s in(-1,1):
            g=lambda u,v:HC+V(s*(.132-.006*v)*math.sin(math.radians(28+56*u)),-(.157-.008*v)*math.cos(math.radians(28+56*u)),-.056+.018*u-.072*v-.004*u); shell(g,8,3,.008,'paint',.004,out=HC)
            a=HC+V(s*.070,-.150,-.118); b=HC+V(s*.132,-.055,-.068); k=nrm(b-a); tube([a-k*.0,b,HC+V(s*.140,-.010,-.045)],.0125,'dark',8,.02); helix(a+k*.02,b-k*.02,.0135,.0028,9,'gun',4,10); lathe(a,-k,[(-.022,.017),(.008,.017),(.012,.013),(.012,.008)],'gun',14,sharp=35)
material('accent2','paint',color=(.42,.215,.07))
# ================= load on the back
def backpack():
    Y0=.172
    def soft(y,w,zb,zt,n=20,e=4.,x=0): a=np.arange(n)*2*math.pi/n+math.pi/n; g=lambda q:np.sign(q)*np.abs(q)**(2/e); return np.c_[x+w*g(np.cos(a)),np.full(n,y),(zb+zt)/2+(zt-zb)/2*g(np.sin(a))]
    with module('Backpack','back','Spine2'), use(K):
        X.atlas='C'; loft([soft(Y0,.135,1.13,1.50),soft(Y0+.02,.155,1.11,1.52),soft(Y0+.09,.160,1.10,1.525),soft(Y0+.16,.152,1.11,1.50),soft(Y0+.19,.130,1.135,1.465)],'pack',sharp=70)
        pouch(frame((0,Y0+.185,1.27),(0,1,0)),.17,.20,.055,'pack',.40); pouch(frame((.160,Y0+.085,1.27),(1,0,0)),.12,.22,.045,'pack',.35); pouch(frame((-.160,Y0+.085,1.27),(-1,0,0)),.12,.22,.045,'pack',.35)
        c=V(0,Y0+.075,1.575); loft([[c+V(x,r*math.cos(a),r*math.sin(a)) for a in np.arange(18)*math.pi/9] for x,r in((-.185,.066),(-.178,.074),(-.10,.077),(0,.075),(.10,.077),(.178,.074),(.185,.066))],'pack',sharp=50,bevel=0)
        for s in(-1,1): lathe(c+V(s*.184,0,0),(s,0,0),[(0,.058),(.008,.056),(.012,.046),(.006,.042),(.006,.030),(.012,.026),(.012,.01)],'gun',18,sharp=35)
        for x in(-.085,.085):
            lathe(c+V(x,0,0),(1,0,0),[(-.014,.076),(-.012,.082),(.012,.082),(.014,.076)],'web',18,cap0=False,cap1=False,sharp=40); loft([[(x-.013,y,z),(x+.013,y,z),(x+.013,y+dy,z+dz),(x-.013,y+dy,z+dz)] for y,z,dy,dz in((Y0+.150,1.535,.006,.004),(Y0+.172,1.49,.007,.003),(Y0+.190,1.44,.008,.001),(Y0+.192,1.39,.008,0))],'web',bevel=0)
            with use(frame((x,Y0+.200,1.435),(0,1,0))): prism('z',cpoly(.040,.034,.005),[-.003,.005],'gun',0); box((0,0,.006),(.028,.008,.004),'dark',0)
        # steel bottle below
        b=V(0,Y0+.10,1.07); lathe(b-V(.15,0,0),(1,0,0),[(0,.030),(.006,.046),(.02,.054),(.06,.056),(.24,.056),(.28,.054),(.294,.046),(.30,.030)],'gun',18,sharp=32); [lathe(b+V(x,0,0),(1,0,0),[(-.012,.057),(-.010,.062),(.010,.062),(.012,.057)],'web',16,cap0=False,cap1=False,sharp=40) for x in(-.08,.08)]; [lathe(b+V(s*.15,0,0),(s,0,0),[(-.004,.032),(.006,.032),(.008,.026),(.008,.01)],'dark',14,sharp=35) for s in(-1,1)]
    with module('Pack_Radio','back_radio','Spine2',needs=['Backpack']), use(K):
        X.atlas='C'; o=V(-.205,Y0+.135,1.20); lathe(o,(0,0,1),[(0,.030),(.006,.036),(.05,.036),(.052,.033),(.20,.033),(.202,.036),(.225,.036),(.235,.026),(.25,.018),(.262,.018)],'gun',16,sharp=32); [lathe(o+V(0,0,z),(0,0,1),[(-.012,.036),(-.010,.040),(.010,.040),(.012,.036)],'web',14,cap0=False,cap1=False,sharp=40) for z in(.085,.165)]; lathe(o+V(0,0,.26),(.02,.06,1),[(0,.010),(.03,.009),(.032,.006),(.075,.0055),(.077,.0035),(.34,.0025),(.342,.005),(.375,.005),(.378,.002)],'dark',8,sharp=35)
def device():
    with module('Device','hand','Hand.L'), use(K), use(H):
        X.atlas='C'; b=BS; c=V(.012,b*-.046,.085)
        with use(frame(c,V(0,-b,0),(1,0,0))): prism('z',cpoly(.098,.150,.010),[-.010,.010,(.014,.004)],'dark',.002); piece([(-.034,-.030,.0147),(.034,-.030,.0147),(.034,.050,.0147),(-.034,.050,.0147)],[(0,1,2,3)],'glow_screen',orient=False); box((0,-.052,.014),(.050,.022,.004),'gun',0); [cyl((x,.0745,0),(x,.082,0),.005,'gun',8,0) for x in(-.03,-.015)]
text_mark('unit',['K9-RC'],(.70,.33,.10),90,stencil=True)
for f in(clothes,boots,gloves,chest,shoulders,forearms,legs,belt,helmet_a,helmet_b,backpack,device): f()
version('Zones',**{m:dict(color=c) for m,c in(('paint',(1.,0,0)),('cloth',(0,1.,0)),('pack',(0,1.,0)),('web',(0,0,1.)),('leather',(0,0,1.)))}); version('Black',**{m:dict(color=(0.,0,0)) for m in('paint','cloth','pack','web','leather')})
def idle(t): w=2*math.pi*t; return {'Spine2':about(B['Spine2'][1],R('x',1.2*math.sin(w))),'Head':about(B['Spine2'][1],R('x',1.2*math.sin(w)))@about(B['Head'][1],R('z',5*math.sin(w+.6)))}
finish('Soldier',{'Idle':(idle,90)},size=2.1)
