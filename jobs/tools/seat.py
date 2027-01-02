"""Puts the soldier on the hovercycle: hips on the seat, hands round the grips, feet on the rests. glTF space: Y up, +Z forwards, +X its left."""
import numpy as np,math
V=lambda *a:np.array(a if len(a)>1 else a[0],float)
nrm=lambda v:np.asarray(v,float)/np.linalg.norm(v)
def T(v): m=np.eye(4); m[:3,3]=v; return m
def rot(ax,deg):
    x,y,z=nrm(ax); a=math.radians(deg); c,s=math.cos(a),math.sin(a); k=1-c; m=np.eye(4); m[:3,:3]=[[x*x*k+c,x*y*k-z*s,x*z*k+y*s],[x*y*k+z*s,y*y*k+c,y*z*k-x*s],[x*z*k-y*s,y*z*k+x*s,z*z*k+c]]; return m
def about(p,m): return T(p)@m@T(-V(p))
def frame(a,b):
    """axes: a, then b made square to it"""
    a=nrm(a); b=nrm(V(b)-a*(V(b)@a)); return np.stack([a,b,np.cross(a,b)],1)
def turn(f0,f1): m=np.eye(4); m[:3,:3]=f1@f0.T; return m
GRIP=V(.43,.502,.446); GDIR=nrm(V(.175,-.016,-.102)); SEAT=V(0,.335,-.30); SOLE=V(.305,-.408,.03)   # left side; sole: under the ankle
def seat(G,lean=51,tilt=23,curl=(62,78),grip=True,head=.86,scale=1.08,lift=0.,elbow=(1.,-.35,-.55),knee=(.34,.35,1.)):
    """G: {bone: 4x4 at rest}. Returns {bone: 4x4} seated"""
    p={k:m[:3,3] for k,m in G.items()}; D={}; S=scale
    hip=V(0,SEAT[1]+.118+lift,SEAT[2]); m=(p['UpLeg.L']+p['UpLeg.R'])/2; D['Hips']=T(hip-m)@about(m,rot((1,0,0),tilt)); at=lambda b,q:(D[b]@np.r_[q,1])[:3]
    par='Hips'; k=(lean-tilt)/3*1.18
    for b,a in(('Spine',k),('Spine1',k),('Spine2',k*.55),('Neck',-lean*head*.45),('Head',-lean*head*.50)): D[b]=about(at(par,p[b]),rot((1,0,0),a))@D[par]; par=b
    for s,sg in(('L',1),('R',-1)):
        mx=lambda v:V(v)*V(sg,1,1); q=lambda b:b+'.'+s; D[q('Shoulder')]=about(at('Spine2',p[q('Shoulder')]),rot((0,1,0),-sg*9)@rot((0,0,1),sg*4))@D['Spine2']
        # hand first: where it has to be and how it is turned
        h0=p[q('Hand')]; hz=nrm(p[q('Hand')]-p[q('ForeArm')]); hn=mx((.70,.70,.10)); hn=nrm(hn-hz*(hn@hz)); ht=np.cross(hz,hn); ht=ht if ht[2]>0 else -ht   # fingers, back of the hand, thumb side
        g=mx(GDIR); g=nrm(g); t1=-g; z1=V(0,-.34,1); z1=nrm(z1-t1*(z1@t1)); n1=np.cross(t1,z1); n1=n1 if n1[1]>0 else -n1
        H=np.eye(4); H[:3,:3]=np.stack([z1,n1,t1],1)@np.stack([hz,hn,ht],1).T; w=mx(GRIP)-z1*.080*1.08*S+n1*.047
        a,e=at(q('Shoulder'),p[q('Arm')]),p[q('ForeArm')]; l1=np.linalg.norm(e-p[q('Arm')]); l2=np.linalg.norm(h0-e); d=w-a; L=np.linalg.norm(d); reach=L/(l1+l2); L=min(L,(l1+l2)*.995); u=nrm(d); pole=mx(elbow); pole=nrm(pole-u*(pole@u)); x=(l1*l1-l2*l2+L*L)/(2*L); hgt=math.sqrt(max(0,l1*l1-x*x)); E=a+u*x+pole*hgt; w=a+u*L
        r0=mx((.35,.25,-.95)); D[q('Arm')]=T(E)@turn(frame(e-p[q('Arm')],r0),frame(E-a,pole))@T(-e); f0,f1=frame(h0-e,r0),frame(w-E,pole); F=turn(f0,f1)
        # the forearm takes half of the turn of the hand
        c=F[:3,:3]@hn; y=nrm(w-E); c=nrm(c-y*(c@y)); n2=nrm(n1-y*(n1@y)); ang=math.degrees(math.atan2(np.cross(c,n2)@y,c@n2)); D[q('ForeArm')]=T(w)@rot(y,ang*.55)@F@T(-h0); D[q('Hand')]=T(w)@H@T(-h0)
        for f in('HandIndex','HandMiddle'):
            ax=ht; b=q(f+'1'); s0=1 if (np.cross(ax,hz)@hn)<0 else -1; D[b]=D[q('Hand')]@about(p[b],rot(ax,s0*curl[0])); c_=q(f+'2'); D[c_]=D[b]@about(p[c_],rot(ax,s0*curl[1]))
        b=q('HandThumb1'); s0=1 if (np.cross(hn,ht)@hz)>0 else -1; D[b]=D[q('Hand')]@about(p[b],rot(ht,(1 if (np.cross(ht,hz)@hn)<0 else -1)*42)@rot(hn,s0*12)); c_=q('HandThumb2'); D[c_]=D[b]@about(p[c_],rot(ht,(1 if (np.cross(ht,hz)@hn)<0 else -1)*30)@rot(hn,-s0*20))
        # leg
        a=at('Hips',p[q('UpLeg')]); k0=p[q('Leg')]; f0_=p[q('Foot')]; w=mx(SOLE)+V(0,f0_[1],0)*1.0; l1=np.linalg.norm(k0-p[q('UpLeg')]); l2=np.linalg.norm(f0_-k0); d=w-a; L=min(np.linalg.norm(d),(l1+l2)*.995); u=nrm(d); pole=mx(knee); pole=nrm(pole-u*(pole@u)); x=(l1*l1-l2*l2+L*L)/(2*L); K=a+u*x+pole*math.sqrt(max(0,l1*l1-x*x)); r0=V(0,0,1)
        D[q('UpLeg')]=T(K)@turn(frame(k0-p[q('UpLeg')],r0),frame(K-a,pole))@T(-k0); D[q('Leg')]=T(w)@turn(frame(f0_-k0,r0),frame(w-K,pole))@T(-f0_); D[q('Foot')]=T(w)@rot((0,1,0),sg*9)@T(-f0_); D[q('ToeBase')]=D[q('Foot')]
        D['info.'+s]=dict(arm=round(reach,3),leg=round(float(np.linalg.norm(d)/(l1+l2)),3),twist=round(ang,1),knee=K.round(3).tolist(),wrist=w.round(3).tolist())
    info={k:D.pop(k) for k in list(D) if k.startswith('info')}; return {b:D[b]@G[b] for b in G if b in D},info
