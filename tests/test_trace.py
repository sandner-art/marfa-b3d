"""Traced ornaments and measured reliefs. Synthetic, so the true outline and the true surface are known."""
import os,sys,math
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from kit import trace
from kit.unwrap import islands
def outline():     # a gold star on red cloth, soft and noisy like a small part of a picture
    a=np.arange(10)*math.pi/5; r=np.where(np.arange(10)%2,11.,26.); S=np.c_[60+r*np.sin(a),60-r*np.cos(a)]; big=np.full((960,960,3),(30,25,120),np.uint8); cv2.fillPoly(big,[(S*8).astype(np.int32)],(70,150,190)); cv2.rectangle(big,(0,0),(960,80),(70,150,190),-1)
    im=cv2.resize(big,(120,120),interpolation=cv2.INTER_AREA); im=np.clip(im+np.random.RandomState(1).normal(0,5,im.shape),0,255).astype(np.uint8)
    M=trace.traced(im,[(5,3),(115,3),(115,115),(5,115)],lambda L,a,b:(b>14)&(a<22)); T=np.zeros(M.shape,np.uint8); cv2.fillPoly(T,[(S*4).astype(np.int32)],1); o=(M&T).sum()/(M|T).sum(); P,D,t=trace.triangles(M); q=P[t]; A=.5*abs((q[:,1,0]-q[:,0,0])*(q[:,2,1]-q[:,0,1])-(q[:,1,1]-q[:,0,1])*(q[:,2,0]-q[:,0,0])).sum()/(M.sum()/16)
    return o,A,len(t)
def relief():      # a rounded shield from 24 places with 1.5 mm error, and a ridge on it
    rs=np.random.RandomState(2); y=lambda x,z:-.12+2.2*x*x+1.1*(z-.1)**2; x,z=rs.uniform(0,.1,24),rs.uniform(0,.2,24); F=trace.Field(np.c_[x,y(x,z)+rs.normal(0,.0015,24),z],.1,0,.2,cell=.001); g=np.array([(a,b) for a in np.linspace(.0,.09,10) for b in np.linspace(.02,.18,12)]); e=np.mean([abs(F.y(a,b)-y(a,b)) for a,b in g])
    b0=F.y(.05,.1); F.line([(.02,.1),(.05,.1),(.08,.1)],.003,.004).cut([(-.01,.02),(.02,.02),(.02,.05),(-.01,.05)]); f=F.solid(); c=F.y(.05,.1)
    return e,b0-c,f(np.array([(.05,c+.003,.1),(-.05,c+.003,.1),(.05,c-.003,.1),(.01,F.y(.01,.035)+.003,.035)]))
def flat():        # a soft part with a face that has no area must still unwrap completely
    v=np.array([(0,0,0),(1,0,0),(1,1,0),(0,1,0),(.5,0,0)],float); p=dict(v=v,f=[(0,1,2,3),(0,4,1)],tag='soft'); ch,fl=islands(p); return all(len(q) for _,q in ch) and sum(len(f) for f,_ in ch)+len(fl)==2
def nose():        # a ridge stands where its line says and falls back beside it
    F=trace.Field(np.array([(x,-.1+x*x*3,z) for x in(0,.03,.06) for z in(0,.05,.1)]),.07,0,.1,cell=.001); F.ridge([(.08,-.102),(.05,-.112),(.03,-.120),(.022,-.104)],[.012,.010,.011,.008],[.014,.018,.02,.01]); return F.y(0,.05),F.y(.03,.05),F.y(0,.005)
def hair():        # strands run where flow says, here upwards although the wall is the same everywhere
    from kit import paint
    paint.material('hair_',color=(.8,.8,.8),vary=0,hue=0,dirt=0,dust=0,scratch=0,peel=0,pattern='strands',pscale=.02); n=96; P=np.zeros((n,n,3),np.float32); P[...,0],P[...,2]=np.meshgrid(np.linspace(0,1,n),np.linspace(1,0,n)); N=np.zeros_like(P); N[...,1]=-1; one=np.ones((n,n),np.float32); c=paint.compose(P,N,np.zeros((n,n),int),[paint.MATS['hair_']],one,0*one,one,0*one,[],96.,flow=P*np.array((1,1,.02),np.float32))[0][...,0]
    F=trace.Field(np.array([(x,-.1+x*x*3,z) for x in(0,.03,.06) for z in(0,.05,.1)]),.07,0,.1,cell=.001); F.ridge([(.08,-.102),(.05,-.112),(.03,-.120),(.022,-.104)],[.012,.010,.011,.008],[.01]*4,soft=.02)
    return np.abs(np.diff(c,axis=1)).mean(),np.abs(np.diff(c,axis=0)).mean(),F.y(0,.05)
def printed():     # a picture thrown onto a flat wall: the pattern lands in place, becomes another material, stands out, and a tint only changes colour
    from kit import paint,shape
    M=np.zeros((400,400),np.uint8); M[100:200,100:300]=1; h=trace.relief_of(M); assert h.max()==1 and h[:90].max()==0 and h[101,101]<h[150,200]
    paint.material('cloth_',color=(.1,.1,.5),vary=0,dirt=0,dust=0,scratch=0); paint.material('thread_','cloth_',color=(.7,.6,.4),lift=.003); n=64; P=np.zeros((n,n,3),np.float32); P[...,0],P[...,2]=np.meshgrid(np.linspace(0,1,n),np.linspace(1,0,n)); N=np.zeros_like(P); N[...,1]=-1; one=np.ones((n,n),np.float32); ID=np.zeros((n,n),int); ID[16:32,16:48]=1; R=one.copy(); t=np.zeros((n,n),np.float32); t[48:]=.5
    f=lambda **k:paint.compose(P,N,ID,[paint.MATS['cloth_'],paint.MATS['thread_']],one,0*one,0*one,0*one,[],64.,**k); c,_,z,_=f(relief=R,tints=[(t,(1,0,0))]); c0=f()[0]; return z[24,30]-z[8,30],c[56,5]-c0[56,5],abs(c[8,5]-c0[8,5]).max()
if __name__=='__main__':
    o,A,n=outline(); print(f'traced outline: {100*o:.1f} % overlap with the true one, triangles cover {100*A:.1f} % of it ({n})'); assert o>.93 and .96<A<1.04
    e,h,s=relief(); print(f'relief: {1000*e:.2f} mm from the true surface (places were 1.5 mm off), ridge {1000*h:.1f} of 4 mm high, inside/outside {s.round(4).tolist()}'); assert e<.0015 and .0028<h<.0042 and s[0]<0 and s[1]<0 and s[2]>0 and s[3]>0
    assert flat(); print('faces without area: fine')
    a,b,c=hair(); print(f'strands: colour changes {a:.3f} across them, {b:.3f} along them; soft nose {1000*c:.0f} mm deep'); assert a>3*b and -.118<c<-.108
    a,b,c=nose(); print(f'nose ridge: {1000*a:.0f} mm deep on the line, {1000*b:.0f} beside it, {1000*c:.0f} below'); assert -.118<a<-.108 and b>-.100 and -.102<c<-.095
    a,b,c=printed(); print(f'pattern from a picture: stands out {1000*a:.1f} mm, tint changes red by {b[0]:.2f}, nothing elsewhere ({c:.3f})'); assert .002<a<.004 and b[0]>.2 and c<.001
