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
if __name__=='__main__':
    o,A,n=outline(); print(f'traced outline: {100*o:.1f} % overlap with the true one, triangles cover {100*A:.1f} % of it ({n})'); assert o>.93 and .96<A<1.04
    e,h,s=relief(); print(f'relief: {1000*e:.2f} mm from the true surface (places were 1.5 mm off), ridge {1000*h:.1f} of 4 mm high, inside/outside {s.round(4).tolist()}'); assert e<.0015 and .0028<h<.0042 and s[0]<0 and s[1]<0 and s[2]>0 and s[3]>0
    assert flat(); print('faces without area: fine')
