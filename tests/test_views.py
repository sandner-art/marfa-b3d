"""Points marked in several pictures are measured more accurately than in one. Synthetic, so the true places are known."""
import os,sys,math
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from kit import views
def cam(az,el,d,f=1400):
    a,e=math.radians(az),math.radians(el); p=np.array((math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)))*d+(0,0,1.); z=np.array((0,0,1.))-p; z/=np.linalg.norm(z); x=np.cross(z,(0,0,1.)); x/=np.linalg.norm(x); R=np.stack([x,np.cross(z,x),z]); import cv2; return np.r_[cv2.Rodrigues(R)[0].ravel(),-R@p,math.log(f)]
def scene(rs,n=9):
    T={}
    for i in range(n): q=rs.uniform((.15,-.6,0),(.8,.6,2)); T[f'p{i}.L']=q; T[f'p{i}.R']=q*(-1,1,1)
    for i in range(5): T[f'm{i}']=rs.uniform((0,-.7,0),(0,.7,2))
    return T
def error(angles,seed,noise=2.,guess=.12):
    rs=np.random.RandomState(seed); T=scene(rs); G={k:v+rs.normal(0,guess,3) for k,v in T.items()}; L=[]
    for i,(a,e) in enumerate(angles):
        px=views.project(np.array(list(T.values())),cam(a,e,6),1000,1000)+rs.normal(0,noise,(len(T),2)); L.append(dict(name=str(i),points=[dict(name=k,xyz=G[k].tolist(),px=q.tolist()) for k,q in zip(T,px)]))
    o,C,b,a=views.solve(L,[(1000,1000)]*len(L),middle=[k for k in T if k[0]=='m']); X=np.array([o[k][1] for k in T]); t=np.array(list(T.values())); g=np.array(list(G.values()))
    def fit(X):   # scale, turn and shift cannot be seen in pictures; take them out for both
        a,b=X-X.mean(0),t-t.mean(0); u,s,v=np.linalg.svd(a.T@b); R=u@np.diag((1,1,np.sign(np.linalg.det(u@v))))@v; return np.linalg.norm(a@R*(s.sum()/(a*a).sum())-b,axis=1).mean()
    return fit(g),fit(X),np.concatenate(a).mean()
def test_solve():
    one=np.array([error([(30,12)],s) for s in range(4)]).mean(0); three=np.array([error([(30,12),(95,8),(200,20)],s) for s in range(4)]).mean(0)
    print('mean error in m (2 m object): guess %.3f, one picture %.3f, three pictures %.4f'%(one[0],one[1],three[1])); assert one[1]<.6*one[0]; assert three[1]<.1*three[0]; assert three[1]<.5*one[1]
def test_views():
    L=views.views('/nowhere',dict(reference='a.jpg',points=[dict(name='x',px=[1,1],xyz=[0,0,0]),dict(name='y',px=[2,2])],views=[dict(name='side',reference='b.jpg')])); assert [v['tag'] for v in L]==['','_side'] and L[0]['unplaced']==['y'] and len(L[0]['points'])==1
if __name__=='__main__': [f() for n,f in list(globals().items()) if n.startswith('test_')]; print('ok')
