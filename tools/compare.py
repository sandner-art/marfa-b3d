"""How far is a model from a known true shape?  python tools/compare.py MODEL.glb TRUE.glb [--turn DEGREES] [--front x,y,z]
Both are sampled evenly over the surface that can be seen from outside, the model is moved, turned a little and scaled onto the true one,
and distances are measured in both directions, as percent of the true model's largest dimension. --front splits the result into the side
facing that direction (glTF axes) and the side facing away. Inner faces do not count: a point counts if it sees the outside in at least one of 40 directions."""
import sys,json
import numpy as np, trimesh
from scipy.spatial import cKDTree
def load(f): m=trimesh.load(f,force='scene',process=False); return trimesh.util.concatenate([trimesh.Trimesh(g.vertices,g.faces,process=False) for g in m.dump() if hasattr(g,'faces')])
def outside(m,n,rs):
    import bpy; from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    p,f=trimesh.sample.sample_surface(m,n,seed=rs); N=m.face_normals[f]; T=BVHTree.FromPolygons(m.vertices.tolist(),m.faces.tolist()); e=np.ptp(m.vertices,0).max(); k=np.arange(40)+.5; ph=np.arccos(1-2*k/40); th=np.pi*(1+5**.5)*k; D=np.stack([np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)],1); keep=np.zeros(n,bool)
    for i in range(n):
        for d in D:
            s=1 if N[i]@d>0 else -1
            if T.ray_cast(Vector(p[i]+N[i]*s*e*2e-4),Vector(d))[0] is None: keep[i]=True; break
    return p[keep],N[keep]
def align(A,B,steps=40):
    """similarity that lays A on B: closest points both ways, robust"""
    M=np.eye(4); s=(np.ptp(B,0)/np.ptp(A,0)); s=float(np.exp(np.log(s).mean())); M[:3,:3]*=s; M[:3,3]=(B.max(0)+B.min(0))/2-s*(A.max(0)+A.min(0))/2; TB=cKDTree(B)
    for _ in range(steps):
        P=A@M[:3,:3].T+M[:3,3]; d,i=TB.query(P); e,j=cKDTree(P).query(B); X=np.r_[A,A[j]]; Y=np.r_[B[i],B]; r=np.r_[d,e]; w=1/(1+(r/(np.median(r)+1e-12)/2)**2); w/=w.sum(); a,b=w@X,w@Y; H=((X-a)*w[:,None]).T@(Y-b); u,S,v=np.linalg.svd(H); g=np.diag((1,1,np.sign(np.linalg.det(v.T@u.T)))); R=v.T@g@u.T; s=(S*np.diag(g)).sum()/(w@((X-a)**2).sum(1)); M=np.eye(4); M[:3,:3]=s*R; M[:3,3]=b-s*R@a
    return M
def compare(a,b,turn=0,front=None,n=9000):
    ma,mb=load(a),load(b); t=np.radians(turn); ma.apply_transform(np.array([[np.cos(t),0,np.sin(t),0],[0,1,0,0],[-np.sin(t),0,np.cos(t),0],[0,0,0,1]])); (A,NA),(B,NB)=outside(ma,n,0),outside(mb,n,1); M=align(A,B); A=A@M[:3,:3].T+M[:3,3]; NA=NA@M[:3,:3].T; NA/=np.linalg.norm(NA,axis=1)[:,None]; S=np.ptp(B,0).max(); d,i=cKDTree(B).query(A); e,j=cKDTree(A).query(B); d,e=100*d/S,100*e/S
    f=lambda x,y:dict(mean=round(float((x.mean()+y.mean())/2),2),within_1=round(float(100*2/(1/max((x<1).mean(),1e-9)+1/max((y<1).mean(),1e-9))),1),within_2=round(float(100*2/(1/max((x<2).mean(),1e-9)+1/max((y<2).mean(),1e-9))),1))
    r=dict(all=f(d,e),same_direction=round(float(100*(np.abs((NA*NB[i]).sum(1))>.87).mean()),1),size_ratio=np.round(np.ptp(A,0)/np.ptp(B,0),3).tolist())
    if front is not None: v=np.array(front,float); r['front']=f(d[NA@v>0],e[NB@v>0]); r['back']=f(d[NA@v<=0],e[NB@v<=0])
    return r
if __name__=='__main__':
    a=sys.argv[1:]; g=lambda k,c,d:c(a[a.index(k)+1]) if k in a else d; print(json.dumps(compare(a[0],a[1],g('--turn',float,0),g('--front',lambda s:[float(x) for x in s.split(',')],None))))
