"""Reference pictures and their cameras. Used by picture.py, check.py and fit.py; needs no Blender.

One picture: "reference", "points", "details" ... at the top of job.json. Several pictures of the same object: "views", a list
of such entries with a "name" each. A point has a "name" and its pixel "px"; its 3D place comes from place(name, ...) in the
build script, or from "xyz" in job.json. The same name may be marked in every picture that shows it."""
import os,json,math
import numpy as np, cv2
KEYS=('reference','subject','subject_outline','points','details','outlines','pose','scale')
def load_job(job): p=job+'/job.json'; return json.load(open(p)) if os.path.exists(p) else {}
def views(job,J=None):
    """list of views, each with name, tag (file name ending, '' for the first), and points that know their 3D place"""
    J=load_job(job) if J is None else J; p=job+'/places.json'; P=json.load(open(p)) if os.path.exists(p) else {}; L=[]
    if J.get('reference'): L.append(dict({k:J[k] for k in KEYS if k in J},name=J.get('name','picture')))
    L+=[dict(v) for v in J.get('views',[])]; seen=set()
    for i,v in enumerate(L):
        v.setdefault('name','view%d'%(i+1)); v['tag']='_'+v['name'] if i else ''
        if v['name'] in seen: raise ValueError(f'job.json: two views are called {v["name"]}')
        seen.add(v['name']); q=[]; v['unplaced']=[]
        for a in v.get('points',[]):
            x=P.get(a['name'],a.get('xyz'))
            if x is None: v['unplaced'].append(a['name'])
            else: q.append(dict(a,xyz=x))
        v['points']=q
    return L
def match(points,W,H):
    """camera from named points: 3D place on the model, pixel in the picture. Tries lens lengths, keeps the best.
    Returns (root mean square miss, focal length in pixels, rotation, translation, miss of every point)"""
    X=np.array([p['xyz'] for p in points],float); U=np.array([p['px'] for p in points],float); best=None; S=np.ptp(X,0).max(); X=X/S
    for f in np.geomspace(.9,14,36)*max(W,H):
        K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1.]])
        for m in((cv2.SOLVEPNP_EPNP,cv2.SOLVEPNP_SQPNP) if len(X)>5 else (cv2.SOLVEPNP_SQPNP,)):
            try: ok,r,t=cv2.solvePnP(X,U,K,None,flags=m); ok,r,t=cv2.solvePnP(X,U,K,None,r,t,True,cv2.SOLVEPNP_ITERATIVE)
            except cv2.error: continue
            q=cv2.projectPoints(X,r,t,K,None)[0].reshape(-1,2); e=np.linalg.norm(q-U,axis=1); z=(cv2.Rodrigues(r)[0]@X.T+t)[2]
            if z.min()>0 and (best is None or np.sqrt((e**2).mean())<best[0]*.985): best=(np.sqrt((e**2).mean()),f,cv2.Rodrigues(r)[0],t.ravel()*S,e)
    return best
def project(X,cam,W,H):
    """cam: rotation vector, translation, log of the focal length"""
    q=np.asarray(X,float)@cv2.Rodrigues(np.asarray(cam[:3],float))[0].T+cam[3:6]; return q[:,:2]/np.maximum(q[:,2:],1e-6)*math.exp(cam[6])+(W/2,H/2)
def camvec(b): return np.r_[cv2.Rodrigues(b[2])[0].ravel(),b[3],math.log(b[1])]
def other(n): return n[:-2]+('.R' if n.endswith('.L') else '.L')
def solve(L,sizes,px=.004,prior=.08,middle=()):
    """Measures where the marked points are in 3D, from all pictures together. Unknown: every camera and every point.
    The place that a point has now is only a weak starting guess (`prior`, share of the model size); the pixels decide.
    Names ending in .L and .R mirror each other, points in `middle` stay at x=0: a symmetric object gives depth even from one picture.
    Returns {name: (place now, measured place, uncertainty in metres per axis, number of pictures)}, cameras, misses in pixels before and after."""
    from scipy.optimize import least_squares
    G={p['name']:np.array(p['xyz'],float) for v in L for p in v['points']}; S=max(np.ptp(np.array(list(G.values())),0).max(),1e-9)
    side=lambda n:n[-2:] in('.L','.R'); key=lambda n:n[:-2] if side(n) else n; free={}
    for n,x in G.items():
        k=key(n); y=x*(-1,1,1) if n.endswith('.R') else x.copy()
        if k in middle or n in middle: y[0]=0
        free.setdefault(k,[]).append(y)
    ks=list(free); X0=np.array([np.mean(free[k],0) for k in ks])/S; ix={k:i for i,k in enumerate(ks)}; mid=np.array([k in middle for k in ks]); C0=[]; ob=[]
    for j,(v,(W,H)) in enumerate(zip(L,sizes)):
        b=match([dict(p,xyz=G[p['name']]) for p in v['points']],W,H); c=camvec(b); c[3:6]/=S; C0.append(c); i=np.array([ix[key(p['name'])] for p in v['points']]); s=np.array([[-1. if p['name'].endswith('.R') else 1.,1,1] for p in v['points']]); ob.append((i,s,np.array([p['px'] for p in v['points']],float),W,H))
    nc=7*len(L); sc=np.tile([.05,.05,.05,.2,.2,.2,.1],len(L)); un=lambda z:((np.concatenate(C0)+z[:nc]*sc).reshape(-1,7),X0+z[nc:].reshape(-1,3)*prior*np.where(mid[:,None],(0,1,1),1))
    def res(z):
        C,X=un(z); r=[z[nc:]]
        for c,(i,s,U,W,H) in zip(C,ob): r.append(((project(X[i]*s,c,W,H)-U)/(px*max(W,H))).ravel())
        return np.concatenate(r+[z[:nc]*.05])
    z0=np.zeros(nc+3*len(ks)); r=least_squares(res,z0,loss='soft_l1',x_scale='jac',max_nfev=200)
    J=r.jac; cov=np.linalg.pinv(J.T@J)[nc:,nc:]; Y=un(r.x)[1]; Y=Y-Y.mean(0); B=np.stack([np.tile((0,1.,0),len(Y)),np.tile((0,0,1.),len(Y)),Y.ravel(),np.c_[0*Y[:,0],-Y[:,2],Y[:,1]].ravel()],1); Q=np.linalg.qr(B)[0]
    N=np.eye(len(Q))-Q@Q.T; un_=np.sqrt(np.maximum(np.diag(N@cov@N),0)).reshape(-1,3)*prior*S   # how sure relative to the other points; size, tilt and position of the whole do not show in pictures
    un_[mid,0]=0; C,X=un(r.x); out={}; miss=lambda z:[np.linalg.norm(project(un(z)[1][i]*s,c,W,H)-U,axis=1) for c,(i,s,U,W,H) in zip(un(z)[0],ob)]
    for n in G: k=ix[key(n)]; m=np.array((-1 if n.endswith('.R') else 1,1,1)); out[n]=(G[n],X[k]*m*S,un_[k],sum(any(key(p['name'])==key(n) for p in v['points']) for v in L))
    C=C.copy(); C[:,3:6]*=S; return out,C,miss(z0),miss(r.x)
