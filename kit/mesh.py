"""Mesh helpers shared by the scene and the texture workers."""
import numpy as np, bpy
def link(o): bpy.context.scene.collection.objects.link(o); return o
def activate(o):
    bpy.context.view_layer.update()
    for x in bpy.context.view_layer.objects:
        if x is not None: x.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active=o
def raw_mesh(name,ps):
    vs=np.concatenate([np.asarray(p['v'],np.float32) for p in ps]); fs=[]; o=0
    for p in ps: fs+=[[int(i)+o for i in q] for q in p['f']]; o+=len(p['v'])
    m=bpy.data.meshes.new(name); m.from_pydata(vs.tolist(),[],fs); m.update(); return m
def face_normals(p):
    v=p['v'];N=np.zeros((len(p['f']),3))
    for i,q in enumerate(p['f']):
        w=v[list(q)]; a=w[1:-1]-w[0]; b=w[2:]-w[0]; N[i]=np.stack([a[:,1]*b[:,2]-a[:,2]*b[:,1],a[:,2]*b[:,0]-a[:,0]*b[:,2],a[:,0]*b[:,1]-a[:,1]*b[:,0]],1).sum(0)
    A=np.linalg.norm(N,axis=1); return N/np.maximum(A,1e-15)[:,None],A
def corner_normals(p,cosang=None):
    """area-weighted normals that stay sharp where faces meet at more than about 50 degrees (organic parts: 75)"""
    if 'cn' in p and len(p['cn'])==sum(len(q) for q in p['f']): return p['cn']
    c=cosang or p.get('cos') or (.25 if p.get('tag')=='soft' or p.get('hi') else .62); N,A=face_normals(p); at={}
    for i,q in enumerate(p['f']):
        for a in q: at.setdefault(a,[]).append(i)
    out=[]
    for i,q in enumerate(p['f']):
        for a in q:
            g=at[a]; s=(N[g]*A[g][:,None])[N[g]@N[i]>c].sum(0) if A[i]>0 else N[i]; l=np.linalg.norm(s); out.append(s/l if l>1e-15 else (0,0,1))
    out=np.array(out)
    if p.get('sym'):   # half bodies: no crease where they meet their mirror image
        x=np.abs(p['v'][np.concatenate([list(q) for q in p['f']]),0]); k=(x<1e-6)&(np.abs(out[:,0])<.6); out[k,0]=0; out[k]/=np.linalg.norm(out[k],axis=1)[:,None]
    p['cn']=out; return out
def raster(ps,S,ids,flow=None):
    """position, normal, material index and bevel flag for every texel; flow: array SxSx3 that receives the strand places, which start as the position"""
    P=np.zeros((S,S,3),np.float32);N=np.zeros((S,S,3),np.float32);I=np.full((S,S),-1,np.int16);E=np.zeros((S,S),np.float32);best=np.full((S,S),-9.,np.float32)
    for p in ps:
        cn=corner_normals(p);k=0;mi=ids[p['mat']];fv=p['v'] if p.get('flow') is None else p['flow']
        for q,u,ed in zip(p['f'],p['uv'],p['edge']):
            n=len(q);U=np.array(u)*S-.5;W=p['v'][list(q)];C=cn[k:k+n];k+=n
            for j in range(1,n-1):
                t=[0,j,j+1];a,b,c=U[t]
                x0,y0=np.maximum(np.floor(np.minimum(np.minimum(a,b),c)-1).astype(int),0);x1,y1=np.minimum(np.ceil(np.maximum(np.maximum(a,b),c)+1).astype(int),S-1)
                d=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
                if abs(d)<1e-9: continue
                Y,X=np.ogrid[y0:y1+1,x0:x1+1]
                l0=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/d;l1=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/d;l2=1-l0-l1
                h=abs(d)/np.maximum((np.linalg.norm(b-c),np.linalg.norm(a-c),np.linalg.norm(a-b)),1e-9)
                m=np.minimum(np.minimum(l0*h[0],l1*h[1]),l2*h[2]); bb=best[y0:y1+1,x0:x1+1]; s=(m>-.9)&(m>bb)&(bb<0)
                if not s.any(): continue
                L=np.stack([l0[s],l1[s],l2[s]],1)
                if flow is not None: flow[y0:y1+1,x0:x1+1][s]=L@fv[list(q)][t]
                P[y0:y1+1,x0:x1+1][s]=L@W[t];N[y0:y1+1,x0:x1+1][s]=L@C[t];I[y0:y1+1,x0:x1+1][s]=mi;E[y0:y1+1,x0:x1+1][s]=ed;bb[s]=m[s]
    N/=np.maximum(np.linalg.norm(N,axis=2),1e-6)[...,None]; return P,N,I,E,I>=0
