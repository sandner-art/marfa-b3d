"""Fast unwrap and packing. Parts are unfolded like cardboard, so cylinders, cones and boxes come out without stretch and
with few seams; what does not unfold (organic forms) is cut into patches that face one way. Islands are packed by their
outline. Written because Blender's own packer took most of the build time."""
import heapq, math
import numpy as np
from scipy.ndimage import maximum_filter1d
from .mesh import face_normals

def _unfold(v,F,N,A,nb,limit=.62,tol=.10,fill=1.5):
    """charts of (faces, {face: uv}); hinge angles beyond acos(limit) start a new chart"""
    left=set(i for i in range(len(F)) if A[i]>0); out=[]; order=np.argsort(-A)
    for s in order:
        if s not in left: continue
        q=F[s]; n=N[s]; p=v[list(q)]; e=p[1]-p[0]; x=e/max(np.linalg.norm(e),1e-15); y=np.cross(n,x); pos={a:np.array(((v[a]-p[0])@x,(v[a]-p[0])@y)) for a in q}
        faces=[s]; left.discard(s); heap=[]; polys=[np.array([pos[a] for a in q])]; blo,bhi=polys[0].min(0),polys[0].max(0); total=A[s]
        def push(f):
            for g,a,b in nb[f]:
                if g in left: heapq.heappush(heap,(-round(float(N[f]@N[g]),3),-A[g],g,a,b,f))
        push(s)
        while heap:
            d,_,g,a,b,f=heapq.heappop(heap)
            if g not in left or -d<limit: continue
            pa,pb=pos[a],pos[b]; L3=np.linalg.norm(v[b]-v[a]); L2=np.linalg.norm(pb-pa)
            if L3<1e-12 or L2<1e-12: continue
            # g has the edge as (b,a): lay it down on the other side
            x=(v[b]-v[a])/L3; y=np.cross(N[g],x); X=(pb-pa)/L2; Y=np.array((-X[1],X[0])); new={}; ok=True; size=math.sqrt(A[g])
            for c in F[g]:
                r=v[c]-v[a]; u=pa+X*(r@x)*(L2/L3)+Y*(r@y)
                if c in pos:
                    if np.linalg.norm(pos[c]-u)>tol*max(size,L3): ok=False; break
                else: new[c]=u
            if not ok: continue
            P=np.array([new[c] if c in new else pos[c] for c in F[g]]); a2=.5*np.sum(P[:,0]*np.roll(P[:,1],-1)-np.roll(P[:,0],-1)*P[:,1])
            if a2<.6*A[g]*.5: continue
            c=P.mean(0); T=np.concatenate([P*.92+c*.08,(P+np.roll(P,-1,0))*.47+c*.06,c[None]]); lo,hi=P.min(0),P.max(0)
            nlo,nhi=np.minimum(blo,lo),np.maximum(bhi,hi); ba=np.prod(nhi-nlo)
            if ba>fill*(total+A[g]) and ba>1.02*np.prod(bhi-blo): continue
            for Q in polys:
                if (Q.max(0)<lo).any() or (Q.min(0)>hi).any(): continue
                E=np.roll(Q,-1,0)-Q; w=lambda R:(E[:,0][None]*(R[:,1][:,None]-Q[:,1][None])-E[:,1][None]*(R[:,0][:,None]-Q[:,0][None])>1e-12).all(1).any()
                if w(T) or (lambda E2:((E2[:,0][None]*((Q*.92+Q.mean(0)*.08)[:,1][:,None]-P[:,1][None])-E2[:,1][None]*((Q*.92+Q.mean(0)*.08)[:,0][:,None]-P[:,0][None]))>1e-12).all(1).any())(np.roll(P,-1,0)-P): ok=False; break
            if not ok: continue
            pos.update(new); faces.append(g); left.discard(g); polys.append(P); blo,bhi=nlo,nhi; total+=A[g]; push(g)
        out.append((faces,polys))
    return out,[i for i in range(len(F)) if A[i]<=0]
def _patches(v,F,N,A,nb,limit=.55):
    """patches of faces that look the same way, projected flat (organic forms)"""
    left=set(i for i in range(len(F)) if A[i]>0); out=[]
    for s in np.argsort(-A):
        if s not in left: continue
        m=N[s]*1.; faces=[]; st=[(0.,s)]; left.discard(s); seen={s}
        while st:
            _,f=heapq.heappop(st)
            if N[f]@(m/np.linalg.norm(m))<limit: left.add(f); continue
            faces.append(f); m=m+N[f]*A[f]/max(A[s],1e-15)
            for g,_,_ in nb[f]:
                if g in left and g not in seen: seen.add(g); left.discard(g); heapq.heappush(st,(-float(N[g]@N[s]),g))
        n=m/np.linalg.norm(m); x=np.cross((0,0,1.) if abs(n[2])<.9 else (0,1.,0),n); x/=np.linalg.norm(x); y=np.cross(n,x); out.append((faces,[np.stack([v[list(F[f])]@x,v[list(F[f])]@y],1) for f in faces]))
    return out
def islands(p):
    if p.get('chart') is not None:      # laid out by the script: one island
        C=[np.asarray(c,float) for c in p['chart']]; assert [len(c) for c in C]==[len(q) for q in p['f']],'chart does not fit the faces'; s=sum(np.sum(c[:,0]*np.roll(c[:,1],-1)-np.roll(c[:,0],-1)*c[:,1]) for c in C)
        return [(list(range(len(C))),[c*(1,1 if s>0 else -1) for c in C])],[]
    v,F=p['v'],p['f']; N,A=face_normals(p); A=A/2; A=np.where(A>1e-9*max(A.max(),1e-15),A,0.); flat=[i for i in range(len(F)) if A[i]<=0]; ed={}     # faces without area get no island
    nb=[[] for _ in F]
    for i,q in enumerate(F):
        for a,b in zip(q,q[1:]+q[:1]): ed[a,b]=i
    for (a,b),i in ed.items():
        j=ed.get((b,a))
        if j is not None and j!=i: nb[i].append((j,a,b))
    if p.get('hi') or p.get('tag')=='soft': return _patches(v,F,N,A,nb),flat
    ch,flat=_unfold(v,F,N,A,nb)
    if len(ch)>max(12,len(F)*.45): ch=min((ch,_patches(v,F,N,A,nb)),key=len)
    return ch,flat
def _box(P):
    """turns points so that their bounding box is smallest and lies flat"""
    from scipy.spatial import ConvexHull
    try: H=P[ConvexHull(P).vertices]
    except Exception: H=P
    E=np.roll(H,-1,0)-H; best=None
    for a in np.unique(np.round(np.arctan2(E[:,1],E[:,0])%(math.pi/2),3)):
        c,s=math.cos(a),math.sin(a); Q=H@np.array(((c,-s),(s,c))); w=np.ptp(Q,0)
        if best is None or w[0]*w[1]<best[0]-1e-15: best=(w[0]*w[1],a+(math.pi/2 if w[1]>w[0] else 0))
    a=best[1]; c,s=math.cos(a),math.sin(a); return np.array(((c,-s),(s,c)))
def unwrap(ps,S,margin=3,log=print):
    """gives every part p['uv']; returns texels per metre. margin: texels between islands"""
    I=[]
    for k,p in enumerate(ps):
        p['uv']=[None]*len(p['f']); ch,flat=islands(p)
        for f in flat: p['uv'][f]=np.zeros((len(p['f'][f]),2),np.float32)
        for faces,polys in ch:
            P=np.concatenate(polys); M=_box(P); d=p.get('detail',1.); polys=[(q@M)*d for q in polys]; lo=np.min([q.min(0) for q in polys],0); I.append([k,faces,[q-lo for q in polys]])
    size=np.array([np.max([q.max(0) for q in i[2]],0) for i in I]); area=sum(.5*abs(np.sum(q[:,0]*np.roll(q[:,1],-1)-np.roll(q[:,0],-1)*q[:,1])) for i in I for q in i[2]); order=np.argsort(-size[:,1]*1.0-size[:,0]*.15); G=S//2
    def pack(s,keep=False):
        """s: grid cells per metre. Returns placements or None if it does not fit"""
        H=np.zeros(G,np.float32); out={}; m=margin*G/S
        for i in order:
            w=int(math.ceil(size[i,0]*s+m*2)); h=size[i,1]*s
            if w>G or h+2*m>G: return None
            if w>4:   # lower and upper outline of the island, per column
                bot=np.full(w,1e9,np.float32); top=np.zeros(w,np.float32)
                for q in I[i][2]:
                    x=q[:,0]*s+m; y=q[:,1]*s; a=np.append(x,x[0]); b=np.append(y,y[0])
                    for x0,y0,x1,y1 in zip(a[:-1],b[:-1],a[1:],b[1:]):
                        if x1<x0: x0,y0,x1,y1=x1,y1,x0,y0
                        c0,c1=max(int(x0-m),0),min(int(x1+m)+1,w); ya,yb=min(y0,y1),max(y0,y1)
                        if c1-c0<3: bot[c0:c1]=np.minimum(bot[c0:c1],ya); top[c0:c1]=np.maximum(top[c0:c1],yb)
                        else: t=np.clip((np.arange(c0,c1)+.5-x0)/(x1-x0+1e-9),0,1); yy=y0+(y1-y0)*t; sl=abs(y1-y0)/(x1-x0+1e-9)*(.5+m); bot[c0:c1]=np.minimum(bot[c0:c1],np.maximum(yy-sl,ya)); top[c0:c1]=np.maximum(top[c0:c1],np.minimum(yy+sl,yb))
                bot[bot>1e8]=0
                W=np.lib.stride_tricks.sliding_window_view(H,w)[::2 if w>40 else 1]; base=(W-bot).max(1); waste=base*w-W.sum(1)*.35; j=int(np.argmin(base+waste/w*.0)); y=max(base[j],0); x=j*(2 if w>40 else 1); H[x:x+w]=np.maximum(H[x:x+w],y+top+2*m)
            else:
                M=maximum_filter1d(H,w,origin=-(w//2) if w%2 else -(w//2)+0,mode='nearest')[:G-w+1] if w>1 else H; base=np.lib.stride_tricks.sliding_window_view(H,w).max(1); x=int(np.argmin(base)); y=base[x]; H[x:x+w]=y+h+2*m
            if y+h+2*m>G: return None
            if keep: out[i]=(x+m,y+m)
        return out if keep else True
    lo,hi=0.,math.sqrt(G*G/area); s=hi*.80; best=None
    for _ in range(8):
        if pack(s): lo=s
        else: hi=s
        s=(lo+hi)/2 if lo else hi*.9
    while not lo:
        s*=.85
        if pack(s): lo=s
    pl=pack(lo,True)
    for i,(k,faces,polys) in enumerate(I):
        o=np.array(pl[i])
        for f,q in zip(faces,polys): ps[k]['uv'][f]=((q*lo+o)/G).astype(np.float32)
    return lo*S/G,len(I),area*(lo/G)**2
