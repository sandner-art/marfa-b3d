"""The picture step: find, measure and trace what is in the reference before building anything.

  python picture.py study JOB               subject mask, enlarged tiles with pixel rulers, colours, list of detailed spots
  python picture.py zoom JOB x0 y0 x1 y1    one area enlarged, brightened, with a pixel ruler (writes zoom.jpg)
  python picture.py trace JOB               snaps the outlines of job.json "outlines" to the nearest edges, draws trace.jpg
  python picture.py cover JOB               detailed spots that no entry of job.json "details" covers yet
  python picture.py solve JOB               measures where the marked points are in 3D, from all pictures together (see GUIDE.md)
With several pictures (job.json "views"), add --view NAME; study and cover do all of them without it.
Pixels count from the top left corner."""
import sys,os,json
import numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kit import views
def bright(im):
    l=cv2.cvtColor(im,cv2.COLOR_BGR2LAB); c=cv2.createCLAHE(2.2,(6,6)); l[...,0]=c.apply(l[...,0]); m=l[...,0].mean(); l[...,0]=np.clip((l[...,0]/255.)**(.75 if m<110 else 1)*255,0,255).astype(np.uint8); return cv2.cvtColor(l,cv2.COLOR_LAB2BGR)
def ruler(im,x0,y0,x1,y1,size=1100):
    k=size/max(x1-x0,y1-y0); a=cv2.resize(im[y0:y1,x0:x1],None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC); step=next(s for s in(5,10,20,25,50,100,200) if s*k>=52); b=34; o=np.full((a.shape[0]+b,a.shape[1]+b+8,3),20,np.uint8); o[b:,b+8:]=a
    for x in range(-(-x0//step)*step,x1,step): p=int((x-x0)*k)+b+8; cv2.putText(o,str(x),(p-14,22),0,.42,(255,255,255),1,cv2.LINE_AA); v=o[b:,p:p+1]; v[:]=(v*.72+np.array((255,255,0))*.28).astype(np.uint8)
    for y in range(-(-y0//step)*step,y1,step): p=int((y-y0)*k)+b; cv2.putText(o,str(y),(2,p+5),0,.42,(255,255,255),1,cv2.LINE_AA); v=o[p:p+1,b+8:]; v[:]=(v*.72+np.array((255,255,0))*.28).astype(np.uint8)
    return o
def mask(im,box=None,outline=None):
    H,W=im.shape[:2]; s=512/max(H,W); a=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); h,w=a.shape[:2]; a=cv2.bilateralFilter(bright(a),7,40,7)
    r=[int(v*s) for v in box] if box else [int(w*.03),int(h*.03),int(w*.97),int(h*.97)]; m=np.full((h,w),cv2.GC_BGD,np.uint8); m[r[1]:r[3],r[0]:r[2]]=cv2.GC_PR_BGD; cy,cx=(r[1]+r[3])//2,(r[0]+r[2])//2; cv2.ellipse(m,(cx,cy),(int((r[2]-r[0])*.36),int((r[3]-r[1])*.42)),0,0,360,cv2.GC_PR_FGD,-1)
    if outline:   # a rough hand-drawn outline settles everything except a narrow band along it
        z=np.zeros((h,w),np.uint8); cv2.fillPoly(z,[np.round(np.array(p)*s).astype(np.int32) for p in outline],1); k=np.ones((9,9),np.uint8); m[:]=np.where(cv2.erode(z,k)>0,1,np.where(cv2.dilate(z,k)>0,np.where(z>0,3,2),0))
    cv2.grabCut(a,m,None,np.zeros((1,65)),np.zeros((1,65)),6,cv2.GC_INIT_WITH_MASK); q=((m==1)|(m==3)).astype(np.uint8); q=cv2.morphologyEx(cv2.morphologyEx(q,cv2.MORPH_OPEN,np.ones((3,3))),cv2.MORPH_CLOSE,np.ones((5,5))); n,l,st,_=cv2.connectedComponentsWithStats(q); q=(l==1+st[1:,4].argmax()).astype(np.uint8) if n>1 else q
    return cv2.resize(q*255,(W,H),interpolation=cv2.INTER_CUBIC)>127
def energy(im,m):
    g=cv2.cvtColor(bright(im),cv2.COLOR_BGR2GRAY).astype(np.float32); e=np.abs(cv2.Laplacian(cv2.GaussianBlur(g,(0,0),1.3),cv2.CV_32F))*m; return e
def spots(im,m,skip=(),n=26):
    """windows with the most fine structure that are not covered yet, biggest gain first"""
    e=energy(im,m); H,W=e.shape; k=max(H,W)/1024; q=e*m; cov=np.zeros_like(m)
    for x0,y0,x1,y1 in skip: cov[int(y0):int(y1),int(x0):int(x1)]=1
    base=float(q[m].mean()) if m.any() else 1; q=np.maximum(q-base*.55,0)*(1-cov); out=[]; total=float(np.maximum(e*m-base*.55,0).sum())
    for _ in range(n):
        I=cv2.integral(q); best=None
        for s in(80,120,170):
            s=int(s*k); st=max(4,s//8); ys=np.arange(0,H-s,st); xs=np.arange(0,W-s,st); v=I[ys+s][:,xs+s]-I[ys][:,xs+s]-I[ys+s][:,xs]+I[ys][:,xs]; i=np.unravel_index(v.argmax(),v.shape); g=v[i]/s**1.25
            if best is None or g>best[0]: best=(g,int(xs[i[1]]),int(ys[i[0]]),s,v[i])
        g,x,y,s,v=best
        if v<total*.006: break
        out.append([x,y,x+s,y+s]); q[y:y+s,x:x+s]=0
    return out,float(q.sum()/max(total,1e-6))
def solve(d,J,L):
    """names in job.json "middle" lie on the middle plane x=0; .L and .R names mirror each other"""
    U=[v for v in L if len(v['points'])>=6]; [print(f"{v['name']}: left out, only {len(v['points'])} points with a starting place (6 needed)") for v in L if v not in U]
    if not U: return
    o,C,b,a=views.solve(U,[cv2.imread(d+'/'+v['reference']).shape[1::-1] for v in U],middle=J.get('middle',[])); [print('%s: average miss %.1f px with the places as they are, %.1f px as measured'%(v['name'],x.mean(),y.mean())) for v,x,y in zip(U,b,a)]
    S=max(np.ptp(np.array([q[0] for q in o.values()]),0)); print('point: now -> measured, +- uncertainty per axis in m, pictures. "weak": the pictures do not settle this direction, keep your own judgement')
    for n,(x,y,u,k) in sorted(o.items(),key=lambda q:-np.linalg.norm(q[1][1]-q[1][0])): w=[c for c,v in zip('xyz',u) if v>.02*S]; print('  %-16s'%n,np.round(x,3).tolist(),'->',np.round(y,3).tolist(),'+-',np.round(u,3).tolist(),k,'weak: '+''.join(w) if w else '')
    json.dump({n:dict(xyz=np.round(y,4).tolist(),uncertainty=np.round(u,4).tolist(),pictures=k) for n,(x,y,u,k) in o.items()},open(d+'/measured.json','w'),indent=1)
def main():
    cmd,d=sys.argv[1:3]; A=sys.argv[3:]; want=None
    if '--view' in A: k=A.index('--view'); want=A[k+1]; del A[k:k+2]
    J=views.load_job(d); L=views.views(d,J) or views.views(d,dict(reference='ref.jpg'))
    if cmd=='solve': return solve(d,J,L)
    if want: L=[v for v in L if v['name']==want] or sys.exit(f'no view called {want}')
    for v in(L if cmd in('study','cover') else L[:1]):
        if len(L)>1: print('=====',v['name'])
        one(cmd,d,v,A)
def one(cmd,d,J,A):
    im=cv2.imread(d+'/'+J['reference']); H,W=im.shape[:2]; tag=J['tag']
    if cmd=='study':
        m=mask(im,J.get('subject'),J.get('subject_outline')); cv2.imwrite(f'{d}/mask{tag}.png',m.astype(np.uint8)*255); ys,xs=np.where(m); b=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]; print('picture',W,'x',H,' subject box',b)
        a=im.copy(); a[~m]=a[~m]//3; cv2.imwrite(f'{d}/study{tag}_0.jpg',ruler(a,0,0,W,H),[1,88]); B=bright(im); w=(b[2]-b[0])/3; h=(b[3]-b[1])/3; k=0
        for r in range(3):
            for c in range(3):
                x0,y0=int(max(b[0]+c*w-w*.12,0)),int(max(b[1]+r*h-h*.12,0)); x1,y1=int(min(x0+w*1.24,W)),int(min(y0+h*1.24,H))
                if m[y0:y1,x0:x1].mean()<.04: continue
                k+=1; cv2.imwrite(f'{d}/study{tag}_{k}.jpg',ruler(B,x0,y0,x1,y1),[1,88]); print(f'study{tag}_{k}.jpg covers',[x0,y0,x1,y1])
        p=im[m].astype(np.float32); p=p[::max(1,len(p)//20000)]; _,l,c=cv2.kmeans(p,8,None,(3,20,1.),2,cv2.KMEANS_PP_CENTERS); n=np.bincount(l.ravel(),minlength=8); print('main colours, sRGB 0..1 and share:',[(np.round(c[i][::-1]/255,2).tolist(),round(n[i]/len(p),2)) for i in np.argsort(-n)])
        s,_=spots(im,m); print('spots with the most detail (name each of them in "details"):'); [print('  ',q) for q in s]
    elif cmd=='zoom': x0,y0,x1,y1=[int(float(v)) for v in A[:4]]; cv2.imwrite(d+'/zoom.jpg',ruler(bright(im),max(x0,0),max(y0,0),min(x1,W),min(y1,H)),[1,90])
    elif cmd=='trace':
        g=cv2.GaussianBlur(cv2.cvtColor(bright(im),cv2.COLOR_BGR2GRAY),(0,0),1.).astype(np.float32); gx,gy=cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1); o=bright(im); k=2 if max(H,W)<1400 else 1; o=cv2.resize(o,None,fx=k,fy=k); out={}
        for name,P in J.get('outlines',{}).items():
            P=np.array(P,float); N=len(P); shift=np.zeros(N); L=[]
            for i in range(N):   # each side moves along its normal to where the brightness changes most; corners follow
                a,b=P[i],P[(i+1)%N]; t=b-a; l=np.linalg.norm(t); n=np.array((-t[1],t[0]))/max(l,1e-6); s=np.linspace(.12,.88,max(3,int(l/2))); best=(0,0.)
                for h in np.arange(-6,6.01,.5):
                    q=a+t*s[:,None]+n*h; x,y=q[:,0].astype(np.float32)[None],q[:,1].astype(np.float32)[None]; v=abs(cv2.remap(gx,x,y,1)*n[0]+cv2.remap(gy,x,y,1)*n[1]).mean()*(1-abs(h)*.035)
                    if v>best[0]: best=(v,h)
                L.append((a+n*best[1],t/max(l,1e-6))); shift[i]=best[1]
            Q=P.copy()
            for i in range(N):
                (a,u),(b,v)=L[i-1],L[i]; c=u[0]*v[1]-u[1]*v[0]
                if abs(c)>.2: q=a+u*(((b-a)[0]*v[1]-(b-a)[1]*v[0])/c)
                else: q=(a+u*((P[i]-a)@u)+b+v*((P[i]-b)@v))/2
                if np.linalg.norm(q-P[i])<10: Q[i]=q
            out[name]=np.round(Q,1).tolist(); print(name,'moved by up to',round(float(np.linalg.norm(Q-P,axis=1).max()),1),'px ->',out[name])
            for A,c in((P,(60,60,255)),(Q,(80,255,80))): cv2.polylines(o,[np.round((A+.5)*k*8).astype(np.int32)],True,c,1,cv2.LINE_AA,3)
        json.dump(out,open(f'{d}/traced{tag}.json','w')); cv2.imwrite(f'{d}/trace{tag}.jpg',o,[1,90])
    elif cmd=='cover':
        m=cv2.imread(f'{d}/mask{tag}.png',0)>127; s,left=spots(im,m,[q['box'] for q in J.get('details',[])]); print('not covered yet:'); [print('  ',q) for q in s if not s.index(q)>14]
main()
