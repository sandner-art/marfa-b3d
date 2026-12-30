"""Moves the sliders of a build script until the named points of the model fall on their pixels in every picture. No AI.

  python fit.py JOB [slider ...]     all sliders, or only the named ones
Needs slider(...) and place(...) in the newest sN.py, and the pixels of those places in job.json. The setting is written to fitted.json
and as "Fitted" to variants.json, so `forge.py JOB --variants Fitted` builds it. Some points are left out in turn to
see whether the setting also improves places it was not fitted to."""
import os,sys,json,re,subprocess,time
import numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from kit import views
RUN="""
import sys,os,json,io,contextlib
job,n,here=sys.argv[1:4]; sys.path.insert(0,here); sys.path.insert(1,job); os.chdir(job); import bpy
from kit import scene,shape
code=compile(open(f's{n}.py').read(),f's{n}.py','exec'); shape.BEVEL_HOOK[0]=None; out=sys.stdout
for line in sys.stdin:
    scene.VALUES.clear(); scene.VALUES.update(json.loads(line))
    try:
        with contextlib.redirect_stdout(io.StringIO()): exec(code,{'__name__':'__main__','bpy':bpy})
        r=dict(places=scene.PLACES,sliders=scene.SLIDERS)
    except Exception as e: r=dict(error=f'{type(e).__name__}: {e}')
    print('@@'+json.dumps(r),file=out,flush=True)
"""
class Runner:
    """keeps Blender processes open that answer: where are the places with these slider values?"""
    def __init__(s,job,n,k):
        import queue; import tempfile
        s.dir=tempfile.mkdtemp(); env=dict(os.environ,PLACES_ONLY='1',JOB_DIR=s.dir,PYTHONDONTWRITEBYTECODE='1'); s.q=queue.Queue(); s.ps=[subprocess.Popen([sys.executable,'-c',RUN,job,str(n),HERE],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,env=env) for _ in range(k)]; [s.q.put(p) for p in s.ps]; s.ex=ThreadPoolExecutor(k)
    def one(s,v):
        p=s.q.get()
        try:
            p.stdin.write(json.dumps(v)+'\n'); p.stdin.flush()
            for l in p.stdout:
                if l.startswith('@@'):
                    r=json.loads(l[2:])
                    if 'error' in r: raise RuntimeError(f'{v}: '+r['error'])
                    return r
            raise RuntimeError('the script ended early')
        finally: s.q.put(p)
    def all(s,vs): return list(s.ex.map(s.one,vs))
    def close(s): [p.kill() for p in s.ps]
def fit(run,S,L,sizes,names,use=None,rounds=3,px=.004,reg=.25):
    """use: names of points that count (others are only reported). Returns slider values and misses per view, before and after"""
    from scipy.optimize import least_squares
    val={k:v['neutral'] for k,v in S.items()}; span=np.array([S[k]['high']-S[k]['low'] for k in names]); lo=np.array([S[k]['low'] for k in names]); neu=np.array([S[k]['neutral'] for k in names]); x=neu.copy(); D=[[p for p in v['points'] if use is None or p['name'] in use] for v in L]
    def place(P,pts): return np.array([P[p['name']] for p in pts],float)
    def cams(P): return [views.camvec(views.match([dict(p,xyz=P[p['name']]) for p in d],W,H)) for d,(W,H) in zip(D,sizes)]
    def miss(P,C): return [np.linalg.norm(views.project(place(P,v['points']),c,W,H)-np.array([p['px'] for p in v['points']]),axis=1) for v,c,(W,H) in zip(L,C,sizes)]
    P0=run.one(val)['places']; C=cams(P0); before=miss(P0,C); size=np.ptp(np.array(list(P0.values())),0).max(); sc=np.tile([.05,.05,.05,.2*size,.2*size,.2*size,.1],len(L))
    for _ in range(rounds):
        h=np.where(x+.08*span<=lo+span,.08,-.08)*span; r=run.all([dict(val,**dict(zip(names,x.tolist())))]+[dict(val,**dict(zip(names,(x+h*(np.arange(len(x))==i)).tolist()))) for i in range(len(x))]); base=r[0]['places']; J={k:np.stack([(np.array(q['places'][k])-base[k])/a for q,a in zip(r[1:],h)]) for k in base}
        def res(z):
            d=z[:len(x)]*span; c=(np.concatenate(C)+z[len(x):]*sc).reshape(-1,7); out=[reg*(x+d-neu)/span]
            for pts,k,(W,H) in zip(D,c,sizes): out.append(((views.project(np.array([np.array(base[p['name']])+d@J[p['name']] for p in pts]),k,W,H)-np.array([p['px'] for p in pts]))/(px*max(W,H))).ravel())
            return np.concatenate(out)
        e=1e-6; b0=np.r_[(lo-x)/span-e,np.full(len(sc),-9.)]; b1=np.r_[(lo+span-x)/span+e,np.full(len(sc),9.)]; z=least_squares(res,np.zeros(len(b0)),bounds=(b0,b1),loss='soft_l1',x_scale='jac',max_nfev=60).x; x=np.clip(x+z[:len(x)]*span,lo,lo+span); C=list((np.concatenate(C)+z[len(x):]*sc).reshape(-1,7))
    P=run.one(dict(val,**dict(zip(names,x.tolist()))))['places']; C=cams(P); return dict(zip(names,[round(float(a),4) for a in x])),before,miss(P,C)
def main():
    job=os.path.abspath(sys.argv[1]); t=time.time(); n=max(int(m[1]) for f in os.listdir(job) if (m:=re.fullmatch(r's(\d+)\.py',f))); J=views.load_job(job); run=Runner(job,n,min(4,os.cpu_count() or 4))
    try:
        r=run.one({}); S=r['sliders']; names=sys.argv[2:] or list(S); bad=[k for k in names if k not in S]
        if bad or not names: return print('no such slider:',bad,'; the script has',list(S))
        L=views.views(job,J)
        for v,o in zip(L,[J]*bool(J.get('reference'))+J.get('views',[])): v['points']=[p for p in o.get('points',[]) if p['name'] in r['places']]
        L=[v for v in L if len(v['points'])>=6]; sizes=[cv2.imread(job+'/'+v['reference']).shape[1::-1] for v in L]
        if not L: return print('no picture has 6 or more points that the script knows by place(...)')
        val,b,a=fit(run,S,L,sizes,names); [print('%s: average miss %.1f -> %.1f px'%(v['name'],x.mean(),y.mean())) for v,x,y in zip(L,b,a)]; print({k:v for k,v in val.items()})
        N=sorted({p['name'] for v in L for p in v['points']}); h0=[];h1=[]
        for g in range(3):
            out=set(N[g::3]); use=set(N)-out
            if any(sum(p['name'] in use for p in v['points'])<6 for v in L): print('too few points for the test with left-out points'); break
            _,b,a=fit(run,S,L,sizes,names,use,2); w=[np.array([p['name'] in out for p in v['points']]) for v in L]; h0+=[x[m] for x,m in zip(b,w)]; h1+=[x[m] for x,m in zip(a,w)]
        else: x,y=np.concatenate(h0).mean(),np.concatenate(h1).mean(); print('left-out points: average miss %.1f -> %.1f px%s'%(x,y,'' if y<x else '  (no better: the sliders do not describe what is wrong, change the shapes instead)'))
        json.dump(val,open(job+'/fitted.json','w'),indent=1); f=job+'/variants.json'; X=json.load(open(f)) if os.path.exists(f) else {}; X['Fitted']=val; json.dump(X,open(f,'w'),indent=1); print('saved as "Fitted" in variants.json,',round(time.time()-t),'s')
    finally: run.close()
if __name__=='__main__': main()
