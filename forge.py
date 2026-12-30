"""Runs the next build script of a job and shows what came out.

  python forge.py JOB            run the newest sN.py that has not run yet, export, check, make pictures
  python forge.py JOB --quick    the same without textures: seconds instead of minutes, for getting the shape right
  python forge.py JOB --look     only make the pictures again (after changing job.json)
  python forge.py JOB --again    run the newest script once more
  python forge.py JOB --sweep    try every slider of the newest script at both ends, without textures: what comes loose or collides?
  python forge.py JOB --variants [NAME ...] [--quick]   build the settings in variants.json, {"Heavy": {"arm length": 1.2}}, into JOB/variants/NAME

JOB is a folder with job.json: {"reference": "ref.jpg", "points": [...], "details": [...]}  (see GUIDE.md)"""
import os,sys,json,time,subprocess,re,shutil,traceback
HERE=os.path.dirname(os.path.abspath(__file__))
def child(home,n):
    """home: folder of the script; the results go to JOB_DIR, the same folder unless this is a variant"""
    job=os.environ['JOB_DIR']; sys.path.insert(0,HERE); sys.path.insert(1,home); os.chdir(home); import bpy
    from kit import scene
    bpy.ops.wm.read_factory_settings(use_empty=True); r={}
    try: exec(compile(open(f's{n}.py').read(),f's{n}.py','exec'),{'__name__':'__main__','bpy':bpy})
    except Exception: r['error']=traceback.format_exc()[-1800:]
    if 'error' not in r:
        bpy.ops.wm.save_as_mainfile(filepath=job+'/model.blend',compress=True)
        bpy.ops.export_scene.gltf(filepath=job+'/model.glb',export_animation_mode='ACTIONS',export_apply=True,export_image_format='AUTO',export_yup=True,export_frame_range=False,export_optimize_animation_size=True)
        for f in os.listdir(job):
            if re.fullmatch(r'model-.+\.glb',f): os.remove(f)
        if os.environ.get('QUICK')!='1':
            for v in scene.VERSIONS:
                scene.show_version(v); bpy.ops.export_scene.gltf(filepath=f'{job}/model-{v}.glb',export_animation_mode='ACTIONS',export_apply=True,export_image_format='AUTO',export_yup=True,export_frame_range=False,export_optimize_animation_size=True)
        r['report']=scene.REPORT
    json.dump(r,open(job+'/child.json','w'),default=str)
def variant(job,n,name,values,quick,look):
    """builds one setting of the sliders and checks its motions. Returns a short report"""
    out=f'{job}/variants/{name}'; os.makedirs(out,exist_ok=True); env=dict(os.environ,JOB_DIR=out,SLIDERS=json.dumps(values),PYTHONDONTWRITEBYTECODE='1',**({'QUICK':'1'} if quick else {})); f=out+'/child.json'
    J=json.load(open(job+'/job.json')) if os.path.exists(job+'/job.json') else {}
    for v in [J]+J.get('views',[]):   # pictures stay where they are
        for k in('reference',):
            if v.get(k): v[k]=os.path.relpath(os.path.join(job,v[k]),out)
    json.dump(J,open(out+'/job.json','w'),indent=1); [shutil.copy(job+'/'+m,out) for m in os.listdir(job) if re.fullmatch(r'mask.*\.png',m)]
    p=subprocess.run([sys.executable,__file__,job,'--child',str(n)],env=env,capture_output=True,text=True,timeout=1500); r=json.load(open(f)) if os.path.exists(f) else {'error':(p.stderr or p.stdout)[-1500:]}
    if os.path.exists(f): os.remove(f)
    if 'error' in r: return dict(error=r['error'].strip().splitlines()[-1])
    R=r['report']; o=dict(triangles=R['triangles'],loose=len(R['loose parts']),hidden=len(R['hidden parts']))
    c=subprocess.run([sys.executable,HERE+'/check.py',out,str(n),'--part=motion']+(['--quick'] if quick else []),capture_output=True,text=True,env=env); m=out+'/motion.json'
    if c.returncode: return dict(o,error='check failed: '+c.stderr[-300:])
    if os.path.exists(m): M=json.load(open(m)); o.update(contacts=M['contacts'],drift=M['drift'],rest=M['rest'])
    if look: subprocess.run([sys.executable,HERE+'/check.py',out,str(n)]+(['--quick'] if quick else []),capture_output=True,text=True,env=env)
    return o
def compare(o,ref):
    """what is worse than in the model with neutral sliders"""
    if 'error' in o: return 'ERROR '+o['error']
    w=[]; k={a:b for a,b in o.get('contacts',{}).items() if b>ref.get('contacts',{}).get(a,0)*1.5+4}; q={a:b for a,b in o.get('rest',{}).items() if a not in ref.get('rest',{}) and b>4}; d={a:round(b,3) for a,b in o.get('drift',{}).items() if b>ref.get('drift',{}).get(a,0)*1.5+.002}
    if o['loose']>ref['loose']: w.append(f"{o['loose']-ref['loose']} more loose groups")
    if q: w.append('touching at rest: '+', '.join(f'{a} ({b} triangles)' for a,b in sorted(q.items(),key=lambda t:-t[1])[:4]))
    if k: w.append('colliding in motion: '+', '.join(f'{a} ({b} triangles)' for a,b in sorted(k.items(),key=lambda t:-t[1])[:4]))
    if d: w.append('drifting apart (m): '+', '.join(f'{a} {b}' for a,b in d.items()))
    return '; '.join(w) or 'fine'
def many(job,n,todo,quick,look,save):
    from concurrent.futures import ThreadPoolExecutor
    t=time.time(); at=max(1,(os.cpu_count() or 4) if quick else 1)
    with ThreadPoolExecutor(at) as ex: R=dict(zip([k for k,_ in todo],ex.map(lambda q:variant(job,n,q[0],q[1],quick,look and q[0]!='_neutral'),todo)))
    ref=R['_neutral']
    if 'error' in ref: return print('the script fails with neutral sliders:',ref['error'])
    out={}
    for k,v in todo:
        if k!='_neutral': out[k]=dict(sliders=v,result=compare(R[k],ref),**R[k]); print(f"{k}: {R[k].get('triangles','-')} triangles, {out[k]['result']}")
    json.dump(out,open(job+'/'+save,'w'),indent=1); shutil.rmtree(job+'/variants/_neutral',ignore_errors=True); print(len(out),'settings in',round(time.time()-t),'s, saved in',save); return out
def main():
    job=os.path.abspath(sys.argv[1]); a=sys.argv[2:]
    if '--child' in a: return child(job,int(a[1]))
    ns=sorted(int(m[1]) for f in os.listdir(job) if (m:=re.fullmatch(r's(\d+)\.py',f))); env=dict(os.environ,JOB_DIR=job,PYTHONDONTWRITEBYTECODE='1'); t=time.time(); n=ns[-1] if ns else 0; quick='--quick' in a
    if '--sweep' in a or '--variants' in a:
        if '--sweep' in a:
            rs=[f'{job}/r{i}.json' for i in ns[::-1] if os.path.exists(f'{job}/r{i}.json')]; S=(json.load(open(rs[0])).get('report') or {}).get('sliders') if rs else None
            if not S: return print('run the script once first; it needs at least one slider(...)')
            r=many(job,n,[('_neutral',{})]+[(re.sub(r'\W+','-',k)+'_'+e,{k:v[e]}) for k,v in S.items() for e in('low','high') if v[e]!=v['neutral']],True,False,'sweep.json')
            for k in r or {}: shutil.rmtree(f'{job}/variants/{k}',ignore_errors=True)
            return
        X=json.load(open(job+'/variants.json')); want=[q for q in a if not q.startswith('--')]; bad=[q for q in want if q not in X]
        if bad: return print('not in variants.json:',bad)
        return many(job,n,[('_neutral',{})]+[(k,v) for k,v in X.items() if not want or k in want],quick,True,'variants-report.json') and None
    if '--look' not in a:
        if not ns: return print('no sN.py in',job)
        if os.path.exists(f'{job}/r{n}.json') and '--again' not in a and not json.load(open(f'{job}/r{n}.json')).get('quick'): return print(f's{n}.py has run already; write s{n+1}.py or use --again')
        if quick: env['QUICK']='1'
        p=subprocess.run([sys.executable,__file__,job,'--child',str(n)],env=env,capture_output=True,text=True,timeout=1500); log=[l for l in p.stdout.splitlines() if l.startswith(('[','LOOSE')) or 'print' in l]; print('\n'.join(l for l in log if 'agent-proxy' not in l)[-7000:])
        r=json.load(open(job+'/child.json')) if os.path.exists(job+'/child.json') else {}; 
        if p.returncode and not r: r={'error':(p.stderr or p.stdout)[-1500:]}
        if os.path.exists(job+'/child.json'): os.remove(job+'/child.json')
        r.update(seconds=round(time.time()-t),quick=quick); json.dump(r,open(f'{job}/r{n}.json','w'),indent=1)
        if 'error' in r: return print('ERROR\n'+r['error'])
        print('built in',r['seconds'],'s')
    t=time.time(); p=subprocess.run([sys.executable,HERE+'/check.py',job,str(n)]+(['--quick'] if quick else []),capture_output=True,text=True,env=env); print('\n'.join(l for l in p.stdout.splitlines() if l.startswith('>'))[-5000:]); 
    if p.returncode: print('CHECK FAILED\n'+p.stderr[-1500:])
    print('pictures in',round(time.time()-t),'s')
main()
