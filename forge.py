"""Runs the next build script of a job and shows what came out.

  python forge.py JOB            run the newest sN.py that has not run yet, export, check, make pictures
  python forge.py JOB --quick    the same without textures: seconds instead of minutes, for getting the shape right
  python forge.py JOB --look     only make the pictures again (after changing job.json)
  python forge.py JOB --again    run the newest script once more

JOB is a folder with job.json: {"reference": "ref.jpg", "points": [...], "details": [...]}  (see GUIDE.md)"""
import os,sys,json,time,subprocess,re,traceback
HERE=os.path.dirname(os.path.abspath(__file__))
def child(job,n):
    sys.path.insert(0,HERE); sys.path.insert(1,job); os.chdir(job); import bpy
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
    json.dump(r,open('child.json','w'),default=str)
def main():
    job=os.path.abspath(sys.argv[1]); a=sys.argv[2:]
    if '--child' in a: return child(job,int(a[1]))
    ns=sorted(int(m[1]) for f in os.listdir(job) if (m:=re.fullmatch(r's(\d+)\.py',f))); env=dict(os.environ,JOB_DIR=job,PYTHONDONTWRITEBYTECODE='1'); t=time.time(); n=ns[-1] if ns else 0; quick='--quick' in a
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
