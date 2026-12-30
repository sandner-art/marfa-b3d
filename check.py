"""Looks at the exported file, not at the scene that made it.
  vN.jpg   four sides
  cN.jpg   the reference, the model through the matched camera, and both outlines on top of each other
           (cN_NAME.jpg for every further picture in job.json "views")
  kN.jpg   the colour versions side by side
  aN.jpg   moments of every animation
  dN_K.jpg close-ups: every detail of job.json next to the same spot on the model"""
import sys,os,json,math
import numpy as np, bpy, cv2, subprocess
from mathutils import Matrix,Vector
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kit.views import match,views
job,n=sys.argv[1],sys.argv[2]; quick='--quick' in sys.argv; J=json.load(open(job+'/job.json')) if os.path.exists(job+'/job.json') else {}
say=lambda *a:print('>',*a,flush=True)
def load(glb):
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb); sc=bpy.context.scene; ms=[o for o in sc.objects if o.type=='MESH' and 'Icosphere' not in o.name]; arm=next((o for o in sc.objects if o.type=='ARMATURE'),None)
    for o in sc.objects: o.hide_render=o not in ms
    if arm:
        if arm.animation_data: [arm.animation_data.nla_tracks.remove(t) for t in list(arm.animation_data.nla_tracks)]; arm.animation_data.action=None
        for p in arm.pose.bones: p.matrix_basis.identity()
    bpy.context.view_layer.update(); return sc,ms,arm
def pose(arm,D):
    """D: {bone: 4x4 matrix in model space}; bones that are not named follow their parent"""
    done={}
    for b in arm.data.bones:
        q=b.parent; done[b.name]=Matrix(D[b.name]) if b.name in D else (done[q.name] if q else Matrix.Identity(4))
        rel=(b.matrix_local.inverted()@(done[q.name].inverted() if q else Matrix.Identity(4))@done[b.name]@b.matrix_local); arm.pose.bones[b.name].matrix_basis=rel
    bpy.context.view_layer.update()
def verts(ms):
    dg=bpy.context.evaluated_depsgraph_get(); V=[];T=[];k=0
    for o in ms:
        e=o.evaluated_get(dg); m=e.to_mesh(); m.calc_loop_triangles(); a=np.empty(len(m.vertices)*3,'f4'); m.vertices.foreach_get('co',a); M=np.array(e.matrix_world); V.append(a.reshape(-1,3)@M[:3,:3].T+M[:3,3]); t=np.empty(len(m.loop_triangles)*3,'i4'); m.loop_triangles.foreach_get('vertices',t); T.append(t.reshape(-1,3)+k); k+=len(a)//3; e.to_mesh_clear()
    return np.concatenate(V),np.concatenate(T)
def light(sc,c,s,studio=1.):
    w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; bg=w.node_tree.nodes['Background']; N=w.node_tree.nodes; L=w.node_tree.links
    # a plain studio room: bright ceiling strips and a dark floor give metal something to reflect
    tc=N.new('ShaderNodeTexCoord'); sp=N.new('ShaderNodeSeparateXYZ'); L.new(tc.outputs['Generated'],sp.inputs[0]); r=N.new('ShaderNodeValToRGB'); L.new(sp.outputs[2],r.inputs[0]); e=r.color_ramp; e.elements[0].color=(.10,.10,.10,1); e.elements[0].position=.0; e.elements[1].color=(.85,.88,.92,1); e.elements[1].position=1.; k=e.elements.new(.45); k.color=(.30,.31,.33,1); L.new(r.outputs[0],bg.inputs[0]); bg.inputs[1].default_value=.75*studio
    for d,p,a,col in(((-.7,-1,1.1),2.6,.10,(1,.96,.9)),((1.3,-.5,.5),1.0,.2,(.8,.9,1)),((.2,1,.8),1.6,.1,(1,1,1))):
        l=bpy.data.lights.new('l','SUN'); l.energy=p; l.angle=a; l.color=col; o=bpy.data.objects.new('l',l); sc.collection.objects.link(o); o.rotation_euler=(-Vector(d)).to_track_quat('-Z','Y').to_euler()
def camera(sc):
    cd=bpy.data.cameras.new('c'); o=bpy.data.objects.new('c',cd); sc.collection.objects.link(o); sc.camera=o; return o,cd
def setup(sc,spp):
    r=sc.render; r.engine='CYCLES'; sc.cycles.device='CPU'; sc.cycles.samples=spp; sc.cycles.use_denoising=True; sc.cycles.max_bounces=6; sc.cycles.transparent_max_bounces=12; r.film_transparent=True; r.resolution_percentage=100; r.use_persistent_data=True; r.image_settings.file_format='PNG'; r.image_settings.color_mode='RGBA'; sc.view_settings.view_transform='AgX'
def shot(sc,w,h,back=(112,106,102)):
    sc.render.resolution_x=w; sc.render.resolution_y=h; sc.render.filepath='/tmp/_shot%d.png'%os.getpid(); bpy.ops.render.render(write_still=True); a=cv2.imread(sc.render.filepath,cv2.IMREAD_UNCHANGED).astype(np.float32); k=a[...,3:]/255; return (a[...,:3]*k+np.array(back)*(1-k)).astype(np.uint8),a[...,3]>127
def aim(cam,cd,d,c,dist,lens=70): d=Vector(d).normalized(); cam.location=Vector(c)+d*dist; cam.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler(); cd.lens=lens; cd.shift_x=cd.shift_y=0
def label(im,t): cv2.putText(im,t,(8,22),0,.6,(0,0,0),4,cv2.LINE_AA); cv2.putText(im,t,(8,22),0,.6,(255,255,255),1,cv2.LINE_AA); return im
def outline(m,w=2): return cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((w+1,w+1),np.uint8))>0
def main():
    """three processes at once: pictures through the cameras, touching parts, motions and colour versions"""
    part=next((a[7:] for a in sys.argv if a.startswith('--part=')),None)
    if not part:
        one='--only' in sys.argv; ps=[subprocess.Popen([sys.executable,os.path.abspath(__file__),*sys.argv[1:],'--part='+k],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for k in(['views'] if one else ['views','motion','rest'])]; bad=0
        for p in ps:
            o,e=p.communicate(); print('\n'.join(l for l in o.splitlines() if l.startswith('>')),flush=True)
            if p.returncode: bad=1; print(e[-1500:],file=sys.stderr)
        sys.exit(bad)
    sc,ms,arm=load(job+'/model.glb'); V,T=verts(ms); lo,hi=V.min(0),V.max(0); c=(lo+hi)/2; s=float(np.linalg.norm(hi-lo))
    if part=='motion': return motion(sc,ms,arm) if arm else None
    light(sc,c,s); cam,cd=camera(sc); setup(sc,8 if quick else 14); cd.clip_start=s*.01; cd.clip_end=s*40
    if part=='rest':
        if arm and not quick: actions(sc,ms,arm,cam,cd,c,s)
        if not quick: versions()
        return
    say('size x,y,z',np.round(hi-lo,3).tolist(),'lowest',round(float(lo[2]),4),'triangles',len(T),'file MB',round(os.path.getsize(job+'/model.glb')/1e6,1)); L=views(job,J); O=[]
    for v in L:
        r=view(v,sc,arm,cam,cd,len(L)>1)
        if r: O.append(r)
    if len(O)>1: say('all pictures: average miss %.1f px, outline overlap %.1f %%'%(np.mean([o[0] for o in O]),100*np.mean([o[1] for o in O if o[1]] or [0])))
    if '--only' in sys.argv: return
    P=[]; sc.cycles.samples=7
    for d,t in(((.45,-1,.16),'front'),((-1,-.45,.2),'its right'),((-.5,1,.25),'back'),((1,.12,.12),'its left')): aim(cam,cd,d,c,s*1.62); P.append(label(shot(sc,620,620)[0],t))
    cv2.imwrite(f'{job}/v{n}.jpg',np.vstack([np.hstack(P[:2]),np.hstack(P[2:])]),[1,90])
def view(v,sc,arm,cam,cd,many):
    """one reference picture: camera, outlines, close-ups. Returns (average miss in pixels, outline overlap)"""
    tag=v['tag']; at=f"[{v['name']}] " if many else ''; ref=cv2.imread(job+'/'+v['reference']) if v.get('reference') else None
    if v['unplaced']: say(at+'points without a 3D place (use place(name, point) in the script):',v['unplaced'])
    if ref is None or len(v['points'])<4: return
    if arm: pose(arm,json.load(open(job+'/'+v['pose'])) if v.get('pose') else {})
    H,W=ref.shape[:2]; best=match(v['points'],W,H)
    if not best: return say(at+'no camera fits the points')
    e,f,Rm,t,er=best; M=np.eye(4); M[:3,:3]=Rm.T@np.diag((1,-1,-1)); M[:3,3]=-Rm.T@t; cam.matrix_world=Matrix(M.tolist()); cd.sensor_width=36; cd.sensor_fit='HORIZONTAL' if W>=H else 'VERTICAL'; cd.sensor_height=36; cd.lens=f/max(W,H)*36; cd.shift_x=cd.shift_y=0
    say(at+'camera: average miss %.1f px, worst'%e,[(p['name'],round(float(x))) for p,x in sorted(zip(v['points'],er),key=lambda q:-q[1])[:4]]); lap=0
    im,ma=shot(sc,W,H); mk=cv2.imread(f'{job}/mask{tag}.png',0); mk=None if mk is None else mk>127; ov=(cv2.addWeighted(cv2.cvtColor(cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR),.6,np.zeros_like(ref),0,40)); ov[outline(ma)]=(60,60,255)
    if mk is not None: ov[outline(mk)]=(80,255,80); lap=(ma&mk).sum()/(ma|mk).sum(); say(at+'outline overlap with the picture: %.1f %%'%(100*lap))
    k=700/max(W,H); z=lambda a:cv2.resize(a,None,fx=k,fy=k,interpolation=cv2.INTER_AREA); cv2.imwrite(f'{job}/c{n}{tag}.jpg',np.hstack([label(z(ref),'picture '+at),label(z(im),'model'),label(z(ov),'green: picture  red: model')]),[1,90])
    D=v.get('details',[]); rows=[]; sc.cycles.samples=7
    if '--only' in sys.argv: q=sys.argv[sys.argv.index('--only')+1].split(','); D=[d for d in D if d['name'] in q]
    for d in ([] if quick and '--only' not in sys.argv else D):
        x0,y0,x1,y1=d['box']; w=max(x1-x0,y1-y0); cx,cy=(x0+x1)/2,(y0+y1)/2; w*=1.08; q=400; k=q/w   # the same square of both pictures
        sh=(cd.lens,cd.shift_x,cd.shift_y); cd.lens*=max(W,H)/w; cd.shift_x=(cx-W/2)/w; cd.shift_y=(H/2-cy)/w; fit=cd.sensor_fit; cd.sensor_fit='HORIZONTAL'; b,_=shot(sc,q,q); cd.sensor_fit=fit; cd.lens,cd.shift_x,cd.shift_y=sh
        A=np.array([[k,0,q/2-cx*k],[0,k,q/2-cy*k]]); a=cv2.warpAffine(ref,A,(q,q),flags=cv2.INTER_CUBIC,borderValue=(40,40,40)); g=lambda i:float(np.abs(cv2.Laplacian(cv2.GaussianBlur(cv2.cvtColor(i,cv2.COLOR_BGR2GRAY),(0,0),1.6),cv2.CV_32F)).mean()/max(20,i.std())); rt=g(b)/max(g(a),1e-6)
        rows.append(np.hstack([label(a,d['name']),label(b,'model, detail %.0f %%'%(100*rt))])); d['ratio']=rt
    for i in range(0,len(rows),6):
        p=rows[i:i+6]; p+= [np.zeros_like(rows[0])]*(-len(p)%2); cv2.imwrite(f'{job}/d{n}{tag}_{i//6+1}.jpg',np.vstack([np.hstack(p[j:j+2]) for j in range(0,len(p),2)]),[1,90])
    if rows: say(at+'least detail compared with the picture:',[(d['name'],'%.0f%%'%(100*d['ratio'])) for d in sorted(D,key=lambda d:d['ratio'])[:6]])
    if arm: pose(arm,{})
    sc.cycles.samples=8 if quick else 14; return float(e),float(lap)
def owners(ms):
    """strongest bone of every vertex"""
    W=[]
    for o in ms:
        g={x.index:x.name for x in o.vertex_groups}
        for v in o.data.vertices: W.append(g[max(v.groups,key=lambda x:x.weight).group] if len(v.groups) else '')
    return np.array(W)
def contacts(V,by,near):
    """pairs of bones whose parts cut into each other"""
    from mathutils.bvhtree import BVHTree
    tr={k:BVHTree.FromPolygons(V[u].tolist(),i.tolist()) for k,(u,i) in by.items()}; box={k:(V[u].min(0),V[u].max(0)) for k,(u,i) in by.items()}; r={}; ks=list(by)
    for i,a in enumerate(ks):
        for b in ks[i+1:]:
            if near(a,b) or (box[a][0]>box[b][1]).any() or (box[b][0]>box[a][1]).any(): continue
            x=len(tr[a].overlap(tr[b]))
            if x: r[a+' / '+b]=x
    return r
def motion(sc,ms,arm,K=10):
    """parts that only cut into each other while moving, and whether things held together stay together.
    job.json "holds": [{"name":..., "xyz": a point both bones carry in the rest pose (or its place(...) in the script), "bones": [a, b]}]"""
    for p in arm.pose.bones: p.matrix_basis.identity()
    if arm.animation_data: arm.animation_data.action=None
    bpy.context.view_layer.update(); V,T=verts(ms); W=owners(ms); tb=W[T[:,0]]; by={}
    for k in np.unique(tb):
        if k: u,i=np.unique(T[tb==k],return_inverse=True); by[k]=(u,i.reshape(-1,3))
    par={b.name:b.parent.name if b.parent else None for b in arm.data.bones}; near=lambda a,b:par[a]==b or par[b]==a or (par[a] and par[a]==par[b]); rest=contacts(V,by,near); PL=json.load(open(job+'/places.json')) if os.path.exists(job+'/places.json') else {}; H=[dict(h,xyz=PL.get(h['name'],h.get('xyz'))) for h in J.get('holds',[]) if h['name'] in PL or 'xyz' in h]; R0={b.name:b.matrix_local.copy() for b in arm.data.bones}
    ALL=dict(rest=rest,contacts={},drift={})
    if not arm.animation_data: arm.animation_data_create()
    for a in bpy.data.actions:
        for p in arm.pose.bones: p.matrix_basis.identity()
        arm.animation_data.action=a; arm.animation_data.action_slot=a.slots[0]; a0,a1=a.frame_range; worst={}; drift={h['name']:0. for h in H}
        for i in range(K):
            x=a0+(a1-a0)*i/K; sc.frame_set(int(x),subframe=x-int(x)); V,_=verts(ms)
            for k,n in contacts(V,by,near).items():
                if k not in rest and n>worst.get(k,(0,0))[0]: worst[k]=(n,round(100*i/K))
            for h in H: q=[arm.pose.bones[b].matrix@R0[b].inverted()@Vector(h['xyz']) for b in h['bones']]; drift[h['name']]=max(drift[h['name']],(q[0]-q[1]).length)
        for k,(n,t) in worst.items(): ALL['contacts'][k]=max(n,ALL['contacts'].get(k,0))
        for k,d in drift.items(): ALL['drift'][k]=max(d,ALL['drift'].get(k,0))
        say('action',a.name,'parts that newly cut into each other:',{k:f'{n} triangles at {t}%' for k,(n,t) in sorted(worst.items(),key=lambda z:-z[1][0])[:8]} or 'none',*(['| held points drift apart by up to (m)',{k:round(d,4) for k,d in drift.items()}] if H else []))
    json.dump(ALL,open(job+'/motion.json','w'))
def versions():
    """kN.jpg: the first version and every colour version side by side"""
    fs=[job+'/model.glb']+sorted(job+'/'+f for f in os.listdir(job) if f.startswith('model-') and f.endswith('.glb'))
    if len(fs)<2: return
    row=[]
    for f in fs:
        sc,ms,arm=load(f); V,T=verts(ms); lo,hi=V.min(0),V.max(0); s=float(np.linalg.norm(hi-lo)); light(sc,(lo+hi)/2,s); cam,cd=camera(sc); setup(sc,7); cd.clip_start=s*.01; cd.clip_end=s*40; aim(cam,cd,(.45,-1,.16),(lo+hi)/2,s*1.62); row.append(label(shot(sc,640,640)[0],os.path.basename(f)[:-4])); say('version',os.path.basename(f),'triangles',len(T),'size',np.round(hi-lo,3).tolist())
    cv2.imwrite(f'{job}/k{n}.jpg',np.hstack(row),[1,90])
def actions(sc,ms,arm,cam,cd,c,s,K=5):
    """aN.jpg: every action as a row of moments, with its lowest point (feet through the floor?) at each one"""
    rows=[]; sc.cycles.samples=6; aim(cam,cd,(.75,-1,.12),c,s*1.75)
    if not arm.animation_data: arm.animation_data_create()
    for a in bpy.data.actions:
        arm.animation_data.action=a; arm.animation_data.action_slot=a.slots[0]; a0,a1=a.frame_range; r=[]; low=[]; mv=0; V0=None
        for i in range(K):
            x=a0+(a1-a0)*i/K; sc.frame_set(int(x),subframe=x-int(x)); V,_=verts(ms); low.append(round(float(V[:,2].min()),3)); V0=V if V0 is None else V0; mv=max(mv,float(np.abs(V-V0).max())); r.append(label(shot(sc,330,330)[0],'%s %d%%'%(a.name,100*i/K)))
        rows.append(np.hstack(r)); say('action',a.name,'moves up to %.3f m,'%mv,'lowest points',low)
    if rows: cv2.imwrite(f'{job}/a{n}.jpg',np.vstack(rows),[1,90])
if __name__=='__main__': main()
