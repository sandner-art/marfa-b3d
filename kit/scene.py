"""From parts to a finished Blender scene: checks, texture sheets, materials, rig, animations."""
import os,sys,time,math,json,pickle,hashlib,subprocess
import numpy as np, bpy, bmesh
from mathutils import Matrix,Vector
from mathutils.bvhtree import BVHTree
from . import shape,paint,marks
from .shape import *
from .shape import PIECES,STACK,MARKS,AREAS,STENCILS,DECALS,RAWMATS,BEVEL_HOOK,REDUCE_HOOK
from .paint import material
from .mesh import link,activate,raw_mesh,corner_normals,face_normals
KIT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT=os.environ.get('JOB_DIR','.'); T0=time.time(); RAW={}; SHEETS={}; BONES={}; REPORT={}
def log(*a): print('[%.0fs]'%(time.time()-T0),*a,flush=True)
def begin():
    """empty scene, empty model, standard materials"""
    for c in (bpy.data.objects,bpy.data.meshes,bpy.data.armatures,bpy.data.actions,bpy.data.materials,bpy.data.images,bpy.data.node_groups):
        for x in list(c): c.remove(x)
    shape.clear(); paint.defaults(); marks.ITEMS.clear(); marks.RECTS.clear(); RAW.clear(); SHEETS.clear(); VERSIONS.clear(); BONES.clear(); PLACES.clear(); PLACED.clear(); SLIDERS.clear(); RAWMATS.clear(); RAWMATS.add('decal'); REPORT.clear()
PLACES={}; PLACED={}; SLIDERS={}
VALUES=json.loads(os.environ.get('SLIDERS') or '{}')
def slider(name,low,high,neutral=1.,label=None):
    """A measure that can be changed later without touching the script: arm=slider('arm length',.8,1.3). Returns its value.
    Use it for proportions, counts and positions; joints and motions should be computed from the same values, then every setting fits together"""
    SLIDERS[name]=dict(low=low,high=high,neutral=neutral,label=label or name); x=VALUES.get(name,neutral)
    if not min(low,high)<=x<=max(low,high): raise ValueError(f'slider {name}: {x} is outside {low} to {high}')
    return x
def place(name,p):
    """names a point of the model that can be found in a picture: the tip of an antenna, a corner, the centre of a lamp.
    It moves with use(...) and with every change of the script, so job.json only needs its pixel. A name ending in .L also makes .R inside mirror=True"""
    q=xf(X.M,p); PLACES[name]=q.tolist(); PLACED[name]=X.bone
    if X.mirror and name.endswith('.L'): PLACES[name[:-2]+'.R']=(q*(-1,1,1)).tolist(); PLACED[name[:-2]+'.R']=swap(X.bone)
    return V(p)
def _bevel(v,f,w,seg):
    bm=bmesh.new(); vs=[bm.verts.new(p) for p in v]
    for q in f: bm.faces.new([vs[i] for i in q])
    bm.normal_update(); E=[e for e in bm.edges if len(e.link_faces)==2 and e.calc_face_angle(0)>.33]
    r=bmesh.ops.bevel(bm,geom=E,offset=w,offset_type='OFFSET',segments=seg,profile=.5,affect='EDGES',clamp_overlap=True); nf=set(r['faces']); bmesh.ops.dissolve_degenerate(bm,dist=w*.01,edges=bm.edges[:]); nf={x for x in nf if x.is_valid}
    bm.verts.index_update(); V_=np.array([p.co[:] for p in bm.verts]); F=[tuple(p.index for p in x.verts) for x in bm.faces]; fl=[x in nf for x in bm.faces]; bm.free(); return V_,F,fl
def _reduce(v,f,target):
    o=link(bpy.data.objects.new('r',raw_mesh('r',[dict(v=v,f=f)]))); m=o.modifiers.new('d','DECIMATE'); m.ratio=min(1,target/len(f)); e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    r=np.array([p.co[:] for p in e.vertices]),[tuple(p.vertices) for p in e.polygons]; bpy.data.objects.remove(o); return r
BEVEL_HOOK[0]=_bevel; REDUCE_HOOK[0]=_reduce
def tris(): return sum(len(q)-2 for p in PIECES for q in p['f'])

# ---------- materials that stay outside the painted sheets
def _pbr(name,**v):
    m=bpy.data.materials.new(name); m.use_nodes=True; b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    for k,x in v.items(): b.inputs[k.replace('_',' ')].default_value=x
    return m,b
def _gltf(m,**links):
    g=bpy.data.node_groups.get('glTF Material Output')
    if not g:
        g=bpy.data.node_groups.new('glTF Material Output','ShaderNodeTree')
        for k in('Occlusion','Thickness'): s=g.interface.new_socket(k,in_out='INPUT',socket_type='NodeSocketFloat'); s.default_value=1. if k=='Occlusion' else 0.
    n=m.node_tree.nodes.new('ShaderNodeGroup'); n.node_tree=g
    for k,x in links.items():
        if hasattr(x,'links'): m.node_tree.links.new(x,n.inputs[k])
        else: n.inputs[k].default_value=x
def _tex(m,img): t=m.node_tree.nodes.new('ShaderNodeTexImage'); t.image=img; return t
def glass(name,color=(1,1,1),rough=.03,ior=1.45,thickness=0.,depth=1.,mode='clear',alpha=.3,coat=0.):
    """mode 'clear': real transmission; with thickness > 0 light is tinted by `color` over `depth` metres (liquids, thick glass).
    mode 'blend': plain see-through, for engines without transmission and for panes in front of other glass."""
    if mode=='blend': m,b=_pbr(name,Base_Color=(*color,1),Roughness=rough,IOR=ior,Alpha=alpha); m.surface_render_method='BLENDED'
    else:
        m,b=_pbr(name,Base_Color=(1,1,1,1) if thickness else (*color,1),Roughness=rough,IOR=ior,Transmission_Weight=1.)
        if thickness:
            a=m.node_tree.nodes.new('ShaderNodeVolumeAbsorption'); a.inputs['Color'].default_value=(*color,1); a.inputs['Density'].default_value=1/depth; m.node_tree.links.new(a.outputs[0],next(n for n in m.node_tree.nodes if n.type=='OUTPUT_MATERIAL').inputs['Volume']); _gltf(m,Thickness=float(thickness))
    b.inputs['Coat Weight'].default_value=coat; RAW[name]=m; RAWMATS.add(name); return name
def glow(name,color=(1,.5,.1),strength=3.,image=None,base=(.01,.01,.01)):
    """light-emitting surface; image: HxWx3 array (rows from the bottom) used with the uv given to piece(...)"""
    m,b=_pbr(name,Base_Color=(*base,1),Roughness=.4,Emission_Color=(*color,1),Emission_Strength=strength)
    if image is not None: m.node_tree.links.new(_tex(m,picture(name,image)).outputs[0],b.inputs['Emission Color'])
    RAW[name]=m; RAWMATS.add(name); return name
def sheet(name,**shader):
    """settings of a texture sheet: size=2048, and shader extras such as Coat_Weight=.6, Coat_Roughness=.1, Sheen_Weight=.3"""
    SHEETS.setdefault(name,{}).update(shader)
VERSIONS={}
def version(name,**changes):
    """another colour version of the same model, exported as model-NAME.glb: version('Desert',paint=dict(color=(.7,.6,.4)),lamp=dict(color=(1,.8,.2),strength=2)).
    Every material that should change is named with its new values: painted ones take the keys of material(), glow ones color, strength and image,
    glass ones color. Shapes, joints, actions, markings and relief stay the same. Relief keys (peel, grain, pattern...) are ignored."""
    bad=[k for k in changes if k not in paint.MATS and k not in RAW]
    if bad: raise ValueError(f'version {name}: no material called {bad}; there are {sorted(paint.MATS)+sorted(RAW)}')
    VERSIONS[name]=changes; return name
RELIEF=('peel','grain','brushed','cast','pattern','pscale','pdepth','lift','round','follow')
def show_version(name):
    """puts the pictures and light colours of a version (None: the first one) on the model"""
    ch=VERSIONS.get(name,{})
    for k,m in RAW.items():
        if k[0]=='@':
            for t in('BaseColor','ORM'):
                f=f'{OUT}/tex/{k[1:]}_{t}'+(f'_{name}' if name else '')+'.jpg'; old=f'{k[1:]}_{t}'
                nd=next(n for n in m.node_tree.nodes if n.type=='TEX_IMAGE' and n.label==t); im=bpy.data.images.load(f); im.name=old+(f'_{name}' if name else ''); im.pack(); nd.image=im
                if t=='ORM': im.colorspace_settings.name='Non-Color'
        elif k in ch:
            c=ch[k]; b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'); em=b.inputs['Emission Strength'].default_value>0 and (b.inputs['Emission Color'].is_linked or max(b.inputs['Emission Color'].default_value[:3])>0)
            if 'strength' in c: b.inputs['Emission Strength'].default_value=c['strength']
            if 'image' in c: b.inputs['Emission Color'].links[0].from_node.image=picture(k+'_'+name,c['image'])
            if 'color' in c:
                if em: b.inputs['Emission Color'].default_value=(*c['color'],1)
                else:
                    v=[n for n in m.node_tree.nodes if n.type=='VOLUME_ABSORPTION']; (v[0].inputs['Color'] if v else b.inputs['Base Color']).default_value=(*c['color'],1)
def picture(name,a,data=False):
    H,W=a.shape[:2]; im=bpy.data.images.new(name,W,H,alpha=a.shape[2]==4)
    if data: im.colorspace_settings.name='Non-Color'
    px=np.ones((H,W,4),np.float32); px[...,:a.shape[2]]=a; im.pixels.foreach_set(px.ravel()); im.update(); im.filepath_raw=f'{OUT}/tex/{name}.png'; im.file_format='PNG'; im.save(); im.pack(); return im

# ---------- checks on the parts
def lint(unit,gap=.004):
    """loose parts (touch nothing on the same bone) and parts without faces"""
    out=[]; by={}
    for i,p in enumerate(PIECES):
        if p['f'] and p['mat']!='decal' and not p['rev'] and p['w'] is None and not p.get('old'): by.setdefault(p['bone'],[]).append(i)
    for b,ix in by.items():
        if len(ix)<2: continue
        g=gap*unit; lo=np.array([PIECES[i]['v'].min(0)-g for i in ix]); hi=np.array([PIECES[i]['v'].max(0)+g for i in ix]); par=list(range(len(ix))); T={}
        def root(a):
            while par[a]!=a: par[a]=par[par[a]]; a=par[a]
            return a
        tree=lambda a:T.setdefault(a,BVHTree.FromPolygons(PIECES[ix[a]]['v'].tolist(),PIECES[ix[a]]['f']))
        for a in range(len(ix)):
            for c in np.flatnonzero(((lo[a]<=hi)&(hi[a]>=lo)).all(1)):
                if c<=a or root(a)==root(c): continue
                hit=bool(tree(a).overlap(tree(c)))
                if not hit:
                    s,t=(a,c) if len(PIECES[ix[a]]['v'])<len(PIECES[ix[c]]['v']) else (c,a); hit=any(tree(t).find_nearest(Vector(q),g*2)[0] is not None for q in PIECES[ix[s]]['v'][:80])
                if hit: par[root(a)]=root(c)
        grp={}
        for a in range(len(ix)): grp.setdefault(root(a),[]).append(ix[a])
        for m in sorted(grp.values(),key=len)[:-1]:
            v=np.concatenate([PIECES[i]['v'] for i in m]); out.append(dict(bone=b,parts=len(m),material=PIECES[m[0]]['mat'],centre=np.round(v.mean(0),3).tolist(),size=np.round(np.ptp(v,0),3).tolist()))
    REPORT['loose parts']=out
    for o in out[:14]: log('LOOSE',o)
    if len(out)>14: log('... and',len(out)-14,'more loose groups')
def cull(unit,rays=32):
    """removes faces buried in other parts of the same bone, so they cost neither triangles nor texture"""
    k=np.arange(rays)+.5; ct=1-k/rays*.97; ph=k*2.399963; st=np.sqrt(1-ct*ct); H=np.stack([st*np.cos(ph),st*np.sin(ph),ct],1); H=H[np.argsort(np.arange(rays)*7%rays)]; origins=set(STACK.values()); trees={}; kept={}; rem=0
    for b in {p['bone'] for p in PIECES}:
        q=[p for p in PIECES if p['bone']==b and p['mat'] not in RAWMATS and not p['w'] and p['f']]
        if q: vs=[];fs=[]; [(fs.extend([[i+len(vs) for i in f] for f in p['f']]),vs.extend(p['v'].tolist())) for p in q]; trees[b]=BVHTree.FromPolygons(vs,fs)
    for i,p in enumerate(PIECES):
        if p['src'] is not None or i in origins or p['mat'] in RAWMATS or p['w'] or not p['f'] or p['hi']: continue
        T=trees[p['bone']]; keep=[]; N,_=face_normals(p)
        for q,n in zip(p['f'],N):
            v=p['v'][list(q)]; c=v.mean(0); D=[Vector(d) for d in H@frame((0,0,0),n,(0.31,.2,.93))[:3,:3].T]; pts=[c]+[a*.9+c*.1 for a in v]
            if len(q)<9: pts+=[(a+b)*.46+c*.08 for a,b in zip(v,np.roll(v,-1,0))]
            keep.append(any(T.ray_cast(o,d)[0] is None for o in [Vector(s+n*.0015*unit) for s in pts] for d in D))
        if not all(keep): kept[i]=keep
    for i,p in enumerate(PIECES):
        k=kept.get(i) or (kept.get(p['src']) if p['rev'] else None)
        if k: rem+=sum(len(q)-2 for q,a in zip(p['f'],k) if not a); p['f']=[q for q,a in zip(p['f'],k) if a]; p['edge']=[q for q,a in zip(p['edge'],k) if a]; p['chart']=p.get('chart') and [q for q,a in zip(p['chart'],k) if a]; p.pop('cn',None)
    log('removed',rem,'buried triangles')

# ---------- texture sheets
def textures(unit,size,spp,round_,seed,budget):
    names=[a for a in dict.fromkeys(p['atlas'] for p in PIECES) if any(p['atlas']==a and p['src'] is None and p['mat'] not in RAWMATS and p['f'] for p in PIECES)]; mats=list(paint.MATS); os.makedirs(OUT+'/tex',exist_ok=True); jobs=[]
    solid=[p for p in PIECES if p['mat'] not in RAWMATS and p['f']]; slim=lambda p:dict(v=p['v'],f=p['f'])
    for at in names:
        ps=[p for p in solid if p['atlas']==at and p['src'] is None]; ids=set(map(id,ps)); ar=[a for a in AREAS if a[0]==at]; st=[a for a in STENCILS if a['atlas']==at]; used=sorted({p['mat'] for p in ps}|{a[3] for a in ar}|{a['mat'] for a in st}); s=SHEETS.get(at,{}); sz=s.get('size',size)
        J=dict(atlas=at,size=sz,unit=unit,spp=spp,round=round_,cage=.02,mask_div=s.get('mask_div',2),seed=seed+sum(map(ord,at)),out=OUT+'/tex',mats=[paint.MATS[m] for m in used],ids={m:i for i,m in enumerate(used)},marks=[m for m in MARKS if m[1]==at],areas=ar,stencils=st,
               pieces=[dict(slim(p),mat=p['mat'],edge=p['edge'],tag=p['tag'],hi=p['hi'],flow=p.get('flow'),chart=p.get('chart'),detail=p['detail'],sym=p.get('sym'),cos=p.get('cos')) for p in ps],occluders=[slim(p) for p in solid if id(p) not in ids])
        geo=dict(J,mats=0,ids=0,marks=0,areas=0,stencils=0,seed=0,out=0,pieces=[{k:v for k,v in p.items() if k not in('mat','flow')} for p in J['pieces']]); J['shape_key']=hashlib.sha1(pickle.dumps(geo)+b''.join(open(f'{KIT}/kit/{n}.py','rb').read() for n in('worker','mesh','unwrap'))).hexdigest()
        J['versions']={v:[dict(paint.MATS[m],**{a:b for a,b in c.get(m,{}).items() if a not in RELIEF}) for m in used] for v,c in VERSIONS.items()}
        raw=pickle.dumps(J); src=b''.join(open(f'{KIT}/kit/{n}.py','rb').read() for n in('paint','worker','mesh','unwrap')); h=hashlib.sha1(raw+src).hexdigest(); fn=f'{OUT}/tex/{at}.pkl'; jobs.append((at,ps,fn,h,raw))
    run=[]; todo=[]
    for j in jobs:
        ok=os.path.exists(j[2]+'.key') and open(j[2]+'.key').read()==j[3] and os.path.exists(j[2].replace('.pkl','.out.pkl')); 
        if ok: log('sheet',j[0],'unchanged, reused')
        else: todo.append(j)
    todo.sort(key=lambda j:-len(j[4])); par=int(os.environ.get('SHEETS_AT_ONCE','4'))
    def reap(wait):
        for r in list(run):
            if wait or r[1].poll() is not None:
                r[1].wait(); run.remove(r); at,_,fn,h,_=r[0]
                if r[1].returncode: raise RuntimeError(f'sheet {at} failed:\n'+open(fn+'.log').read()[-1800:])
                open(fn+'.key','w').write(h); os.environ.get('KEEP_JOBS') or os.remove(fn)
    env=dict(os.environ); 
    for j in todo:
        while len(run)>=par: reap(False); time.sleep(.1)
        open(j[2],'wb').write(j[4]); run.append((j,subprocess.Popen([sys.executable,KIT+'/kit/worker.py',j[2]],stdout=open(j[2]+'.log','w'),stderr=subprocess.STDOUT,env=env)))
    while run: reap(False); time.sleep(.1)
    REPORT['sheets']={}
    for at,ps,fn,_,_ in jobs:
        r=pickle.load(open(fn.replace('.pkl','.out.pkl'),'rb'))
        for p,u in zip(ps,r['uv']): p['uv']=[[tuple(map(float,a)) for a in q] for q in u]
        REPORT['sheets'][at]=dict(px_per_m=round(r['ppm']),filled=round(r['use'],2),islands=r['islands'],seconds=r['times']); log('sheet',at,REPORT['sheets'][at])
        s=SHEETS.get(at,{}); m,b=_pbr('Sheet_'+at,**{k:v for k,v in s.items() if k not in('size','mask_div')}); L=m.node_tree.links; N=m.node_tree.nodes; im={}
        for k in('BaseColor','ORM','Normal'): im[k]=bpy.data.images.load(f'{OUT}/tex/{at}_{k}.jpg'); im[k].name=f'{at}_{k}'; im[k].pack()
        im['ORM'].colorspace_settings.name=im['Normal'].colorspace_settings.name='Non-Color'
        tb=_tex(m,im['BaseColor']); tb.label='BaseColor'; L.new(tb.outputs[0],b.inputs['Base Color']); sp=N.new('ShaderNodeSeparateColor'); to=_tex(m,im['ORM']); to.label='ORM'; L.new(to.outputs[0],sp.inputs[0]); L.new(sp.outputs[1],b.inputs['Roughness']); L.new(sp.outputs[2],b.inputs['Metallic']); _gltf(m,Occlusion=sp.outputs[0])
        nm=N.new('ShaderNodeNormalMap'); L.new(_tex(m,im['Normal']).outputs[0],nm.inputs['Color']); L.new(nm.outputs[0],b.inputs['Normal']); RAW['@'+at]=m

# ---------- rig and animation
def bones(d):
    """{name: (parent or None, head, tail)}; parents may come in any order"""
    BONES.clear(); left=dict(d)
    while left:
        n=[k for k,v in left.items() if v[0] is None or v[0] in BONES]
        if not n: raise ValueError(f'bones without a parent: {list(left)}')
        for k in n: BONES[k]=left.pop(k)
def _rig(name):
    a=bpy.data.armatures.new(name); o=link(bpy.data.objects.new(name,a)); activate(o); bpy.ops.object.mode_set(mode='EDIT')
    for n,(p,h,t) in BONES.items():
        b=a.edit_bones.new(n); b.head=V(h); b.tail=V(t)
        if p: b.parent=a.edit_bones[p]
    bpy.ops.object.mode_set(mode='OBJECT'); return o
def _objects(rig,name):
    for g in dict.fromkeys(p['group'] for p in PIECES):
        ps=[p for p in PIECES if p['group']==g and p['f']]; keys=[];mi=[];uv=[];nr=[]
        if not ps: continue
        m=raw_mesh(g,ps)
        for p in ps:
            k=p['mat'] if p['mat'] in RAWMATS or '@'+p['atlas'] not in RAW else '@'+p['atlas']
            if k not in keys: keys.append(k)
            mi+=[keys.index(k)]*len(p['f']); u=p['uv']
            if p['src'] is not None and p['mat'] not in RAWMATS: u=PIECES[p['src']]['uv']; u=[a[::-1] for a in u] if p['rev'] and u else u
            if u is None: u=[[(0,0)]*len(q) for q in p['f']]
            assert len(u)==len(p['f']),f'uv does not fit part in {g}'
            for a in u: uv+=list(a)
            nr.append(corner_normals(p))
        for k in keys:
            if k not in RAW: q=paint.MATS[k]; RAW[k],_=_pbr(k,Base_Color=(*[c**2.2 for c in q['color']],1),Roughness=q['rough'],Metallic=q['metal']*.6)
            m.materials.append(RAW[k])
        m.polygons.foreach_set('material_index',np.array(mi,np.int32)); m.polygons.foreach_set('use_smooth',np.ones(len(mi),bool)); m.uv_layers.new(name='UVMap').data.foreach_set('uv',np.array(uv,np.float32).ravel()); m.normals_split_custom_set(np.concatenate(nr).tolist()); m.update(); o=link(bpy.data.objects.new(f'{name}_{g}',m))
        if not rig: continue
        vg={};k=0; get=lambda b:vg.get(b) or vg.setdefault(b,o.vertex_groups.new(name=b))
        for p in ps:
            if p['w']:
                for i,d in enumerate(p['w']):
                    for b,w in d.items():
                        if w>1e-4: get(b).add([k+i],w,'REPLACE')
            else: get(p['bone']).add(list(range(k,k+len(p['v']))),1.,'REPLACE')
            k+=len(p['v'])
        lost=set(vg)-set(BONES)
        if lost: raise ValueError(f'parts on bones that do not exist: {sorted(lost)}')
        o.parent=rig; o.modifiers.new('Armature','ARMATURE').object=rig
def _animate(rig,acts,fps):
    bpy.context.scene.render.fps=fps; bpy.context.view_layer.update(); rest={n:np.array(rig.data.bones[n].matrix_local) for n in BONES}; ri={n:np.linalg.inv(m) for n,m in rest.items()}; rig.animation_data_create(); I=np.eye(4)
    for pb in rig.pose.bones: pb.rotation_mode='QUATERNION'
    for name,(fn,N) in acts.items():
        act=bpy.data.actions.new(name); act.use_fake_user=True; rig.animation_data.action=act; K={n:[] for n in BONES}
        for f in range(N+1):
            D0=fn(f/N if f<N else 0.); D={}; bad=[n for n in D0 if n not in BONES]
            if bad: raise ValueError(f'action {name}: these are not bones: {bad[:8]}. An action returns {{bone name: 4x4 matrix}}')
            for n,(p,_,_) in BONES.items():
                D[n]=np.asarray(D0[n]) if n in D0 else (D[p] if p else I); M=ri[n]@(np.linalg.inv(D[p]) if p else I)@D[n]@rest[n]; l,q,s=Matrix(M.tolist()).decompose()
                if K[n] and Vector(K[n][-1][1]).dot(Vector(q))<0: q.negate()
                K[n].append((l[:],q[:],s[:]))
        for n,k in K.items():
            for ch,i,rest_ in(('location',0,(0,0,0)),('rotation_quaternion',1,(1,0,0,0)),('scale',2,(1,1,1))):
                A=np.array([x[i] for x in k])
                if np.abs(A-np.array(rest_)).max()<1e-6: A=A[[0,-1]]; fr=[1,N+1]
                else: fr=range(1,N+2)
                pb=rig.pose.bones[n]
                for x,f in zip(A,fr): setattr(pb,ch,x); pb.keyframe_insert(ch,frame=f,group=n)
        act.use_frame_range=True; act.frame_start=1; act.frame_end=N+1; act.use_cyclic=True
        mv=[n for n,k in K.items() if any(np.abs(np.array([x[i] for x in k])-np.array(k[0][i])).max()>1e-4 for i in range(3))]; REPORT.setdefault('actions',{})[name]=dict(frames=N,moving=len(mv))
        log('animation',name,N,'frames,',len(mv),'of',len(BONES),'bones move'+('' if mv else ' - NOTHING MOVES'))
    a=bpy.data.actions[next(iter(acts))]; rig.animation_data.action=a; rig.animation_data.action_slot=a.slots[0]; bpy.context.scene.frame_set(1)

def finish(name,acts=None,size=None,textures_=None,sheet_size=2048,samples=5,rounding=.007,wear_marks=.5,seed=1,check_pose=None,max_tris=None,fps=30):
    """Checks the parts, paints the sheets and builds the scene. size: largest dimension in metres (measured if left out).
    acts: {name: (fn(t)->{bone: 4x4 matrix}, frames)}. QUICK=1 in the environment (or textures_=False) skips the textures."""
    P=np.concatenate([p['v'] for p in PIECES]); unit=(size or float(np.ptp(P,0).max()))/5; quick=textures_ is False or (textures_ is None and os.environ.get('QUICK')=='1')
    bad=[k for k in VALUES if k not in SLIDERS]
    if bad: raise ValueError(f'no slider called {bad}; there are {list(SLIDERS)}')
    REPORT['sliders']={k:dict(v,value=VALUES.get(k,v['neutral'])) for k,v in SLIDERS.items()}
    if PLACES: json.dump(PLACES,open(OUT+'/places.json','w'),indent=1)
    elif os.path.exists(OUT+'/places.json'): os.remove(OUT+'/places.json')
    if os.environ.get('PLACES_ONLY')=='1': return
    log(len(PIECES),'parts,',tris(),'triangles, unit',round(unit,4)); lint(unit)
    if DECALS: im=marks.marking_sheet(wear=wear_marks); marks.project(unit,log); os.makedirs(OUT+'/tex',exist_ok=True); m,b=_pbr('Markings',Roughness=.6); t=_tex(m,picture('Markings',im)); m.node_tree.links.new(t.outputs[0],b.inputs['Base Color']); m.node_tree.links.new(t.outputs[1],b.inputs['Alpha']); m.surface_render_method='BLENDED'; RAW['decal']=m
    seen=[i for i,p in enumerate(PIECES) if p['f'] and p['tag']!='bolt' and p['mat']!='decal' and not p['rev']]; cull(unit)
    gone=[dict(material=PIECES[i]['mat'],bone=PIECES[i]['bone'],centre=np.round(PIECES[i]['v'].mean(0),3).tolist()) for i in seen if not PIECES[i]['f']]; REPORT['hidden parts']=gone
    for o in gone[:10]: log('HIDDEN completely inside other parts',o)
    if len(gone)>10: log('... and',len(gone)-10,'more hidden parts')
    n=tris(); log(n,'triangles after clean-up'); REPORT['triangles']=n
    if max_tris and n>max_tris: log(f'OVER BUDGET: {n} of {max_tris} triangles'); by={}; [by.__setitem__(p['group'],by.get(p['group'],0)+sum(len(q)-2 for q in p['f'])) for p in PIECES]; log(by)
    if not quick: textures(unit,sheet_size,samples,rounding,seed,None)
    if check_pose:   # the pose of the picture, only for the comparison pictures
        json.dump({k:np.asarray(v).tolist() for k,v in check_pose.items()},open(OUT+'/pose.json','w'))
    rig=_rig(name+'_Rig') if BONES else None; _objects(rig,name)
    if acts: _animate(rig,acts,fps)
    log('scene ready'); return rig
