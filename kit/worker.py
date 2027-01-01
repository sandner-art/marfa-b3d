"""One texture sheet, in a Blender process of its own: unwrap, bake the masks, paint, save. Run by kit.scene.
The slow bakes are kept (ATLAS_bake.npz) and used again as long as the shapes stay the same, so a change of colours
or marks only repaints. Colour versions (kit.scene.version) are painted from the same bakes.
usage: python worker.py job.pkl  ->  writes the pictures and job.out.pkl"""
import sys,os,pickle,math,time,shutil
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, bpy, cv2
from kit import paint
from kit.unwrap import unwrap
from kit.mesh import corner_normals, raw_mesh, link, activate, raster
T0=time.time(); J=pickle.load(open(sys.argv[1],'rb')); at=J['atlas']; S=J['size']; U=J['unit']; ps=J['pieces']; SPP=J['spp']; times={}
def lap(n): times[n]=round(time.time()-T0-sum(times.values()),1)
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; sc.render.engine='CYCLES'; sc.cycles.device='CPU'; sc.cycles.use_denoising=False; sc.cycles.max_bounces=0
# ----- unwrap
m=raw_mesh('bake',ps); o=link(bpy.data.objects.new('bake',m)); m.uv_layers.new(name='UVMap'); activate(o)
BF=f"{J['out']}/{at}_bake.npz"; KEEP=None
if os.path.exists(BF):
    z=np.load(BF,allow_pickle=False)
    if str(z['key'])==J['shape_key']: KEEP=z
if KEEP is None: ppm,islands,a2=unwrap(ps,S)
else:
    ppm,islands,a2=float(KEEP['ppm']),int(KEEP['islands']),float(KEEP['a2']); u=KEEP['uv'].astype(float); k=0
    for p in ps:
        p['uv']=[]
        for q in p['f']: p['uv'].append(u[k:k+len(q)]); k+=len(q)
m.uv_layers[0].data.foreach_set('uv',np.concatenate([np.concatenate(p['uv']) for p in ps]).astype(np.float32).ravel())
lap('unwrap')
# ----- bake
m.polygons.foreach_set('use_smooth',np.ones(len(m.polygons),bool)); m.normals_split_custom_set(np.concatenate([corner_normals(p) for p in ps]).tolist())
if J['occluders']: oc=link(bpy.data.objects.new('occ',raw_mesh('occ',J['occluders'])))
mt=bpy.data.materials.new('b'); mt.use_nodes=True; nt=mt.node_tree; nt.nodes.clear(); nn=nt.nodes.new; Lk=nt.links.new
def ao(dist,inside=False,local=False): a=nn('ShaderNodeAmbientOcclusion'); a.samples=8; a.inside=inside; a.only_local=local; a.inputs['Distance'].default_value=dist*U; return a.outputs['AO']
cc=nn('ShaderNodeCombineColor'); Lk(ao(.30),cc.inputs[0]); bw=nn('ShaderNodeBevel'); bw.samples=8; bw.inputs['Radius'].default_value=.017*U; ge=nn('ShaderNodeNewGeometry'); dt=nn('ShaderNodeVectorMath'); dt.operation='DOT_PRODUCT'; Lk(bw.outputs[0],dt.inputs[0]); Lk(ge.outputs['Normal'],dt.inputs[1]); Lk(dt.outputs['Value'],cc.inputs[1]); Lk(ao(.045),cc.inputs[2]); em=nn('ShaderNodeEmission'); Lk(cc.outputs[0],em.inputs[0]); om=nn('ShaderNodeOutputMaterial'); Lk(em.outputs[0],om.inputs[0])
bv=nn('ShaderNodeBevel'); bv.samples=8; bv.inputs['Radius'].default_value=J['round']*U; df=nn('ShaderNodeBsdfDiffuse'); Lk(bv.outputs[0],df.inputs['Normal'])
tx=nn('ShaderNodeTexImage'); nt.nodes.active=tx; m.materials.append(mt)
def bake(ob,kind,size,spp,high=None):
    im=bpy.data.images.new('t',size,size,float_buffer=True,alpha=True); im.colorspace_settings.name='Non-Color'; im.generated_color=(0,0,0,0); im.pixels.foreach_set(np.zeros(size*size*4,np.float32)); tx.image=im
    for l in list(om.inputs[0].links): nt.links.remove(l)
    Lk((em if kind=='EMIT' else df).outputs[0],om.inputs[0]); sc.cycles.samples=spp; activate(ob); kw={}
    if high: high.select_set(True); kw=dict(use_selected_to_active=True,cage_extrusion=J['cage']*U,max_ray_distance=J['cage']*3*U)
    bpy.ops.object.bake(type=kind,margin=3,use_clear=False,normal_space='TANGENT',**kw) if kind=='NORMAL' else bpy.ops.object.bake(type=kind,margin=3,use_clear=False,**kw)
    a=np.zeros(size*size*4,np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im); return a.reshape(size,size,4)
half=S//J['mask_div']
if KEEP is None:
  M=cv2.GaussianBlur(bake(o,'EMIT',half,SPP)[...,:3],(0,0),.8); M=cv2.resize(M,(S,S),interpolation=cv2.INTER_LINEAR); lap('masks')
  B=bake(o,'NORMAL',S,max(2,SPP//3))[...,:3]*2-1; lap('rounding')
else: M,B=KEEP['M'].astype(np.float32),KEEP['B'].astype(np.float32); lap('bakes reused')
hi=[p for p in ps if p.get('hi')]
if hi and KEEP is None:
    # dense forms: masks and normals are taken from the detailed version
    lo=link(bpy.data.objects.new('lo',raw_mesh('lo',hi))); lm=lo.data; l=lm.uv_layers.new(name='UVMap'); l.data.foreach_set('uv',np.concatenate([np.concatenate(p['uv']) for p in hi]).astype(np.float32).ravel()); lm.polygons.foreach_set('use_smooth',np.ones(len(lm.polygons),bool)); lm.normals_split_custom_set(np.concatenate([corner_normals(p) for p in hi]).tolist()); lm.materials.append(mt)
    dn=link(bpy.data.objects.new('hi',raw_mesh('hi',[dict(v=p['hi'][0],f=p['hi'][1]) for p in hi]))); dn.data.polygons.foreach_set('use_smooth',np.ones(len(dn.data.polygons),bool)); dn.data.materials.append(mt); o.hide_render=True; lo.hide_render=False
    A=bake(lo,'NORMAL',S,2,dn); q=A[...,3]>.5; B[q]=(A[...,:3]*2-1)[q]; lo.visible_shadow=lo.visible_diffuse=False; A=bake(lo,'EMIT',S,SPP,dn); q=A[...,3]>.5; M[q]=A[...,:3][q]; lap('dense forms')
if KEEP is None: np.savez(BF,key=J['shape_key'],uv=np.concatenate([np.concatenate(p['uv']) for p in ps]).astype(np.float64),ppm=ppm,islands=islands,a2=a2,M=M.astype(np.float16),B=B.astype(np.float16))
FL=np.zeros((S,S,3),np.float32) if any(m['pattern']=='strands' or m['follow'] for m in J['mats']) else None; P,N,ID,E,mask=raster(ps,S,J['ids'],FL)
for _,Mi,poly,mat,depth,facing,only in J['areas']:
    q=np.flatnonzero(mask.ravel() if only is None else (ID.ravel()==J['ids'].get(only,-9))); L=P.reshape(-1,3)[q]@Mi[:3,:3].T+Mi[:3,3]; nz=(N.reshape(-1,3)[q]@Mi[:3,:3].T)[:,2]; k=(abs(L[:,2])<depth)&(nz>facing)&(L[:,:2]>poly.min(0)).all(1)&(L[:,:2]<poly.max(0)).all(1); q=q[k]; L=L[k]; ins=np.zeros(len(q),bool)
    for a,b in zip(poly,np.roll(poly,-1,0)):
        if a[1]!=b[1]: ins^=((a[1]>L[:,1])!=(b[1]>L[:,1]))&(L[:,0]<(b[0]-a[0])*(L[:,1]-a[1])/(b[1]-a[1])+a[0])
    ID.ravel()[q[ins]]=J['ids'][mat]
flat_=[i for i,m in enumerate(J['mats']) if not m['round']]
if flat_: B[np.isin(ID,flat_)]=(0,0,1)
RELIEF=None; TINTS=[]
for s in J.get('stencils',()):
    if RELIEF is None: RELIEF=np.ones(ID.shape,np.float32)
    q=np.flatnonzero(mask.ravel() if s['only'] is None else (ID.ravel()==J['ids'].get(s['only'],-9)));
    if not len(q): continue
    p=P.reshape(-1,3)[q]; A=s['cam']; c=-np.linalg.solve(A[:,:3],A[:,3]); d=c-p; f=(N.reshape(-1,3)[q]*d).sum(1)/np.linalg.norm(d,axis=1); u=p@A[:,:3].T+A[:,3]; m=s['mask']; k=np.array(m.shape[1::-1])/np.array(s['size'],float); u=(u[:,:2]/u[:,2:])*k-.5
    w=cv2.remap(m,u[:,0].astype(np.float32).reshape(-1,1),u[:,1].astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR,borderValue=0).ravel() if len(q)<32000 else np.concatenate([cv2.remap(m,a[:,0].astype(np.float32).reshape(-1,1),a[:,1].astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR,borderValue=0).ravel() for a in np.array_split(u,len(q)//30000+1)])
    if s['tint']: t=np.zeros(ID.size,np.float32); t[q]=w*np.clip(f*3,0,1); TINTS.append((t.reshape(ID.shape),s['mat'])); continue
    i=(w>.12)&(f>s['facing'])&(u[:,0]>=0)&(u[:,1]>=0)&(u[:,0]<m.shape[1]-1)&(u[:,1]<m.shape[0]-1); ID.ravel()[q[i]]=J['ids'][s['mat']]; RELIEF.ravel()[q[i]]=np.clip(w[i],0,1)
lap('raster')
# ----- paint
if os.environ.get('KEEP_JOBS'): np.savez(sys.argv[1]+'.npz',P=P,N=N,ID=ID,M=M,E=E,B=B,ppm=ppm)
work=lambda mats:paint.compose(P,N,ID.copy(),mats,M[...,0].copy(),np.clip((1-M[...,1]-.012)*4.5,0,1)*np.clip((M[...,2]-.38)*3,0,1),M[...,2].copy(),E,J['marks'],ppm,U,J['seed'],RELIEF,[(t,mats[J['ids'][n]]['color']) for t,n in TINTS],FL)
col,orm,h,mask=work(J['mats'])
L=np.linalg.norm(B,axis=2); B=np.where(L[...,None]>.3,B/np.maximum(L,1e-6)[...,None],(0,0,1)).astype(np.float32); B[~mask]=(0,0,1)
nor=paint.blend_normals(B,paint.height_normal(h,mask,ID,ppm)); lap('paint')
def save(n,a,q=94): a=paint.dilate(a,mask); cv2.imwrite(f"{J['out']}/{at}_{n}.jpg",(np.clip(a[::-1,:,::-1],0,1)*255+.5).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,q,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
save('BaseColor',col); save('ORM',orm); save('Normal',nor*.5+.5,96); lap('save')
for name,mats in J['versions'].items():
    if repr(mats)==repr(J['mats']):
        for k in('BaseColor','ORM'): shutil.copy(f"{J['out']}/{at}_{k}.jpg",f"{J['out']}/{at}_{k}_{name}.jpg")
        continue
    c2,o2,_,_=work(mats); save('BaseColor_'+name,c2); save('ORM_'+name,o2); lap('version '+name)
pickle.dump(dict(uv=[p['uv'] for p in ps],ppm=ppm,use=float(a2),islands=islands,times=times,mean=dict(ao=float(M[...,0][mask].mean()),convex=float((M[...,1][mask]<.8).mean()))),open(sys.argv[1].replace('.pkl','.out.pkl'),'wb'))
