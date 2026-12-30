"""Start from a finished model instead of an empty scene, and change models that are there already.

  b=base('old.glb')                              everything as it is: shapes, textures, joints, motions
  b=base('old.glb',only=['Arm_*'],mat='paint')   some of it, repainted with a material of this library
  b=base('scan.glb',mat='steel',target=20000)    a dense mesh: reduced, with the lost detail baked into the normals
  limb('UpperArm.L',length=1.2,thick=1.1)        change it; joints and everything further down the arm follow
  finish('New',b.actions())                      the old motions on the new proportions

base() can be mixed with new shapes in the same script and used several times (parts of different models)."""
import os,math,fnmatch
import numpy as np, bpy
from mathutils import Matrix
from . import scene
from .shape import *
from .shape import PIECES,RAWMATS,MARKS,AREAS,DECALS
hit=lambda name,pats:pats is None or any(fnmatch.fnmatch(name,p) for p in([pats] if isinstance(pats,str) else pats))
def _islands(T,co):
    """connected parts of a mesh whose corners were split at seams: (number of the part of every face)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    q=np.round(co/max(np.ptp(co,0).max(),1e-9)*2e5).astype(np.int64); _,w=np.unique(q,axis=0,return_inverse=True); w=w.ravel(); a=np.concatenate([w[list(f)][:-1] for f in T]); b=np.concatenate([w[list(f)][1:] for f in T]); n=w.max()+1
    l=connected_components(coo_matrix((np.ones(len(a)),(a,b)),(n,n)),directed=False)[1]; return l[w[[f[0] for f in T]]],w
class Base:
    def __init__(s): s.local={}; s.parts=[]; s.bones=[]; s.materials=[]
    def actions(s,only=None,hold=None):
        """{name: (function, frames)} for finish(). Every joint keeps its turn relative to its parent, so changed proportions still move.
        hold={'Hand.L':'Bars','Foot.L':None}: this bone stays fixed to the other one (None: to the ground) and its limb bends to reach it"""
        mine=set(s.bones)
        def make(L,N):
            def fn(t):
                x=t*N; i=min(int(x),N-1); u=x-i; D={}
                for n,(p,h,_) in scene.BONES.items():
                    if n not in mine: continue
                    if n not in L: D[n]=D.get(p,np.eye(4)) if p else np.eye(4); continue
                    A=L[n][i]*(1-u)+L[n][i+1]*u if u>1e-6 else L[n][i]
                    if u>1e-6: a,_,b=np.linalg.svd(A[:3,:3]); A=A.copy(); A[:3,:3]=a@b
                    D[n]=(D.get(p,np.eye(4)) if p else np.eye(4))@Tr(*h)@A@Tr(*-V(h))
                for e,to in (hold or {}).items():
                    low=scene.BONES[e][0]; up=scene.BONES[low][0]; q=scene.BONES[up][0]; Q=D.get(q,np.eye(4)); T=D[to] if to else np.eye(4); a,b=ik2(pivot(up),pivot(low),pivot(e),xf(np.linalg.inv(Q)@T,pivot(e)),_hinge(up,low,e)); was=np.linalg.inv(D[e]); D[up]=Q@a; D[low]=Q@b; D[e]=T
                    for n in below(e)[1:]: D[n]=T@was@D[n]
                return D
            return fn
        return {k:(make(L,N),N) for k,(L,N) in s.local.items() if hit(k,only)}
def base(path,only=None,skip=(),mat=None,target=None,rig=True,size=None,quads=True,prefix=''):
    """Adds the model in a GLB file to the current model, in the current frame of use(...).
    only, skip   names of its objects, * allowed          mat     None keeps its own textures; a material name repaints it;
    target       most triangles for everything taken                a dictionary {its material: new material or None} does both
    size         largest dimension in metres              rig     take bones, weights and motions along
    prefix       put before bone, object and motion names, needed when two models use the same ones"""
    if not os.path.exists(path): raise FileNotFoundError(path)
    old={k:set(getattr(bpy.data,k)) for k in('objects','actions','meshes','armatures')}; bpy.context.scene.render.fps=30; bpy.ops.import_scene.gltf(filepath=os.path.abspath(path)); obs=[o for o in bpy.data.objects if o not in old['objects']]; B=Base(); sc=bpy.context.scene
    arm=next((o for o in obs if o.type=='ARMATURE'),None) if rig else None; ms=[o for o in obs if o.type=='MESH' and 'Icosphere' not in o.name and hit(o.name,only) and not(skip and hit(o.name,skip))]
    if not ms: raise ValueError(f'{path}: no object matches; it has {[o.name for o in obs if o.type=="MESH"]}')
    if arm:
        if arm.animation_data: [arm.animation_data.nla_tracks.remove(t) for t in list(arm.animation_data.nla_tracks)]; arm.animation_data.action=None
        for p in arm.pose.bones: p.matrix_basis.identity()
    bpy.context.view_layer.update(); co={}
    for o in ms:
        a=np.empty(len(o.data.vertices)*3,np.float32); o.data.vertices.foreach_get('co',a); M=np.array(o.matrix_world); co[o.name]=a.reshape(-1,3).astype(float)@M[:3,:3].T+M[:3,3]
    A=np.concatenate(list(co.values())); k=size/np.ptp(A,0).max() if size else 1.; K=Sc(k,k,k); total=sum(sum(len(p.vertices)-2 for p in o.data.polygons) for o in ms); ratio=min(1,target/total) if target else 1; pre=lambda n:prefix+n; stamp=os.path.basename(path)
    if arm:
        MA=X.M@K@np.array(arm.matrix_world)
        for b in arm.data.bones:
            n=pre(b.name)
            if n in scene.BONES: raise ValueError(f'bone {n} is there already; give base(...) a prefix')
            scene.BONES[n]=(pre(b.parent.name) if b.parent else None,xf(MA,b.head_local),xf(MA,b.tail_local)); B.bones.append(n)
        if not arm.animation_data: arm.animation_data_create()
        W=np.array(arm.matrix_world); G=X.M@K@W; R0={b.name:G@np.array(b.matrix_local) for b in arm.data.bones}
        for act in [a for a in bpy.data.actions if a not in old['actions']]:
            for p in arm.pose.bones: p.matrix_basis.identity()
            arm.animation_data.action=act; arm.animation_data.action_slot=act.slots[0]; f0,f1=act.frame_range; N=max(1,int(round(f1-f0))); L={b.name:[] for b in arm.data.bones}
            for i in range(N+1):
                sc.frame_set(int(f0)+i); D={b.name:G@np.array(arm.pose.bones[b.name].matrix)@np.linalg.inv(R0[b.name]) for b in arm.data.bones}
                for b in arm.data.bones: h=V(scene.BONES[pre(b.name)][1]); L[b.name].append(Tr(*-h)@(np.linalg.inv(D[b.parent.name]) if b.parent else np.eye(4))@D[b.name]@Tr(*h))
            B.local[pre(act.name)]=({pre(n):l for n,l in L.items() if np.abs(np.array(l)-np.eye(4)).max()>1e-6},N)
        arm.animation_data.action=None
    for o in ms:
        m=o.data; F=[tuple(p.vertices) for p in m.polygons]; v=xf(K,co[o.name]); mi=np.array([p.material_index for p in m.polygons]); nr=np.array([c.vector[:] for c in m.corner_normals]); start=np.array([p.loop_start for p in m.polygons]); uv=np.empty(len(m.loops)*2,np.float32); lay=m.uv_layers.active
        if lay: lay.data.foreach_get('uv',uv); uv=uv.reshape(-1,2)
        NM=np.linalg.inv((X.M@K@np.array(o.matrix_world))[:3,:3]).T; names=[g.name for g in o.vertex_groups]; wt=[{pre(names[g.group]):g.weight for g in p.groups if g.weight>1e-4} for p in m.vertices] if arm else None
        for j in np.unique(mi):
            src=m.materials[j] if len(m.materials) else None; sn=src.name if src else 'none'; new=mat.get(sn) if isinstance(mat,dict) else mat; fs=np.flatnonzero(mi==j); sn not in B.materials and B.materials.append(sn)
            if isinstance(mat,dict) and new is None and '*' in mat: new=mat['*'] if sn not in mat else None
            if new is None and src is None: raise ValueError(f'{o.name} has no material of its own; give base(...) a mat')
            if new is None:   # keep its look: material, texture coordinates and normals stay
                nm=f'{stamp}:{sn}'; src.use_fake_user=True; scene.RAW[nm]=src; RAWMATS.add(nm)
                use_=np.unique(np.concatenate([F[f] for f in fs])); ix={a:i for i,a in enumerate(use_)}; q=[tuple(ix[a] for a in F[f]) for f in fs]; loops=[range(start[f],start[f]+len(F[f])) for f in fs]; w=[wt[a] for a in use_] if wt else None
                P=_add(v[use_],q,nm,w,o,pre,uv=[[tuple(uv[l]) for l in r] for r in loops] if lay else None); c=nr[np.concatenate([list(r) for r in loops])]@NM.T
                P['cn']=c/np.maximum(np.linalg.norm(c,axis=1),1e-12)[:,None]; B.parts.append(P)
                if np.linalg.det(X.M[:3,:3])<0: P.pop('cn')   # mirrored: corners run the other way round
                continue
            lab,weld=_islands([F[f] for f in fs],v); first={}; [first.setdefault(a,i) for i,a in enumerate(weld)]
            for l in np.unique(lab):
                g=fs[lab==l]; q=[tuple(dict.fromkeys(first[weld[a]] for a in F[f])) for f in g]; q=[f for f in q if len(f)>2]
                if not q: continue
                use_=np.unique(np.concatenate(q)); ix={a:i for i,a in enumerate(use_)}; q=[tuple(ix[a] for a in f) for f in q]; vv=v[use_]; w=[wt[a] for a in use_] if wt else None; hi=None; nt=sum(len(f)-2 for f in q)
                if ratio<1 and nt>60:
                    d=REDUCE_HOOK[0](vv,q,max(24,int(nt*ratio))); hi=(vv,q)
                    if w: from scipy.spatial import cKDTree; near=cKDTree(vv).query(d[0])[1]; w=[w[a] for a in near]
                    vv,q=d
                elif quads: q=_quads(vv,q)
                B.parts.append(_add(vv,q,new,w,o,pre,hi=hi))
    for k in('objects','actions','meshes','armatures'):
        for x in [x for x in getattr(bpy.data,k) if x not in old[k]]: getattr(bpy.data,k).remove(x)
    scene.log('base',stamp,len(B.parts),'parts,',sum(sum(len(f)-2 for f in p['f']) for p in B.parts),'of',total,'triangles,',len(B.bones),'bones, motions',list(B.local),'materials',B.materials); return B
def _add(v,f,mat,w,o,pre,**k):
    one={b for d in w for b in d} if w else set(); bone=next(iter(one)) if len(one)==1 else X.bone
    if len(one)<2: w=None
    with use(bone=bone,group=pre(o.name),mirror=False): P=piece(v,f,mat,w=w,orient=False,**k); P['old']=True; return P   # what came with the model is not reported as loose
def _quads(v,f):
    """joins pairs of triangles that are flat together, so that edges and unwrapping follow the form"""
    import bmesh
    bm=bmesh.new(); vs=[bm.verts.new(p) for p in v]
    for q in f:
        try: bm.faces.new([vs[i] for i in q])
        except ValueError: pass
    bm.verts.index_update(); bmesh.ops.join_triangles(bm,faces=bm.faces[:],angle_face_threshold=math.radians(8),angle_shape_threshold=math.radians(50)); r=[tuple(x.index for x in q.verts) for q in bm.faces]; bm.free(); return r

# ---------- changing what is there
def below(bone): L=[bone]; [L.append(n) for n,(p,_,_) in scene.BONES.items() if p in L and n not in L]; return L
def change(bone,M,rest='follow'):
    """Applies a 4x4 matrix (model space) to the parts and the joint of one bone. rest: 'follow' keeps the parts further down the
    chain in shape and shifts them with their joint, 'same' gives them the same matrix, 'stay' leaves them. Call it before bones move:
    motions from base(...).actions() adapt; your own motions must read the joints from pivot(name). mirror=True in use(...) does both sides"""
    if X.mirror and bone.endswith('.L'):
        m=np.diag((-1.,1,1,1))
        with use(mirror=False): change(bone,M,rest); change(swap(bone),m@M@m,rest)
        return
    if bone not in scene.BONES: raise ValueError(f'no bone {bone}; there are {list(scene.BONES)}')
    M=np.asarray(M,float); E={bone:M}
    for n in below(bone)[1:]:
        p,h,_=scene.BONES[n]
        E[n]=np.eye(4) if rest=='stay' else M if rest=='same' else (Tr(*(xf(E[p],h)-V(h))))
    for P in PIECES:
        if P['w']:
            if not any(b in E for d in P['w'] for b in d): continue
            T=np.array([sum(((E.get(b,np.eye(4)))*a for b,a in d.items()),np.zeros((4,4)))/max(sum(d.values()),1e-9) for d in P['w']]); P['v']=np.einsum('nij,nj->ni',T[:,:3,:3],P['v'])+T[:,:3,3]; P.pop('cn',None); P['hi']=None
        elif P['bone'] in E:
            T=E[P['bone']]; P['v']=xf(T,P['v'])
            if P['hi'] is not None: P['hi']=(xf(T,P['hi'][0]),P['hi'][1])
            if 'cn' in P: c=P['cn']@np.linalg.inv(T[:3,:3]); P['cn']=c/np.maximum(np.linalg.norm(c,axis=1),1e-12)[:,None]
    if DECALS: DECALS[:]=[(k,xf(E[b],o),nrm(np.linalg.inv(E[b][:3,:3]).T@n),w,E[b][:3,:3]@u,*r,g,b,a) if b in E else (k,o,n,w,u,*r,g,b,a) for k,o,n,w,u,*r,g,b,a in DECALS]
    if MARKS or AREAS: scene.log('note: grooves and patches made before change() stay where they were; call change() first')
    for n,T in E.items(): p,h,t=scene.BONES[n]; scene.BONES[n]=(p,xf(T,h),xf(T,t))
    for n,b in scene.PLACED.items():
        if b in E: scene.PLACES[n]=xf(E[b],scene.PLACES[n]).tolist()
def pivot(bone): return V(scene.BONES[bone][1])
def put(end,target):
    """Brings a hand or foot to a place by bending the two bones above it, like ik2, but for the resting model: after limb(...) made
    the arm longer, put('Hand.L',old) sets the hand back on the grip"""
    if X.mirror and end.endswith('.L'):
        with use(mirror=False): put(end,target); put(swap(end),V(target)*(-1,1,1))
        return
    low=scene.BONES[end][0]; up=scene.BONES[low][0]; a,b=ik2(pivot(up),pivot(low),pivot(end),target,_hinge(up,low,end)); d=V(target)-pivot(end); change(up,a,'stay'); change(low,b,'stay'); change(end,Tr(*d),'same')
def _hinge(up,low,end): n=np.cross(pivot(low)-pivot(up),pivot(end)-pivot(low)); return n if np.linalg.norm(n)>1e-6 else (1,0,0)
def limb(bone,length=1.,thick=1.,to=None):
    """longer or thicker along the bone, from its joint towards `to`: another bone, a direction 'x', 'y', 'z', or a point.
    Left out, it is the next joint, if there is just one"""
    h=pivot(bone); kids=[n for n,c in scene.BONES.items() if c[0]==bone]
    if to is None:
        if len(kids)!=1: raise ValueError(f'limb {bone}: say where it runs to, for example to="z" or one of its next joints {kids}')
        to=kids[0]
    d=nrm(np.eye(3)['xyz'.index(to)] if to in('x','y','z') else (pivot(to) if isinstance(to,str) else V(to))-h); S=np.eye(4); S[:3,:3]=thick*np.eye(3)+(length-thick)*np.outer(d,d); change(bone,about(h,S))
