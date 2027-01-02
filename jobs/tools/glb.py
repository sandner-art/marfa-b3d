"""Small GLB reader and writer, and the last steps of the hovercycle and soldier: names, colour masks, texture sizes, one-mesh files."""
import json,struct,io,math
import numpy as np
from PIL import Image
CT={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}; NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
class Glb:
    def __init__(s,path):
        b=open(path,'rb').read(); n=struct.unpack('<I',b[12:16])[0]; s.j=json.loads(b[20:20+n]); o=20+n; s.bin=b[o+8:o+8+struct.unpack('<I',b[o:o+4])[0]]; s.view={i:s.bin[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']] for i,v in enumerate(s.j['bufferViews'])}
    def arr(s,i):
        a=s.j['accessors'][i]; v=s.j['bufferViews'][a['bufferView']]; assert not v.get('byteStride'); x=np.frombuffer(s.view[a['bufferView']],CT[a['componentType']],a['count']*NC[a['type']],a.get('byteOffset',0)).reshape(a['count'],-1)
        return x.astype(np.float32)/{5121:255,5123:65535}[a['componentType']] if a.get('normalized') else x
    def image(s,i): return Image.open(io.BytesIO(s.view[s.j['images'][i]['bufferView']]))
    def put(s,data,target=None):
        i=len(s.j['bufferViews']); s.j['bufferViews'].append(dict(buffer=0,byteLength=len(data),**({'target':target} if target else {}))); s.view[i]=data; return i
    def add(s,x,kind,target=None,mm=False):
        x=np.ascontiguousarray(x); c={np.dtype(v):k for k,v in CT.items()}[x.dtype]; a=dict(bufferView=s.put(x.tobytes(),target),componentType=c,count=len(x),type=kind)
        if mm: a['min']=x.min(0).reshape(-1).tolist(); a['max']=x.max(0).reshape(-1).tolist()
        s.j['accessors'].append(a); return len(s.j['accessors'])-1
    def add_image(s,im,name,q=88,png=False):
        f=io.BytesIO(); im.save(f,'PNG',optimize=True) if png else im.save(f,'JPEG',quality=q,subsampling=0 if q>90 else 2); s.j.setdefault('images',[]).append(dict(bufferView=s.put(f.getvalue()),mimeType='image/png' if png else 'image/jpeg',name=name)); return len(s.j['images'])-1
    def texture(s,img):
        s.j.setdefault('samplers',[]) or s.j['samplers'].append(dict(magFilter=9729,minFilter=9987)); s.j.setdefault('textures',[]).append(dict(source=img,sampler=0)); return len(s.j['textures'])-1
    def save(s,path):
        """writes only what is used"""
        j=s.j; used=set()
        ac=set(); 
        for m in j.get('meshes',[]):
            for p in m['primitives']: ac|=set(p['attributes'].values()); ac.add(p['indices'])
        for k in j.get('skins',[]): ac.add(k['inverseBindMatrices'])
        for a in j.get('animations',[]):
            for q in a['samplers']: ac|={q['input'],q['output']}
        ac=sorted(ac); am={a:i for i,a in enumerate(ac)}; j['accessors']=[j['accessors'][a] for a in ac]
        for m in j.get('meshes',[]):
            for p in m['primitives']: p['attributes']={k:am[v] for k,v in p['attributes'].items()}; p['indices']=am[p['indices']]
        for k in j.get('skins',[]): k['inverseBindMatrices']=am[k['inverseBindMatrices']]
        for a in j.get('animations',[]):
            for q in a['samplers']: q['input']=am[q['input']]; q['output']=am[q['output']]
        keep=sorted({a['bufferView'] for a in j['accessors']}|{i['bufferView'] for i in j.get('images',[])}); vm={v:i for i,v in enumerate(keep)}; out=b''; nv=[]
        for v in keep:
            d=s.view[v]; out+=b'\0'*(-len(out)%4); e={k:x for k,x in j['bufferViews'][v].items() if k=='target'}; nv.append(dict(buffer=0,byteOffset=len(out),byteLength=len(d),**e)); out+=d
        for a in j['accessors']: a['bufferView']=vm[a['bufferView']]
        for i in j.get('images',[]): i['bufferView']=vm[i['bufferView']]
        out+=b'\0'*(-len(out)%4); j['bufferViews']=nv; j['buffers']=[dict(byteLength=len(out))]; J=json.dumps(j,separators=(',',':')).encode(); J+=b' '*(-len(J)%4)
        open(path,'wb').write(struct.pack('<III',0x46546C67,2,28+len(J)+len(out))+struct.pack('<II',len(J),0x4E4F534A)+J+struct.pack('<II',len(out),0x004E4942)+out); return 28+len(J)+len(out)
lin=lambda x:np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def masks(zones,black):
    """R, G, B = how much of the first, second and third colour lies on every texel"""
    o={}
    for i,im in enumerate(zones.j['images']):
        if 'BaseColor' in im['name']:
            k=[a for a,b in enumerate(black.j['images']) if 'BaseColor' in b['name'] and b['name'].split('_')[0]==im['name'].split('_')[0]][0]; a=lin(np.asarray(zones.image(i).convert('RGB'),np.float32)/255); b=lin(np.asarray(black.image(k).convert('RGB'),np.float32)/255); o[im['name'].split('_')[0]]=Image.fromarray((np.clip((a-b)/.42,0,1)*255).astype(np.uint8))
    return o
def world(j):
    n=j['nodes']; par={c:i for i,x in enumerate(n) for c in x.get('children',[])}; W={}
    def loc(x):
        q=x.get('rotation',[0,0,0,1]); t=x.get('translation',[0,0,0]); s=x.get('scale',[1,1,1]); X,Y,Z,w=q; m=np.eye(4); m[:3,:3]=np.array([[1-2*(Y*Y+Z*Z),2*(X*Y-Z*w),2*(X*Z+Y*w)],[2*(X*Y+Z*w),1-2*(X*X+Z*Z),2*(Y*Z-X*w)],[2*(X*Z-Y*w),2*(Y*Z+X*w),1-2*(X*X+Y*Y)]])*np.array(s); m[:3,3]=t; return m
    def go(i):
        if i not in W: W[i]=(go(par[i]) if i in par else np.eye(4))@loc(n[i])
        return W[i]
    for i in range(len(n)): go(i)
    return W,par
def quat(m):
    m=m[:3,:3]/np.linalg.norm(m[:3,:3],axis=0); t=np.trace(m)
    if t>0: s=math.sqrt(t+1)*2; q=[(m[2,1]-m[1,2])/s,(m[0,2]-m[2,0])/s,(m[1,0]-m[0,1])/s,s/4]
    else:
        i=int(np.argmax(np.diag(m))); j,k=(i+1)%3,(i+2)%3; s=math.sqrt(1+m[i,i]-m[j,j]-m[k,k])*2; q=[0,0,0,0]; q[i]=s/4; q[j]=(m[j,i]+m[i,j])/s; q[k]=(m[k,i]+m[i,k])/s; q[3]=(m[k,j]-m[j,k])/s
    q=np.array(q); return (q/np.linalg.norm(q)).tolist()
def shrink(g,size,q=(86,86,90)):
    """all sheets to size x size, as JPEG"""
    for im in g.j['images']:
        n=im['name']
        if not any(k in n for k in('BaseColor','ORM','Normal')): continue
        I=Image.open(io.BytesIO(g.view[im['bufferView']])).convert('RGB')
        if I.size[0]!=size:
            I=I.resize((size,size),Image.LANCZOS)
            if 'Normal' in n: a=np.asarray(I,np.float32)/127.5-1; a/=np.maximum(np.linalg.norm(a,axis=2,keepdims=True),1e-6); I=Image.fromarray(((a+1)*127.5).round().astype(np.uint8))
        f=io.BytesIO(); I.save(f,'JPEG',quality=q[0] if 'Base' in n else q[1] if 'ORM' in n else q[2],subsampling=0 if 'Normal' in n else 2); g.view[g.put(f.getvalue())]=f.getvalue(); im['bufferView']=len(g.j['bufferViews'])-1; im['mimeType']='image/jpeg'
def glow_atlas(g):
    """all lights on one small picture, so that they are one material. Returns {material: uv -> uv}"""
    G=[i for i,m in enumerate(g.j['materials']) if m['name'].startswith('glow')]; T=64; n=max(1,math.ceil(math.sqrt(len(G)))); n=2**math.ceil(math.log2(n)); A=np.zeros((T*n,T*n,3),np.float32); f={}
    st=lambda m:m.get('extensions',{}).get('KHR_materials_emissive_strength',{}).get('emissiveStrength',1.); top=max([st(g.j['materials'][i]) for i in G]+[1.])
    for k,i in enumerate(G):
        m=g.j['materials'][i]; x,y=k%n,k//n; e=np.array(m.get('emissiveFactor',[0,0,0]))*st(m)/top
        if 'emissiveTexture' in m: c=lin(np.asarray(g.image(g.j['textures'][m['emissiveTexture']['index']]['source']).convert('RGB').resize((T,T),Image.LANCZOS),np.float32)/255)*e; f[i]=lambda uv,x=x,y=y:(np.clip(uv,.01,.99)*(T-2)+1+np.array([x,y])*T)/(T*n)
        else: c=np.ones((T,T,3))*e; f[i]=lambda uv,x=x,y=y:0*uv+(np.array([x,y])+.5)/n
        A[y*T:y*T+T,x*T:x*T+T]=c
    s=np.where(A<=.0031308,A*12.92,1.055*np.maximum(A,1e-9)**(1/2.4)-.055); return f,Image.fromarray((np.clip(s,0,1)*255).round().astype(np.uint8)),top
def single(g,name,keep_glass=True,keep_marks=True,deform=None,mask=None,size=1024,extras=None):
    """One skinned mesh: first the painted surface, then the lights, then markings and glass if wanted. deform(P,N,J,W)->P,N"""
    j=g.j; W,par=world(j); f,im,top=glow_atlas(g); grp={}
    for x in j['nodes']:
        if 'mesh' not in x: continue
        for p in j['meshes'][x['mesh']]['primitives']:
            m=j['materials'][p['material']]; n=m['name']; k='paint' if n.startswith('Sheet_') else 'glow' if n.startswith('glow') else 'marks' if n=='Markings' else 'glass'
            if (k=='glass' and not keep_glass) or (k=='marks' and not keep_marks): continue
            a=p['attributes']; uv=g.arr(a['TEXCOORD_0']); uv=f[p['material']](uv) if k=='glow' else uv; J=g.arr(a['JOINTS_0']).astype(np.uint16); w=g.arr(a['WEIGHTS_0']).astype(np.float32); grp.setdefault(k,[]).append((g.arr(a['POSITION']).astype(np.float32),g.arr(a['NORMAL']).astype(np.float32),uv.astype(np.float32),J,w/np.maximum(w.sum(1,keepdims=True),1e-9),g.arr(p['indices']).ravel().astype(np.int64),p['material']))
    prims=[]; mats=[]; tri=0
    for k in('paint','glow','marks','glass'):
        if k not in grp: continue
        q=grp[k]; o=np.cumsum([0]+[len(a[0]) for a in q]); P,N,U,J,w=[np.concatenate([a[i] for a in q]) for i in range(5)]; I=np.concatenate([a[5]+b for a,b in zip(q,o)]); J=np.where(w>0,J,0).astype(np.uint16)
        if deform: P,N=deform(P,N,J,w)
        tri+=len(I)//3; src=j['materials'][q[0][6]]
        if k=='paint':
            m=json.loads(json.dumps(src)); m['name']=name+'_Paint'; shrink(g,size)
            if mask: t=g.texture(g.add_image(mask.resize((size//2,)*2,Image.LANCZOS),name+'_ColourMask',png=True)); m['extras']=dict(colourMask=t,**(extras or {}))
        elif k=='glow': t=g.texture(g.add_image(im,name+'_Glow',png=True)); m=dict(name=name+'_Glow',emissiveFactor=[1,1,1],emissiveTexture=dict(index=t),pbrMetallicRoughness=dict(baseColorFactor=[0.02,0.02,0.02,1],metallicFactor=0,roughnessFactor=.4),**({'extensions':{'KHR_materials_emissive_strength':{'emissiveStrength':top}}} if top>1 else {}))
        else: m=json.loads(json.dumps(src)); m['name']=name+('_Marks' if k=='marks' else '_Glass')
        m.pop('doubleSided',None) if k!='glass' else None; mats.append(m); prims.append(dict(attributes=dict(POSITION=g.add(P.astype(np.float32),'VEC3',34962,True),NORMAL=g.add((N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-9)).astype(np.float32),'VEC3',34962),TEXCOORD_0=g.add(U,'VEC2',34962),JOINTS_0=g.add(J,'VEC4',34962),WEIGHTS_0=g.add(w.astype(np.float32),'VEC4',34962)),indices=g.add(I.astype(np.uint16 if len(P)<65535 else np.uint32).reshape(-1,1),'SCALAR',34963),material=len(mats)-1))
    # textures that are used
    j['materials']=mats; used=[]; 
    def walk(o):
        if isinstance(o,list): [walk(v) for v in o]
        if isinstance(o,dict):
            for k,v in o.items():
                if k.endswith('Texture') and isinstance(v,dict): used.append(v)
                else: walk(v)
    walk(mats); ids=sorted({u['index'] for u in used}|{m['extras']['colourMask'] for m in mats if 'colourMask' in m.get('extras',{})}); tm={a:i for i,a in enumerate(ids)}
    for u in used: u['index']=tm[u['index']]
    for m in mats:
        if 'colourMask' in m.get('extras',{}): m['extras']['colourMask']=tm[m['extras']['colourMask']]
    T=[j['textures'][a] for a in ids]; src=sorted({t['source'] for t in T}); sm={a:i for i,a in enumerate(src)}; j['textures']=[dict(t,source=sm[t['source']]) for t in T]; j['images']=[j['images'][a] for a in src]
    # nodes: the joints and one mesh
    old=j['nodes']; drop={i for i,x in enumerate(old) if 'mesh' in x}; keep=[i for i in range(len(old)) if i not in drop]; nm={a:i for i,a in enumerate(keep)}; N_=[]
    for i in keep:
        x=dict(old[i]); c=[nm[k] for k in x.get('children',[]) if k in nm]; x.pop('children',0); 
        if c: x['children']=c
        N_.append(x)
    j['skins']=[dict(j['skins'][0],joints=[nm[a] for a in j['skins'][0]['joints']],**({'skeleton':nm[j['skins'][0]['skeleton']]} if 'skeleton' in j['skins'][0] else {}))]; N_.append(dict(name=name,mesh=0,skin=0)); j['nodes']=N_; j['meshes']=[dict(name=name,primitives=prims)]
    ch={c for x in N_ for c in x.get('children',[])}; j['scenes']=[dict(name=name,nodes=[i for i in range(len(N_)) if i not in ch])]; j['scene']=0
    for a in j.get('animations',[]):
        a['channels']=[c for c in a['channels'] if c['target']['node'] in nm]
        for c in a['channels']: c['target']['node']=nm[c['target']['node']]
    return tri
