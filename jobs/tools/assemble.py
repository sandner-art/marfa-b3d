"""python assemble.py BUILD_DIR OUT.glb kind   kind: bike | bike1 | soldier | rider   (bike1, rider: one mesh, one sheet; rider: seated)"""
import sys,os,re; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from glb import *; from seat import seat
SIZE=int(os.environ.get('SIZE','1024'))
MIX={'Hips':'Hips','Spine':'Spine','Spine1':'Spine1','Spine2':'Spine2','Neck':'Neck','Head':'Head','Shoulder':'Shoulder','Arm':'Arm','ForeArm':'ForeArm','Hand':'Hand','UpLeg':'UpLeg','Leg':'Leg','Foot':'Foot','ToeBase':'ToeBase'}
def mix(n):
    b,_,s=n.partition('.'); side={'L':'Left','R':'Right'}.get(s,'')
    m=re.fullmatch(r'Hand(Index|Middle|Thumb)(\d)',b); return 'mixamorig:'+(f'{side}Hand{m[1]}{m[2]}' if m else side+b)
ZB=dict(armour=dict(channel='R',color=[.335,.315,.245]),crates=dict(channel='G',color=[.245,.26,.175]),accents=dict(channel='B',color=[.345,.262,.185]))
ZS=dict(armour=dict(channel='R',color=[.30,.275,.215]),cloth=dict(channel='G',color=[.205,.205,.145]),leather=dict(channel='B',color=[.20,.165,.12]))
HINGES={'Bars':('turn the bars','y',[-32,32]),'PodF.L':('front pod, tilt','x',[-25,25]),'PodF.R':('front pod, tilt','x',[-25,25]),'PodR.L':('rear pod, tilt','x',[-25,25]),'PodR.R':('rear pod, tilt','x',[-25,25]),'DiscF.L':('front disc, tilt','x',[-18,18]),'DiscF.R':('front disc, tilt','x',[-18,18]),'DiscR.L':('rear disc, tilt','x',[-18,18]),'DiscR.R':('rear disc, tilt','x',[-18,18]),
 'Fin.L':('stabilizer, up +','z',[-25,60]),'Fin.R':('stabilizer, up -','z',[-60,25]),'FinTop.L':('upper crate fin','z',[-50,20]),'FinTop.R':('upper crate fin','z',[-20,50]),'FinLow.L':('lower crate fin','z',[-20,50]),'FinLow.R':('lower crate fin','z',[-50,20]),'Keel.L':('keel fin','z',[-50,20]),'Keel.R':('keel fin','z',[-20,50]),
 'Turbine':('big fan, spin','z',None),'TurbineB':('small fan, spin','z',None),'Nozzle':('petals, scale x and y',None,None),'LampHead':('floodlights, turn','y',None),'Sensor':('camera, turn','y',None),'DishYaw':('dish, turn','y',None),'DishTilt':('dish, tilt','x',[-50,35]),'Lid':('crate lid, open -','x',[-110,0]),'Gun.L':('gun, pitch','x',[-20,20]),'Gun.R':('gun, pitch','x',[-20,20]),'Whip.L':('antennas, sway','x',[-15,15])}
def main(src,out,kind):
    g=Glb(src+'/model.glb'); j=g.j; M=masks(Glb(src+'/model-Zones.glb'),Glb(src+'/model-Black.glb')); mods=json.load(open(src+'/modules.json')); bike=kind.startswith('bike'); pre='Bike_' if bike else 'Soldier_'; W,par=world(j); js=j['skins'][0]['joints']; nm=[j['nodes'][i]['name'] for i in js]
    G={n:W[i] for n,i in zip(nm,js)}; P0=None; seated=None
    if not bike: seated,info=seat(G); print({k:(v['arm'],v['leg']) for k,v in info.items()})
    def set_pose(S):
        for n,i in zip(nm,js): p=par.get(i); l=np.linalg.inv(S[j['nodes'][p]['name']] if p in js else W[p] if p is not None else np.eye(4))@S[n]; x=j['nodes'][i]; x['translation']=l[:3,3].tolist(); x['rotation']=quat(l); x.pop('scale',0); x.pop('matrix',0)
    extras=dict(zones=ZB if bike else ZS)
    if kind in('bike1','rider'):
        j.pop('animations',0); d=None
        if kind=='rider':
            IB=g.arr(j['skins'][0]['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1); D=np.stack([seated[n]@IB[a] for a,n in enumerate(nm)])
            def d(P,N,J,w): A=np.einsum('vk,vkij->vij',w,D[J]); return np.einsum('vij,vj->vi',A[:,:3,:3],P)+A[:,:3,3],np.einsum('vij,vj->vi',A[:,:3,:3],N)
            set_pose(seated); W2,_=world(j); ib=np.stack([np.linalg.inv(W2[i]) for i in js]); j['skins'][0]['inverseBindMatrices']=g.add(ib.transpose(0,2,1).reshape(-1,16).astype(np.float32),'MAT4')
        name='Hovercycle' if bike else 'Courier'; tri=single(g,name,keep_glass=bike,keep_marks=bike,deform=d,mask=M['A'],size=SIZE,extras=extras)
    else:
        for a,im in M.items():
            t=g.texture(g.add_image(im.resize((SIZE//2,)*2,Image.LANCZOS),f'{a}_ColourMask',png=True))
            for m in j['materials']:
                if m['name']=='Sheet_'+a: m['extras']=dict(colourMask=t,**extras); m['name']=f'Paint_{a}'
        shrink(g,SIZE); tri=0
        for im in j['images']:
            if im['name']=='Markings' and SIZE<2048: I=Image.open(io.BytesIO(g.view[im['bufferView']])).resize((512,)*2 if g.image(j['images'].index(im)).size[0]==g.image(j['images'].index(im)).size[1] else tuple(a//2 for a in g.image(j['images'].index(im)).size),Image.LANCZOS); f=io.BytesIO(); I.save(f,'PNG',optimize=True); im['bufferView']=g.put(f.getvalue())
        for x in j['nodes']:
            if 'mesh' in x and x['name'].startswith(pre): x['name']=x['name'][len(pre):]; k=x['name'].split('__')[0]; x['extras']=dict(part=k,slot=mods[k]['slot'],on=mods[k]['default'])
        if not bike:   # the seat as a clip, so that the same file rides too
            t=g.add(np.array([[0.],[1.]],np.float32),'SCALAR',mm=True); sm=[];ch=[]
            for n,i in zip(nm,js):
                p=par.get(i); l=np.linalg.inv(seated[j['nodes'][p]['name']] if p in js else W[p] if p is not None else np.eye(4))@seated[n]; q=np.array([quat(l)]*2,np.float32); ch.append(dict(sampler=len(sm),target=dict(node=i,path='rotation'))); sm.append(dict(input=t,output=g.add(q,'VEC4'),interpolation='LINEAR')); ch.append(dict(sampler=len(sm),target=dict(node=i,path='translation'))); sm.append(dict(input=t,output=g.add(np.array([l[:3,3]]*2,np.float32),'VEC3'),interpolation='LINEAR'))
            j.setdefault('animations',[]).append(dict(name='Ride',samplers=sm,channels=ch))
    for m in j['materials']:
        if m['name'].startswith(('Paint','Hovercycle_Paint','Courier_Paint')): m.pop('doubleSided',0)
    for x in j['nodes']:
        if not bike and x.get('name') in nm: x['name']=mix(x['name'])
    slots={}
    for k,m in mods.items(): slots.setdefault(m['slot'],[]).append(k)
    j['asset']['extras']=dict(parts=mods,slots=slots)
    if bike:
        low=min(W_[1] for W_ in [np.min([j['accessors'][p['attributes']['POSITION']]['min'] for m in j['meshes'] for p in m['primitives']],axis=0)]); gr=low-.35
        j['asset']['extras'].update(hinges={k:dict(what=a,axis=b,degrees=c) for k,(a,b,c) in HINGES.items() if k in nm},sits=dict(seat=[0,.335,-.30],grips=[.43,.502,.446],pegs=[.305,-.408,.03]),clio=dict(vehicle=dict(rider=dict(seat=[0,.345-gr,-.30],bars=[.43,.502-gr,.446],pegs=[.305,-.39-gr,-.0]))))
    n=g.save(out); tri=sum(j['accessors'][p['indices']]['count']//3 for m in j['meshes'] for p in m['primitives']); print(os.path.basename(out),'triangles',tri,'joints',len(js),'meshes',len(j['meshes']),'MB',round(n/1e6,2))
main(*sys.argv[1:4])
