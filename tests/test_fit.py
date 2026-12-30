"""Does fit.py find slider values that are known? A small figure with three sliders is photographed by computer from two sides.
  python tests/test_fit.py"""
import os,sys,json,subprocess,tempfile
import numpy as np, cv2
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,HERE)
from kit import views
SCRIPT="""
from kit.scene import *
begin(); material('p','paint'); bones({'Root':(None,(0,0,0),(0,0,.3))})
h=slider('height',.7,1.4); w=slider('width',.7,1.4); a=slider('arm',.6,1.6)
with use(bone='Root'):
    box((0,0,.5*h),(.5*w,.3,1.*h),'p')
    for s,n in((1,'L'),(-1,'R')):
        box((s*(.25*w+.2*a),0,.9*h),(.4*a,.1,.1),'p')
        for k,z in(('top',1.),('mid',.5),('low',0.)): place(f'{k}.{n}',(s*.25*w,-.15,z*h)); place(f'{k}back.{n}',(s*.25*w,.15,z*h))
        place('hand.'+n,(s*(.25*w+.4*a),-.05,.9*h)); place('elbow.'+n,(s*(.25*w+.2*a),-.05,.9*h))
finish('T',{},size=1.)
"""
TRUE=dict(height=1.2,width=.85,arm=1.35); W=H=1000
def places(v):
    h,w,a=v['height'],v['width'],v['arm']; P={}
    for s,n in((1,'L'),(-1,'R')):
        for k,z in(('top',1.),('mid',.5),('low',0.)): P[f'{k}.{n}']=(s*.25*w,-.15,z*h); P[f'{k}back.{n}']=(s*.25*w,.15,z*h)
        P['hand.'+n]=(s*(.25*w+.4*a),-.05,.9*h); P['elbow.'+n]=(s*(.25*w+.2*a),-.05,.9*h)
    return P
def cam(yaw):
    c,s=np.cos(yaw),np.sin(yaw); R=np.array([[1,0,0],[0,0,-1],[0,1,0.]])@np.array([[c,s,0],[-s,c,0],[0,0,1]]); return np.r_[cv2.Rodrigues(R)[0].ravel(),R@-np.array((0,0,.6))+(0,0,5.),np.log(3000.)]
job=tempfile.mkdtemp(); rng=np.random.default_rng(1); P=places(TRUE); V=[]
for n,y in(('front',.05),('quarter',.6)):
    q=views.project(np.array(list(P.values())),cam(y),W,H)+rng.normal(0,1.,(len(P),2)); cv2.imwrite(f'{job}/{n}.jpg',np.zeros((H,W,3),np.uint8)); V.append(dict(name=n,reference=n+'.jpg',points=[dict(name=k,px=u.tolist()) for k,u in zip(P,q)]))
json.dump(dict(views=V),open(job+'/job.json','w')); open(job+'/s1.py','w').write(SCRIPT)
p=subprocess.run([sys.executable,HERE+'/fit.py',job],capture_output=True,text=True); print(p.stdout,p.stderr[-1500:]); F=json.load(open(job+'/fitted.json'))
# pictures have no scale, so only the proportions can be found
f=lambda v:np.array([v['width']/v['height'],v['arm']/v['height']]); print('proportions: true',f(TRUE).round(3),'found',f(F).round(3)); assert np.abs(f(F)/f(TRUE)-1).max()<.06,'too far off'; print('ok')
