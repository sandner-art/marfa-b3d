# neutral sample: a lamp, a jar with liquid, a lumpy organ-like blob, a bone ring, tubes - only to test the materials
from kit.scene import *
from kit.marks import *
begin(); bones({'Root':(None,(0,0,0),(0,0,.3))})
glass('jar',(.55,.93,.95),.02,1.38,thickness=.5,depth=.9); glass('pane',(1,1,1),.02,1.45); glow('light',(.2,1.,.9),6.); material('gold','bright',color=(.95,.75,.40))
box((0,0,.05),(1.6,1.2,.1),'paint',.012); lathe((-.35,0,.1),(0,0,1),[(0,.36),(.08,.36),(.1,.33),(.1,.2)],'steel',32); joint((.5,0,.1),(0,0,1),.2,.12); hazard('hz'); decal('hz',(0,-.7,.05),(0,-1,0),.5)
patch(frame((.45,-.3,.1),(0,0,1)),cpoly(.5,.25,.03),'leather' if 'leather' in paint.MATS else material('leather','rubber',pattern='leather',pscale=.03),only='paint')
lathe((-.35,0,.12),(0,0,1),[(0,.0001),(0,.28),(.02,.3),(.7,.3),(.85,.2),(.9,.0001)],'jar',40,tag='soft')
def blob(p):
    q=p-np.array((-.35,0,.6)); r=np.linalg.norm(q*np.array((1,1,1.25)),axis=1); w=q+.03*np.sin(q[:,[1,2,0]]*19); return r-.17+.016*np.abs(np.sin(w[:,0]*42)+np.sin(w[:,1]*42)+np.sin(w[:,2]*42))-.012
with use(atlas='flesh'):
    surface_mesh(blob,(-.6,-.25,.4),(-.1,.25,.8),.022,'tissue',target=2400,hi_step=.006,tag='soft')
    for i in range(5): lathe((-.35,0,.2+i*.045),(0,0,1),[(0,.03),(.008,.045),(.028,.045),(.036,.03)],'bone',14)
sheet('flesh',size=1024,Coat_Weight=.7,Coat_Roughness=.12)
lathe((-.35,0,.395),(0,0,1),[(0,.05),(.02,.06),(.04,.05)],'light',20)
for x,m in((.35,'bright'),(.5,'copper'),(.65,'rubber'),(.2,'gold')): lathe((x,.35,.1),(0,0,1),[(0,.0001),(0,.06),(.12,.07),(.2,.03),(.22,.0001)],m,24,tag='soft')
version('Blue',paint=dict(color=(.2,.3,.6)),light=dict(color=(1,.3,.1)))
finish('Sample',size=2.,sheet_size=2048)
