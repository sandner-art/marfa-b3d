# How to build with the harness

You write one Python script, `jobs/NAME/s1.py`, and run `python forge.py jobs/NAME`. A better version goes in `s2.py`, and so on. Every script is complete: it starts with `begin()`, makes the whole model and ends with `finish(...)`.
Units are metres, Z is up, the front looks towards -Y (this becomes +Z in the GLB). Left (`.L`) is +X.

## Order of work
1. **Study the picture.** Put it in `jobs/NAME/ref.jpg` and write `job.json` (below). `python picture.py study jobs/NAME` writes the picture with a ruler (`study_0.jpg`), and enlargements of the most detailed spots, found by code. Look at all of them. `picture.py zoom jobs/NAME x0 y0 x1 y1` enlarges any other area.
2. **List the details.** Give every distinct feature a name and a box in `details`. `picture.py cover jobs/NAME` tells which detailed spots are in no box yet. This list is what the close-up check works through.
3. **Outlines.** For a side view, name outlines in `outlines`; `picture.py trace` moves them onto the real edges.
4. **Shape first.** `forge.py jobs/NAME --quick` (seconds, no textures). Put 6 to 12 `points` in job.json: places you know in 3D on the model and in pixels in the picture. The picture and the model are then shown through the same camera with both outlines on top of each other (`cN.jpg`). Correct the proportions until they agree.
5. **Details and materials.** Full run. Go through the close-ups `dN_K.jpg`, picture left and model right. The figure compares fine contrast; low means something is missing or too plain. It cannot tell whether the detail is the right one, so look.
6. **Actions.** `aN.jpg` shows moments of each one. The log says how far it moves, its lowest point, and which parts newly cut into each other and when. If things must stay together (a hand on a grip, a rider on a seat), list them in `holds` and the log says how far they drift apart.
7. Read the log: loose parts, markings over an edge, buried triangles, budget. Fix what matters.

## job.json
`reference` file; `subject` [x0,y0,x1,y1]; `subject_outline` list of polygons round the subject (use it when the background is busy); `points` [{name, xyz, px}]; `details` [{name, box}]; `outlines` {name: [[x,y],...]}; `holds` [{name, xyz, bones: [a, b]}], a point that both bones carry in the rest pose; `pose` "pose.json" if the picture shows another pose than the rest pose (give that pose to `finish(check_pose=)`).

## Script
```python
from kit.scene import *          # shapes, rig maths, materials, finish
from kit.marks import *          # markings
begin()
bones({'Root':(None,(0,0,0),(0,0,.3)), 'Arm.L':('Root',head,tail), ...})   # head = pivot
material('paint',color=(.6,.25,.05)); material('door','paint',wear=1.)
with use(bone='Arm.L',group='Arm_L',atlas='B',mirror=True):                 # mirror also makes the .R side
    box(...); lathe(...)
finish('Name',{'Walk':(walk,36)},size=4.,max_tris=80000)
```
`use(M, bone=, group=, atlas=, mirror=, detail=)`: M is a 4x4 matrix, nested ones multiply. `group` = object, `atlas` = texture sheet (2048 px each; spread large models over 3 to 6 sheets; a mirrored side shares its texture).

### Shapes (`mat` = material name; `bevel` = real bevel, small edges are rounded in the normal map anyway)
- `box(c,size,mat,bevel,ch=corner cut,axis=)`, `prism(axis,outline,[(pos,inset),...],mat,bevel)`, `cpoly(w,h,corner,cx,cy)`, `loft(loops,mat)`, `plate(F,outline,t,mat,bevel,bolts=)`
- `lathe(origin,dir,[(along,radius),...],mat,n)`, `cyl(a,b,r,mat,n)`, `disc`, `tube(points,r,mat,n,fil=bend radius,bones=)`, `helix(a,b,R,r,turns)`
- `bolt`, `bolts`, `ring(o,d,r,k,rb)`, `joint(o,d,r,h)`, `vent(outline,depth)`, `latch(h)`, `handle(a,b,out,h,r)`: a latch stands on local +Z; a vent is a box that reaches from 0 down to -depth with its opening at 0, so on a closed body place it a little in front of the surface, `use(frame(o+n*.04,n))`, or its slats vanish inside
- `surface_mesh(fn,lo,hi,step,mat,target=triangles,hi_step=)`: organic forms from a distance function; a dense version is baked into the normals
- `mark(kind,points,normal,width)`: kinds groove, slot, gouge, dent, weld; costs no triangles
- `patch(F,outline,mat,only=)`: another material inside an outline on the surface below
- `kit.relief`: half bodies from traced side-view outlines (the comments in `kit/relief.py` explain it)
- Every shape takes `sharp=degrees` (edges above it stay crisp) and `tag='soft'` (all smooth). Outlines run counter-clockwise; faces are turned outwards by themselves.

### Materials
`material(name, like, color=, rough=, metal=, wear=, chips=, rust=, dirt=, dust=, scratch=, streaks=, pattern=, pscale=, ...)`. Ready: paint, steel, bright, black, rubber, heat (blued exhaust), copper, grille, tissue, bone. Patterns: grille, knurl, ribs, leather, weave, veins. See `kit/paint.py` for all keys.
- `glass(name,color,rough,ior,thickness=,depth=)`: real transmission; `mode='blend'` for a plain see-through pane. **Liquid in a tank:** one closed glass surface with thickness and tint, and opaque things inside it. Do not put glass inside glass, most engines cannot show it.
- `glow(name,color,strength,image)`: lamps and screens.
- `sheet(atlas,size=,Coat_Weight=,Coat_Roughness=)`: a wet or lacquered sheet. Keep moist tissue on a sheet of its own.

### Colour versions
`version('Desert', paint=dict(color=(.7,.6,.4)), lamp=dict(color=(1,.8,.2)))` before `finish(...)` exports `model-Desert.glb` beside `model.glb`: same shapes, joints, actions and markings, other colours. Name every material that changes; a material made with `like` does not follow its parent. So give parts that may get another colour later their own material from the start. `kN.jpg` shows all versions side by side. Baked masks are kept while the shapes stay the same, so later colour changes only repaint.

### Markings
`text_mark(name,lines,color,...)`, `hazard(name)`, `warning(name)`, `symbol(name,...)` make them; `decal(name,point,normal,width,grid=)` puts one on the surface below, `grid=2` or more on curved parts.

### Movement
An action is `fn(t)` for t from 0 to 1, returning `{bone: 4x4 matrix in model space}`; bones left out follow their parent. Helpers: `about(pivot,rotation)`, `R(axis,degrees)`, `Tr(x,y,z)`, `ik2(...)` for legs, `aimpair(...)` for pistons, `curve(t,keys)`. The last frame is made equal to the first.

## Lessons from earlier models
- Put 10 or more well-spread `points` in job.json in the first script. If the average miss stays high, compare width with height first, then the big masses, before any detail.
- `use(Sc(.94,1,1))` or `use(Tr(...))` round a whole group is the quick way to correct proportions; move the joints of the bones with it. Do not scale outside a rotation, that shears.
- Dark metals look almost black in shade: start from about .4, not .2. Glow above strength 1.5 turns white and loses its colour.
- Run `--quick` until shape and pose are right, then full. A full run costs three to six minutes, a quick one about half a minute.
- Hands: check that fingers do not cut into each other or into what they hold, in every action.
- The camera match assumes a normal lens and a rigid subject. A drawn picture never matches fully; stop when the main masses agree.

- Domes made of many facets: `bevel=0` and `sharp=` or `tag='soft'`. A real bevel on every seam makes the paint chip along each of them.
- `rust` collects in recesses and below edges. For rust breaking through on open faces add `patches=.3` to `.8`.
- Lamps, eyes, flames and screens each get their own `glow` material, or a colour version cannot change them separately. Strength about 1 keeps the colour; an image on the glow looks best.
- If thin or pale things (antennas, dishes) are missing from `mask.png`, draw a `subject_outline`.
- Two objects that must move apart: give each its own root bone in the same `bones` table.
- `HIDDEN` in the log names parts that lie completely inside others.

## Limits
The harness checks, it does not design: proportions, part choice and the reading of the picture come from the script's author. One picture shows one side, the rest is a guess. Without a graphics card a full run with all pictures takes three to six minutes.
