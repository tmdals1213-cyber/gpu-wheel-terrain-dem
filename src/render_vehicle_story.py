"""Clean 3-D scenes from saved DEM fields and an explicitly symmetric vehicle replay."""
from pathlib import Path
import argparse,json,os,math
os.environ['OMP_NUM_THREADS']='1';os.environ['VTK_SMP_MAX_THREADS']='1'
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--mode',choices=['vehicle','wheel','particles'],default='vehicle')
ap.add_argument('--frames',type=int,default=144);ap.add_argument('--width',type=int,default=1080);ap.add_argument('--height',type=int,default=900)
ap.add_argument('--preview',action='store_true');ap.add_argument('--name')
ap.add_argument('--continuous',action='store_true',help='Rendering-only connected terrain, tracking camera and repeated recorded tail')
ap.add_argument('--contact-zoom',action='store_true',help='Actual local particle slab with a translucent wheel')
ap.add_argument('--desert',action='store_true',help='Rendering-only dunes and sand ripples outside the computed contact patches')
ap.add_argument('--wheel-readable',action='store_true',help='Wider contact view with visible wheel surface, outer profiles and hub')
ap.add_argument('--seconds',type=float,default=8.)
ap.add_argument('--playback-speed',type=float,default=2.)
args=ap.parse_args()
NAME=args.name or args.mode+'_'+args.run
OUT=ROOT/'media/vehicle_story'/NAME;OUT.mkdir(parents=True,exist_ok=True)
ASSET=ROOT/'media'/(args.run+'_assets');RUN=ROOT/'runs'/args.run
config=json.loads((RUN/'config.json').read_text(encoding='utf-8'))
frames=json.loads((ASSET/'frames.json').read_text(encoding='utf-8'))
fields=np.load(ASSET/'surfaces.npz');motion=np.load(ROOT/'media/vehicle_story'/(args.run+'_motion.npz'))
loop_start=1.5
if args.continuous or args.contact_zoom:
    if any(word in config['contact_mesh'] for word in ('chevron','straight')):
        # 12 ribs sampled on 256 azimuthal vertices have exact 4-fold mesh
        # symmetry. Quarter-turn cycles preserve even the triangulated contact.
        pitch=math.pi/2
        delta=float(np.interp(3,motion['t'],motion['theta'])-np.interp(1.5,motion['t'],motion['theta']))
        target=float(np.interp(3,motion['t'],motion['theta']))-max(1,round(delta/pitch))*pitch
        loop_start=float(np.interp(target,np.maximum.accumulate(motion['theta']),motion['t']))
loop_duration=3-loop_start
vtk.vtkMultiThreader.SetGlobalMaximumNumberOfThreads(1)
ren=vtk.vtkRenderer();ren.SetBackground(.025,.035,.048)
win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.SetMultiSamples(0);win.SetSize(args.width,args.height);win.AddRenderer(ren)
ren.SetUseFXAA(True)
lighting=[((-5,-4,6),1.5,(1,.90,.73)),((2,4,5),.4,(.8,.9,1))] if args.desert else [((1,-3,5),1.5,(1,.94,.83)),((-3,1,3),.9,(.65,.8,1)),((2,3,2),1.,(1,.8,.53))]
for pos,power,color in lighting:
    light=vtk.vtkLight();light.SetPosition(*pos);light.SetFocalPoint(0,0,0);light.SetIntensity(power);light.SetColor(*color);ren.AddLight(light)
render_steps=vtk.vtkRenderStepsPass();ao=vtk.vtkSSAOPass();ao.SetDelegatePass(render_steps);ao.SetRadius(.09);ao.SetBias(.001);ao.SetKernelSize(24);ao.BlurOn();ren.SetPass(ao)

def actor(poly,color,metal=.0,rough=.7,opacity=1.):
    m=vtk.vtkPolyDataMapper()
    if isinstance(poly,vtk.vtkPolyData):m.SetInputData(poly)
    else:m.SetInputConnection(poly.GetOutputPort())
    m.ScalarVisibilityOff();a=vtk.vtkActor();a.SetMapper(m);p=a.GetProperty();p.SetColor(*color)
    p.SetAmbient(.13);p.SetDiffuse(.75);p.SetSpecular(.15+.5*metal);p.SetSpecularPower(40);p.SetOpacity(opacity)
    ren.AddActor(a);return a

def cube(center,size,color,metal=0):
    c=vtk.vtkCubeSource();c.SetCenter(*center);c.SetXLength(size[0]);c.SetYLength(size[1]);c.SetZLength(size[2]);return actor(c,color,metal)

def tube(points,radius,color,closed=False):
    p=vtk.vtkPoints();lines=vtk.vtkCellArray();lines.InsertNextCell(len(points)+(1 if closed else 0))
    for i,v in enumerate(points):p.InsertNextPoint(*v);lines.InsertCellPoint(i)
    if closed:lines.InsertCellPoint(0)
    pd=vtk.vtkPolyData();pd.SetPoints(p);pd.SetLines(lines)
    t=vtk.vtkTubeFilter();t.SetInputData(pd);t.SetRadius(radius);t.SetNumberOfSides(12);t.CappingOn();return actor(t,color,.65)

def cylinder(center,radius,width,color):
    c=vtk.vtkCylinderSource();c.SetCenter(*center);c.SetRadius(radius);c.SetHeight(width);c.SetResolution(48);return actor(c,color,.5)

def extruded_profile(profile,width,color):
    p=vtk.vtkPoints()
    for y in (-width/2,width/2):
        for x,z in profile:p.InsertNextPoint(x,y,z)
    n=len(profile);polys=vtk.vtkCellArray()
    for ids in [list(range(n-1,-1,-1)),list(range(n,2*n))]+[[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]:
        polys.InsertNextCell(len(ids))
        for i in ids:polys.InsertCellPoint(i)
    pd=vtk.vtkPolyData();pd.SetPoints(p);pd.SetPolys(polys)
    normals=vtk.vtkPolyDataNormals();normals.SetInputData(pd);normals.ComputePointNormalsOn();normals.SetFeatureAngle(35);return actor(normals,color,.25)

def texture(path):
    r=vtk.vtkPNGReader();r.SetFileName(str(path));r.Update();t=vtk.vtkTexture();t.SetInputData(r.GetOutput());t.InterpolateOn();t.RepeatOn();t.MipmapOn();return t

# One saved surface, rendered in four disjoint independent patches for the vehicle.
x,y,H=fields['x'],fields['y'],fields['height'];X,Y=np.meshgrid(x,y);nx,ny=len(x),len(y)
ix,iy=np.meshgrid(np.arange(nx-1),np.arange(ny-1));a=(iy*nx+ix).ravel()
tri=np.concatenate([np.column_stack([a,a+1,a+nx]),np.column_stack([a+1,a+nx+1,a+nx])]).astype('int64')
cells=vtk.vtkCellArray();cells.SetData(numpy_to_vtk(np.arange(0,tri.size+1,3,dtype='int64'),deep=True),numpy_to_vtk(tri.ravel(),deep=True))
points=vtk.vtkPoints();pd=vtk.vtkPolyData();pd.SetPoints(points);pd.SetPolys(cells)
pd.GetPointData().SetTCoords(numpy_to_vtk(np.column_stack([X.ravel(),Y.ravel()]).astype('float32'),deep=True))
patch_offsets=[(sx*1.05,sy*.55,0) for sx in (-1,1) for sy in (-1,1)] if args.mode=='vehicle' else [(0,0,0)]
grounds=[]
for offset in ([] if args.continuous else patch_offsets):
    g=actor(pd,(.73,.70,.65));g.SetPosition(*offset);g.SetTexture(texture(ASSET/'sand_albedo.png'));grounds.append(g)
    base=cube((offset[0],offset[1],-.515),(2.,1.,.035),(.11,.14,.18),.5)
if args.mode=='vehicle' and not args.continuous:
    cube((0,0,-.55),(4.25,2.25,.04),(.04,.055,.07),.25)
    # Inlaid fixed distance ticks make translation visible without a follow camera.
    for tx in np.arange(-1.9,2.01,.2):cube((float(tx),-1.09,-.525),(.008,.06,.003),(.4,.47,.52))

scenery=[]
if args.continuous:
    # The continuous surroundings and blends are visual only. Preserve the recorded
    # DEM surface near each contact; no periodic boundary is added to the solver.
    gx=np.linspace(-9,9,721,dtype='float32');gy=np.linspace(-7,7,561,dtype='float32')
    GX,GY=np.meshgrid(gx,gy);gnx,gny=len(gx),len(gy)
    ii,jj=np.meshgrid(np.arange(gnx-1),np.arange(gny-1));aa=(jj*gnx+ii).ravel()
    tt=np.concatenate([np.column_stack([aa,aa+1,aa+gnx]),np.column_stack([aa+1,aa+gnx+1,aa+gnx])]).astype('int64')
    cc=vtk.vtkCellArray();cc.SetData(numpy_to_vtk(np.arange(0,tt.size+1,3,dtype='int64'),deep=True),numpy_to_vtk(tt.ravel(),deep=True))
    pd.SetPolys(cc)
    ground=actor(pd,(1.,.95,.83) if args.desert else (.73,.70,.65));ground.SetTexture(texture(ROOT/'media/vehicle_story/desert_albedo.png' if args.desert else ASSET/'sand_albedo.png'));grounds.append(ground)
    if args.desert:ground.GetProperty().SetAmbient(.22);ground.GetProperty().SetSpecular(.02)
    rng=np.random.default_rng(44)
    for i in range(0 if args.desert else 90):
        xx=float(rng.uniform(-6,6));yy=float(rng.choice([-1,1])*rng.uniform(1.35,3.1));rr=float(rng.uniform(.022,.065))
        rock=vtk.vtkSphereSource();rock.SetRadius(rr);rock.SetThetaResolution(7);rock.SetPhiResolution(5)
        a=actor(rock,(.32,.29,.23));a.SetScale(1.6,1,.55);scenery.append((a,xx,yy,rr))
    # Sparse roadside dashes remain outside the wheel paths. They are motion cues,
    # not obstacles or additional collision objects.
    for xx in ([] if args.desert else np.arange(-6,6,.6)):
        for yy in (-1.24,1.24):
            a=cube((0,0,0),(.18,.025,.004),(.58,.47,.29));scenery.append((a,float(xx),yy,0.))

reader=vtk.vtkOBJReader();reader.SetFileName(str(ROOT/config['contact_mesh']));reader.Update()
normal=vtk.vtkPolyDataNormals();normal.SetInputConnection(reader.GetOutputPort());normal.SetFeatureAngle(35);normal.SplittingOn();normal.Update();mesh=normal.GetOutput()
centers=vtk.vtkCellCenters();centers.SetInputData(mesh);centers.Update();cp=vtk_to_numpy(centers.GetOutput().GetPoints().GetData())
mark=np.abs(np.arctan2(cp[:,2],cp[:,0]))<.12
colors=np.tile(np.array([29,34,39],dtype='uint8'),(mesh.GetNumberOfCells(),1));colors[mark]=[245,157,39]
mesh.GetCellData().SetScalars(numpy_to_vtk(colors,deep=True,array_type=vtk.VTK_UNSIGNED_CHAR))
wheel_groups=[]
for offset in patch_offsets:
    w=actor(mesh,(1,1,1));w.GetMapper().ScalarVisibilityOn();w.GetMapper().SetColorModeToDirectScalars();w.GetMapper().SetScalarModeToUseCellData()
    group=[w,cylinder((0,0,0),.055,.26,(.4,.45,.5))]
    for side in (-1,1):
        yy=side*.108
        ring=[(.16*math.cos(th),yy,.16*math.sin(th)) for th in np.linspace(0,2*math.pi,64,endpoint=False)]
        group.append(tube(ring,.012,(.36,.4,.44),True))
        for th in np.linspace(0,2*math.pi,5,endpoint=False):
            group.append(tube([(.052*math.cos(th),yy,.052*math.sin(th)),(.157*math.cos(th),yy,.157*math.sin(th))],.013,(.38,.42,.46)))
    wheel_groups.append((offset,group))

body=[]
if args.mode=='vehicle':
    # Illustrative lightweight rover. All parts are cosmetic and carry no additional mass.
    steel=(.19,.25,.3);orange=(.91,.39,.12);shell=(.8,.84,.83)
    for yy in (-.30,.30):body.append(tube([(-1.18,yy,.23),(1.18,yy,.23)],.035,steel))
    for xx in (-1.05,-.45,.45,1.05):body.append(tube([(xx,-.32,.23),(xx,.32,.23)],.025,steel))
    for xx in (-1.05,1.05):
        body.append(cylinder((xx,0,0),.027,1.1,(.3,.34,.38)))
        for sy in (-1,1):
            for dx in (-.16,.16):body.append(tube([(xx+dx,sy*.28,.23),(xx,sy*.52,0)],.018,steel))
    body.append(extruded_profile([(-1.2,.27),(-1.2,.4),(-.8,.50),(.8,.50),(1.2,.4),(1.2,.27)],.74,shell))
    body.append(cube((-.1,0,.51),(1.40,.60,.06),(.07,.1,.13),.3))
    for yy in (-.378,.378):
        body.append(cube((0,yy,.355),(1.65,.012,.065),orange,.15))
        body.append(tube([(-.73,yy,.52),(-.55,yy,.75),(.5,yy,.75),(.74,yy,.52)],.019,steel))
    for xx in (-.55,.5):body.append(tube([(xx,-.378,.75),(xx,.378,.75)],.019,steel))
    # Front light bar, guards, and a low sensor pod identify the forward end (+x).
    body.append(cube((1.211,0,.36),(.012,.52,.055),(.7,.93,1.),.1))
    body.append(tube([(1.29,-.46,.22),(1.34,-.38,.22),(1.34,.38,.22),(1.29,.46,.22)],.027,steel))
    body.append(cube((.42,0,.80),(.28,.36,.10),(.14,.19,.23),.4))
    body.append(cube((.57,0,.80),(.016,.23,.045),(.18,.52,.68),.5))

glyph_poly=None;raw_cache={}
if args.mode=='particles':
    for g in grounds:g.SetVisibility(False)
    glyph_poly=vtk.vtkPolyData();gp=vtk.vtkPoints();glyph_poly.SetPoints(gp)
    sphere=vtk.vtkSphereSource();sphere.SetRadius(config['component_diameter_m']/2);sphere.SetThetaResolution(8);sphere.SetPhiResolution(6)
    gm=vtk.vtkGlyph3DMapper();gm.SetInputData(glyph_poly);gm.SetSourceConnection(sphere.GetOutputPort());gm.ScalingOff();gm.ScalarVisibilityOn();gm.SetScalarModeToUsePointData();gm.SetScalarRange(0,.12 if args.contact_zoom else .25)
    lut=vtk.vtkLookupTable();lut.SetNumberOfTableValues(256);lut.SetHueRange(.65,0.);lut.SetSaturationRange(.7,.95);lut.SetValueRange(.7,1.);lut.Build();gm.SetLookupTable(lut)
    ga=vtk.vtkActor();ga.SetMapper(gm);ga.GetProperty().SetAmbient(.18);ga.GetProperty().SetDiffuse(.8);ren.AddActor(ga)
    if args.contact_zoom:
        for _,group in wheel_groups:
            group[0].GetProperty().SetOpacity(.23);group[0].GetMapper().ScalarVisibilityOff();group[0].GetProperty().SetColor(.14,.19,.23)
            for item in group[1:]:item.SetVisibility(False)
            if args.wheel_readable:
                group[0].GetProperty().SetOpacity(.48);group[0].GetProperty().SetColor(.53,.58,.61)
                group[0].GetProperty().SetAmbient(.28)
                for item in group[1:8]:item.SetVisibility(True);item.GetProperty().SetOpacity(.9)
                # Actual front/back outer profiles, without a noisy triangle mesh overlay.
                vertices=vtk_to_numpy(reader.GetOutput().GetPoints().GetData())
                for yy,col in [(-.1,(.95,.77,.48)),(.1,(.57,.63,.66))]:
                    ring=vertices[(abs(vertices[:,1]-yy)<1e-6)&(np.linalg.norm(vertices[:,[0,2]],axis=1)>.20)]
                    ring=np.unique(ring,axis=0);ring=ring[np.argsort(np.arctan2(ring[:,2],ring[:,0]))]
                    outline=tube(ring,.0014,col,True);outline.GetProperty().LightingOff();group.append(outline)

camera=ren.GetActiveCamera();camera.ParallelProjectionOn();camera.SetViewUp(0,0,1)
if args.mode=='vehicle':
    camera.SetPosition(3.5,-4.7,2.3);camera.SetFocalPoint(0 if args.continuous else -.3,0,.06);camera.SetParallelScale(1.43 if args.continuous else 1.75)
    if args.desert:
        camera.SetPosition(3.8,-6.4,2.2);camera.SetFocalPoint(0,0,.12);camera.SetParallelScale(1.55)
else:camera.SetParallelScale(.19 if args.contact_zoom else .39 if args.mode=='wheel' else .43)
if args.wheel_readable:camera.SetParallelScale(.38)

def wheel_matrix(px,py,pz,angle):
    c,s=math.cos(angle),math.sin(angle);m=vtk.vtkMatrix4x4();m.Identity()
    m.SetElement(0,0,c);m.SetElement(0,2,s);m.SetElement(2,0,-s);m.SetElement(2,2,c)
    for i,v in enumerate((px,py,pz)):m.SetElement(i,3,float(v))
    return m

def raw(idx):
    if idx not in raw_cache:
        path=RUN/'frames'/frames[idx]['clumps_npz']
        with np.load(path) as d:raw_cache[idx]={key:d[key] for key in ('positions','quaternions_xyzw','velocities')}
        for old in list(raw_cache):
            if old not in (idx,idx-1,idx+1):del raw_cache[old]
    return raw_cache[idx]

def timeline(screen_t):
    if not (args.continuous or args.contact_zoom):return screen_t,0
    unwrapped=args.playback_speed*screen_t
    if unwrapped<=3:return unwrapped,0
    loop=int((unwrapped-3)/loop_duration)+1
    return loop_start+(unwrapped-3)%loop_duration,loop

def show(t,loop=0):
    mix=lambda key:float(np.interp(t,motion['t'],motion[key]))
    px,pz,angle=mix('x'),mix('z'),mix('theta')
    delta_x=float(np.interp(3,motion['t'],motion['x'])-np.interp(loop_start,motion['t'],motion['x']))
    delta_theta=float(np.interp(3,motion['t'],motion['theta'])-np.interp(loop_start,motion['t'],motion['theta']))
    travel=px-float(motion['x'][0])+loop*delta_x
    vehicle_x=0 if args.continuous else px
    vehicle_angle=angle+loop*delta_theta if args.continuous or args.contact_zoom else angle
    times=np.array([f['time_s'] for f in frames]);at=t+times[0];k=int(np.clip(np.searchsorted(times,at,side='right')-1,0,len(frames)-2));kn=k+1
    u=float(np.clip((at-times[k])/(times[kn]-times[k]),0,1));h=(1-u)*H[k]+u*H[kn]
    if args.continuous:
        baseline=float(np.median(H[0]));worldx=GX+travel
        hh=baseline+.0015*np.sin(2.6*worldx+.8*GY)+.001*np.cos(6.4*worldx-3.2*GY)
        if args.desert:
            # Smooth distant dunes and wind ripples are scenery only. Recorded
            # DEM heights below the four wheels are restored by the blend below.
            ridge=GY-2.4-.6*np.sin(.65*worldx+.5)
            distant=.57*np.exp(-(ridge/1.0)**2)+.92*np.exp(-((GY-5.0-.8*np.sin(.43*worldx))/1.35)**2)
            side=.10*np.exp(-((GY+2.1+.22*np.sin(.85*worldx))/.7)**2)
            ripple=.0045*(np.sin(32*(.72*worldx+.69*GY)+.7*np.sin(1.2*worldx-GY))+.3*np.sin(64*(.72*worldx+.69*GY)))
            hh=baseline+distant+side+ripple
        for ox,oy,_ in patch_offsets:
            localx=GX-ox;localy=GY-oy;sx=localx+px;sy=localy
            fx=(sx-x[0])/(x[1]-x[0]);fy=(sy-y[0])/(y[1]-y[0])
            valid=(fx>=0)&(fx<nx-1)&(fy>=0)&(fy<ny-1)
            ix=np.clip(np.floor(fx).astype(int),0,nx-2);iy=np.clip(np.floor(fy).astype(int),0,ny-2)
            wx=np.clip(fx-ix,0,1);wy=np.clip(fy-iy,0,1)
            sampled=(1-wy)*((1-wx)*h[iy,ix]+wx*h[iy,ix+1])+wy*((1-wx)*h[iy+1,ix]+wx*h[iy+1,ix+1])
            weight=np.clip((.65-abs(localx))/.18,0,1)*np.clip((.43-abs(localy))/.12,0,1)*valid
            weight=weight*weight*(3-2*weight);hh=hh*(1-weight)+sampled*weight
        xyz=np.column_stack([GX.ravel(),GY.ravel(),hh.ravel()]).astype('float32')
        dy,dx=np.gradient(hh,gy,gx)
        pd.GetPointData().SetTCoords(numpy_to_vtk(np.column_stack([(GX+travel).ravel(),GY.ravel()]).astype('float32'),deep=True))
        for obj,xx,yy,rr in scenery:
            local=(xx-travel+6)%12-6;obj.SetPosition(local,yy,baseline+rr*.25+.003)
    else:
        xyz=np.column_stack([X.ravel(),Y.ravel(),h.ravel()]).astype('float32');dy,dx=np.gradient(h,y,x)
    points.SetData(numpy_to_vtk(xyz,deep=True))
    n=np.stack([-dx,-dy,np.ones_like(dx)],axis=-1).reshape(-1,3);n/=np.linalg.norm(n,axis=1,keepdims=True)
    pd.GetPointData().SetNormals(numpy_to_vtk(n.astype('float32'),deep=True));pd.Modified()
    for offset,group in wheel_groups:
        mat=wheel_matrix(vehicle_x+offset[0],offset[1],pz,vehicle_angle)
        for a in group:a.SetUserMatrix(mat)
    for a in body:a.SetPosition(vehicle_x,0,pz)
    if args.mode!='vehicle':
        if args.wheel_readable:camera.SetPosition(px+.48,-1.1,pz+.37);camera.SetFocalPoint(px,-.02,pz-.065)
        elif args.contact_zoom:camera.SetPosition(px+.14,-.8,pz+.03);camera.SetFocalPoint(px,-.02,pz-.245)
        else:camera.SetPosition(px+.73,-1.12,pz+.53);camera.SetFocalPoint(px,0,pz-.08)
    if glyph_poly is not None:
        a,b=raw(k),raw(kn);center=(1-u)*a['positions']+u*b['positions']
        if args.wheel_readable:mask=(abs(center[:,0]-px)<.56)&(center[:,1]>-.13)&(center[:,1]<.025)&(center[:,2]>pz-.45)
        elif args.contact_zoom:mask=(abs(center[:,0]-px)<.32)&(center[:,1]>-.13)&(center[:,1]<.025)&(center[:,2]>pz-.37)
        else:mask=(abs(center[:,0]-px)<.48)&(abs(center[:,1])<.35)&(center[:,2]>-.34)
        center=center[mask];qa=a['quaternions_xyzw'][mask];qb=b['quaternions_xyzw'][mask]
        qb=np.where(np.sum(qa*qb,axis=1)[:,None]<0,-qb,qb);q=(1-u)*qa+u*qb;q/=np.linalg.norm(q,axis=1)[:,None]
        qv=q[:,:3];qw=q[:,3:4];parts=[]
        for off in np.array([[0,-.41,0],[-.33,.19,0],[.29,.19,0]])*config['clump_scale_m']:
            cr=np.cross(qv,off);parts.append(center+off+2*qw*cr+2*np.cross(qv,cr))
        speed=np.linalg.norm((1-u)*a['velocities'][mask]+u*b['velocities'][mask],axis=1)
        gp.SetData(numpy_to_vtk(np.concatenate(parts).astype('float32'),deep=True))
        glyph_poly.GetPointData().SetScalars(numpy_to_vtk(np.tile(speed,3).astype('float32'),deep=True));glyph_poly.Modified()
    ren.ResetCameraClippingRange();win.Render()
    ren.SetWorldPoint(vehicle_x+1.05 if args.mode=='vehicle' else px,-.55 if args.mode=='vehicle' else 0,pz-.25,1)
    ren.WorldToDisplay();cpixel=ren.GetDisplayPoint()
    return dict(source_time_s=t,repeat=loop,visual_unwrapped_travel_m=travel,contact_pixel=[cpixel[0],args.height-cpixel[1]])

capture=vtk.vtkWindowToImageFilter();capture.SetInput(win);capture.ReadFrontBufferOff()
writer=vtk.vtkPNGWriter();writer.SetInputConnection(capture.GetOutputPort());writer.SetCompressionLevel(1)
times=[1.25] if args.preview else np.linspace(0,args.seconds,args.frames,endpoint=False) if args.continuous or args.contact_zoom else np.linspace(0,3,args.frames)
timeline_rows=[]
for i,screen_t in enumerate(times):
    t,loop=timeline(float(screen_t));record=show(t,loop);record.update(frame=i,screen_time_s=float(screen_t));timeline_rows.append(record)
    capture.Modified();capture.Update();path=OUT/('preview.png' if args.preview else f'frame_{i:04d}.png')
    writer.SetFileName(str(path));writer.Write()
    if i%24==0:print(json.dumps(dict(scene=NAME,frame=i,total=len(times))),flush=True)
win.Finalize()
(OUT/'timeline.json').write_text(json.dumps(timeline_rows,indent=2),encoding='utf-8')
(OUT/'scene.json').write_text(json.dumps(dict(run=args.run,mode=args.mode,frames=len(times),width=args.width,height=args.height,
    camera='Body tracking with scrolling visual terrain' if args.continuous else 'Wheel-following DEM contact cutaway' if args.contact_zoom else 'Fixed common camera for vehicles; follows wheel in close-up',motion='Reintegrated original DEM forces, symmetric 4-wheel assumption',
    independent_patches=len(patch_offsets),rendering_only_parts=['chassis','body','hubs','struts','texture'],
    continuous_visual_terrain=args.continuous,contact_cutaway=args.contact_zoom,
    desert_scenery=args.desert,
    readable_wheel=args.wheel_readable,
    playback_speed=args.playback_speed if args.continuous or args.contact_zoom else None,
    repeated_source_interval_s=[loop_start,3.] if args.continuous or args.contact_zoom else None,
    loop_note='Treaded-wheel tail spans quarter turns, the exact symmetry of the 12-rib / 256-segment mesh.',
    boundary_condition='Rendering repeat only; original solver boundaries and results unchanged.',
    grain_speed_color_max_m_s=.12 if args.contact_zoom else .25),indent=2),encoding='utf-8')
