"""Reconstruct the visible bed envelope from saved, oriented DEM clumps."""
from pathlib import Path
import argparse,json,os,shutil
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from scipy.ndimage import gaussian_filter,grey_closing,distance_transform_edt
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args()
run=ROOT/'runs'/args.run;out=ROOT/'media'/(args.run+'_assets');out.mkdir(parents=True,exist_ok=True)
config=json.loads((run/'config.json').read_text(encoding='utf-8'))
frames=[f for f in json.loads((run/'frames.json').read_text(encoding='utf-8')) if f['metrics']['stage']=='free_driving']
if not frames:raise SystemExit('No free-drive frames have been saved')
scale=config['clump_scale_m'];radius=.8*scale
x=np.linspace(-.985,.985,494,dtype=np.float32);y=np.linspace(-.485,.485,244,dtype=np.float32)
dx,dy=float(x[1]-x[0]),float(y[1]-y[0]);nx,ny=len(x),len(y)
fields=[]
for frame in frames:
    data=np.load(run/'frames'/frame['clumps_npz'])
    centers=data['positions'];q=data['quaternions_xyzw'];qv=q[:,:3];qw=q[:,3:4]
    points=[]
    for offset in np.array([[0.,-.41,0.],[-.33,.19,0.],[.29,.19,0.]])*scale:
        cross=np.cross(qv,offset)
        points.append(centers+offset+2*qw*cross+2*np.cross(qv,cross))
    points=np.concatenate(points).astype(np.float32)
    ix=np.rint((points[:,0]-x[0])/dx).astype(int);iy=np.rint((points[:,1]-y[0])/dy).astype(int)
    h=np.full(nx*ny,-np.inf,dtype=np.float32)
    reach=int(np.ceil(radius/min(dx,dy)))+1
    for oy in range(-reach,reach+1):
        for ox in range(-reach,reach+1):
            cx=ix+ox;cy=iy+oy
            d2=(x[0]+cx*dx-points[:,0])**2+(y[0]+cy*dy-points[:,1])**2
            valid=(cx>=0)&(cx<nx)&(cy>=0)&(cy<ny)&(d2<=radius**2)
            np.maximum.at(h,cy[valid]*nx+cx[valid],points[valid,2]+np.sqrt(np.maximum(0,radius**2-d2[valid])))
    h=h.reshape(ny,nx);missing=~np.isfinite(h)
    if missing.all():raise RuntimeError('No grains project onto the display domain')
    if missing.any():
        idx=distance_transform_edt(missing,return_distances=False,return_indices=True)
        h[missing]=h[tuple(idx[:,missing])]
    closing_radius=max(2,int(round(radius/dx)))
    gy,gx=np.mgrid[-closing_radius:closing_radius+1,-closing_radius:closing_radius+1]
    h=gaussian_filter(grey_closing(h,footprint=gx*gx+gy*gy<=closing_radius**2,mode='nearest'),
                      .75*closing_radius,mode='nearest')
    fields.append(h.astype(np.float32));print('Reconstructed',args.run,frame['time_s'],flush=True)
np.savez_compressed(out/'surfaces.npz',x=x,y=y,height=np.stack(fields),time_s=[f['time_s'] for f in frames])
(out/'frames.json').write_text(json.dumps(frames,indent=2),encoding='utf-8')
for name in ('sand_albedo.png','sand_normal.png'):shutil.copyfile(ROOT/'media/surface_assets'/name,out/name)
(out/'reconstruction.json').write_text(json.dumps(dict(source_run=args.run,component_diameter_m=radius*2,
    type='Rendering-only upper envelope; oriented three-sphere clumps reconstructed exactly before rasterization',
    grid_spacing_m=[dx,dy],closing_radius_m=closing_radius*dx,smoothing_sigma_m=.75*closing_radius*dx,
    limitations='No overhangs or internal voids. Fine albedo/normal texture is cosmetic, not extra simulated grains.'),indent=2),encoding='utf-8')
