"""Geometry-only helpers: reconstruct clumps and place a wheel without overlap."""
import numpy as np
OFFSETS=np.array([[0.,-.41,0.],[-.33,.19,0.],[.29,.19,0.]])

def sphere_centers(positions,quaternions,scale):
    p=np.asarray(positions);q=np.asarray(quaternions)
    points=[]
    for off in OFFSETS*scale:
        cross=np.cross(q[:,:3],off)
        points.append(p+off+2*q[:,3:4]*cross+2*np.cross(q[:,:3],cross))
    return np.concatenate(points)

def safe_wheel_center(positions,quaternions,scale,bounds,x=-.6,y=0.,gap=.003):
    centers=sphere_centers(positions,quaternions,scale);r=.8*scale
    local=(centers[:,0]>=x+bounds[0]-r)&(centers[:,0]<=x+bounds[1]+r)&(centers[:,1]>=y+bounds[2]-r)&(centers[:,1]<=y+bounds[3]+r)
    if not local.any():raise ValueError('No ground below the wheel footprint')
    top=float(np.max(centers[local,2]+r))
    z=top-float(bounds[4])+gap
    return [x,y,z],dict(local_max_surface_z_m=top,mesh_bottom_local_z_m=float(bounds[4]),
                       guaranteed_initial_vertical_gap_m=gap,
                       method='Actual oriented sphere upper envelope under expanded mesh footprint; not a height percentile')
