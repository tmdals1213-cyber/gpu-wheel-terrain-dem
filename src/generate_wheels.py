"""Create closed comparison wheels and a finite dependency-controlled study."""
from pathlib import Path
from collections import Counter
import json,math,hashlib
ROOT=Path(__file__).resolve().parents[1]
SHAPES=['smooth','straight','chevron']

def make_mesh(kind):
    n,ny=(128,2) if kind=='smooth' else (256,9)
    points=[]
    for k in range(ny):
        y=-.1+.2*k/(ny-1)
        bend=(.18*(math.sqrt((y/.1)**2+.04)-math.sqrt(.04))) if kind=='chevron' else 0.
        for i in range(n):
            theta=2*math.pi*i/n
            rib=max(0.,math.cos(12*(theta-bend)))**4
            r=.25 if kind=='smooth' else .235+.015*rib
            points.append((r*math.cos(theta),y,r*math.sin(theta)))
    points.extend([(0.,-.1,0.),(0.,.1,0.)]);faces=[]
    for k in range(ny-1):
        for i in range(n):
            a=k*n+i;b=k*n+(i+1)%n;c=(k+1)*n+i;d=(k+1)*n+(i+1)%n
            faces.extend([(a,c,d),(a,d,b)])
    for i in range(n):
        j=(i+1)%n
        faces.extend([(ny*n,i,j),(ny*n+1,(ny-1)*n+j,(ny-1)*n+i)])
    edges=Counter(tuple(sorted((a,b))) for f in faces for a,b in zip(f,(f[1],f[2],f[0])))
    oriented=Counter((a,b) for f in faces for a,b in zip(f,(f[1],f[2],f[0])))
    assert all(v==2 for v in edges.values()) and all(oriented[(a,b)]==oriented[(b,a)] for a,b in edges)
    def cross(a,b):return(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
    volume=sum(sum(a*b for a,b in zip(points[i],cross(points[j],points[k]))) for i,j,k in faces)/6
    areas=[]
    for a,b,c in faces:
        cr=cross([points[b][q]-points[a][q] for q in range(3)],[points[c][q]-points[a][q] for q in range(3)])
        areas.append(.5*math.sqrt(sum(v*v for v in cr)))
    assert volume>0 and min(areas)>1e-12 and len(faces)<32768
    path=ROOT/'geometry'/('weekend_'+kind+'.obj')
    lines=['# Controlled rigid wheel: same outer radius, width, mass and inertia.']
    lines+=['v '+' '.join(f'{x:.10f}' for x in p) for p in points]
    lines+=['f '+' '.join(str(i+1) for i in f) for f in faces]
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return dict(shape=kind,mesh=str(path.relative_to(ROOT)),triangles=len(faces),vertices=len(points),
                closed_manifold=True,consistent_winding=True,volume_m3=volume,min_triangle_area_m2=min(areas),
                outer_radius_m=.25,width_m=.2,rib_height_m=0 if kind=='smooth' else .015,
                rib_count=0 if kind=='smooth' else 12,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                construction='Positive single-valued radial surface with closed end caps; no self-intersections by construction.')

def main():
    (ROOT/'geometry').mkdir(exist_ok=True)
    report=[make_mesh(kind) for kind in SHAPES]
    (ROOT/'geometry/geometry_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
