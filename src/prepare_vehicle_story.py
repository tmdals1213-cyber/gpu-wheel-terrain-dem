"""Reintegrate exported DEM forces using the original symmetric vehicle mass.

This is a force-history replay/consistency check, NOT new two-way terrain dynamics
or an independent validation: interval forces came from the DEM momentum change.
"""
from pathlib import Path
import csv,json,os,math
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from drive_model import G,VEHICLE_MASS,IY
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'media/vehicle_story';OUT.mkdir(parents=True,exist_ok=True)
queue={'jobs':[]}
for run_dir in sorted((ROOT/'runs').glob('*')):
    if not (run_dir/'result.json').exists(): continue
    cfg=json.loads((run_dir/'config.json').read_text())
    result=json.loads((run_dir/'result.json').read_text())
    if result.get('status')!='completed' or any(cfg.get(k) for k in ('bed_only','probe_only','smoke_only')): continue
    queue['jobs'].append(dict(kind='comparison',status='completed',run=run_dir.name,
        resolved_shape=Path(cfg['contact_mesh']).stem.replace('weekend_',''),
        grain_mm=cfg['component_diameter_m']*1000,protocol=cfg['protocol'],result=result))
summaries=[]
for job in queue['jobs']:
    if job['kind']!='comparison' or job['status']!='completed':continue
    run=ROOT/'runs'/job['run'];rows=[r for r in csv.DictReader((run/'history.csv').open(encoding='utf-8')) if r['stage']=='free_driving']
    col=lambda k:np.array([float(r[k]) for r in rows],dtype=float)
    t=col('drive_time_s');t-=t[0];n=len(t)
    fx=4*col('Fx_interval_N');fz=4*col('Fz_interval_N')
    torque=col('motor_torque_Nm');tc=col('Ty_interval_Nm')
    vx=np.zeros(n);vz=vx.copy();omega=vx.copy();x=vx.copy();z=vx.copy();theta=vx.copy()
    vx[0]=col('vx_m_s')[0];vz[0]=col('vz_m_s')[0];omega[0]=col('omega_rad_s')[0]
    x[0]=col('x_m')[0];z[0]=col('z_m')[0]
    q0=json.loads(rows[0]['wheel_quaternion_xyzw']);theta[0]=2*math.atan2(q0[1],q0[3])
    for i in range(1,n):
        dt=t[i]-t[i-1]
        vx[i]=vx[i-1]+fx[i]/VEHICLE_MASS*dt
        vz[i]=vz[i-1]+(fz[i]/VEHICLE_MASS-G)*dt
        omega[i]=omega[i-1]+(.5*(torque[i]+torque[i-1])+tc[i])/IY*dt
        x[i]=x[i-1]+.5*(vx[i]+vx[i-1])*dt
        z[i]=z[i-1]+.5*(vz[i]+vz[i-1])*dt
        theta[i]=theta[i-1]+.5*(omega[i]+omega[i-1])*dt
    errors=dict(max_vx_error_m_s=float(np.max(abs(vx-col('vx_m_s')))),
                max_vz_error_m_s=float(np.max(abs(vz-col('vz_m_s')))),
                max_omega_error_rad_s=float(np.max(abs(omega-col('omega_rad_s')))),
                max_x_error_mm=float(np.max(abs(x-col('x_m')))*1000),
                max_z_error_mm=float(np.max(abs(z-col('z_m')))*1000))
    assert max(errors[k] for k in ('max_vx_error_m_s','max_vz_error_m_s','max_omega_error_rad_s'))<1e-8
    assert errors['max_x_error_mm']<5 and errors['max_z_error_mm']<5
    np.savez_compressed(OUT/(job['run']+'_motion.npz'),t=t,x=x,z=z,vx=vx,vz=vz,omega=omega,theta=theta,
                        Fx=fx,Fz=fz,motor_torque=torque,source_x=col('x_m'),source_z=col('z_m'),
                        distance=col('distance_m'),slip=col('slip_ratio'),motor_work=col('vehicle_motor_work_J'))
    config=json.loads((run/'config.json').read_text(encoding='utf-8'))
    summaries.append(dict(run=job['run'],shape=job['resolved_shape'],grain_mm=job['grain_mm'],protocol=job['protocol'],
                          result=job['result'],motion_errors=errors,clumps=config['clumps'],spheres=config['component_spheres'],
                          mesh=config['contact_mesh']))
report=dict(vehicle_mass_kg=VEHICLE_MASS,wheel_spin_inertia_kg_m2=IY,nominal_load_per_wheel_N=200,
            equations=['M x_ddot = 4 Fx_DEM','M z_ddot = 4 Fz_DEM - M g','Iw omega_dot = torque_motor + torque_contact'],
            integration='Piecewise interval forces; exact velocity increments and trapezoidal displacement/orientation integration.',
            interpretation='Same mass/load/motor as the DEM calculation. Force replay, not a new independent contact simulation.',
            assumptions=['Four identical wheel responses and independent soil patches',
                         'Pitch, roll, yaw and lateral translation constrained; no suspension model',
                         'No rear-wheel passage through a front-wheel rut',
                         'Rigid wheels, illustrative uncalibrated granular material',
                         'Frame, body, hubs and struts are cosmetic; original mass is preserved'],
            cases=summaries)
(OUT/'vehicle_model.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(dict(cases=len(summaries),interpretation=report['interpretation']),indent=2))
