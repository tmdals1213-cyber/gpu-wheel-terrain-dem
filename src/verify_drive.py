"""Actual GPU checks of continuous motor torque and quarter-car inertia."""
from pathlib import Path
import os,json,math,time
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
os.environ['DEME_JIT_CACHE_DIR']=str(ROOT/'.cache/compiled')
os.environ['DEME_PERSISTENT_JITIFY_CACHE']=str(ROOT/'.cache/jitify_headers.bin')
from drive_model import *
import deme
s=deme.DEMSolver([0]);s.SetVerbosity('ERROR');s.SetCudaDebugSync(False)
mat=s.LoadMaterial(dict(E=1e7,nu=.3,CoR=.1,mu=.4,Crr=0.,Cspin=0.))
s.InstructBoxDomainDimension([-.3,.3],[-.3,.3],[-.3,.3]);s.SetInitBinSize(.08)
template=s.LoadSphereType(QUARTER_MASS,.025,mat);template.SetMOI([IX,IY,IX])
powered=s.AddClumps(template,[[0.,-.1,0.]]);powered.SetFamily(2);pt=s.Track(powered)
idle=s.AddClumps(template,[[0.,.1,0.]]);idle.SetFamily(3);it=s.Track(idle)
for family in (2,3):
    s.SetFamilyPrescribedLinVel(family,'none','0','none',False)
    s.SetFamilyPrescribedAngVel(family,'0','none','0',False)
s.AddFamilyPrescribedAcc(2,str(10/QUARTER_MASS),'none','none')
alpha,pre=motor_cuda(0.,1.,full_throttle=True)
s.AddFamilyPrescribedAngAcc(2,'none',alpha,'none',pre)
s.SetGravitationalAcceleration([0.,0.,0.]);s.SetTimeStepSize(2.5e-6);s.Initialize()
start=time.perf_counter();duration=.05;s.DoDynamicsThenSync(duration)
t=float(s.GetSimTime());v=list(pt.Vel());p=list(pt.Pos());omega=list(pt.AngVelLocal())
expected_v=10/QUARTER_MASS*t;expected_x=.5*10/QUARTER_MASS*t*t
expected_omega=analytical_unloaded_omega(t)
checks=dict(linear_velocity_error=abs(v[0]-expected_v),position_error=abs(p[0]-expected_x),
            spin_relative_error=abs(omega[1]-expected_omega)/expected_omega,
            idle_speed=math.sqrt(sum(a*a for a in it.Vel())),idle_spin=math.sqrt(sum(a*a for a in it.AngVelLocal())))
assert checks['linear_velocity_error']<2e-5,checks
assert checks['position_error']<2e-6,checks
assert checks['spin_relative_error']<.002,checks
assert checks['idle_speed']<1e-8 and checks['idle_spin']<1e-8,checks
assert abs(VEHICLE_MASS*expected_v/t-4*10)<1e-8
assert all(0 <= motor_torque(.1,w,0,.1)<=STALL_TORQUE for w in (-2,0,.8,1.6,3))
report=dict(status='passed',actual_gpu_devices=s.GetGPUDeviceIDs(),duration_s=t,
            wall_s=time.perf_counter()-start,computed_vx_m_s=v[0],computed_omega_rad_s=omega[1],
            analytical_vx_m_s=expected_v,analytical_omega_rad_s=expected_omega,checks=checks,
            scope='Checks continuous per-step torque, free motion, inertia and symmetry scaling; not soil calibration.')
(ROOT/'verification').mkdir(exist_ok=True)
(ROOT/'verification/drive_dynamics_result.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
