"""GPU DEM, freely accelerating symmetric four-wheel equivalent vehicle.

Contact model and rigid wheel originate from DEME WheelDPSimplified (BSD-3-Clause).
Only one ground patch is resolved. Vehicle translation equals its quarter-mass
wheel translation; four identical patches supply the full vehicle force.
"""
from pathlib import Path
import argparse, csv, json, math, os, shutil, subprocess, time, traceback
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
os.environ['DEME_JIT_CACHE_DIR'] = str(ROOT / '.cache/compiled')
os.environ['DEME_PERSISTENT_JITIFY_CACHE'] = str(ROOT / '.cache/jitify_headers.bin')
from drive_model import (G, RADIUS, QUARTER_MASS, VEHICLE_MASS, IX, IY,
                         RAMPS, motor_cuda, motor_torque, throttle, model_description)

def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--name', required=True)
    ap.add_argument('--protocol', choices=list(RAMPS), default='gentle')
    ap.add_argument('--probe', action='store_true', help='Only first 0.10 s of soil settling and floor contact; not a vehicle result')
    ap.add_argument('--smoke', action='store_true', help='Coarse, short phase-switch check; not a vehicle result')
    ap.add_argument('--drive-duration', type=float, default=3.)
    ap.add_argument('--initial-bed', type=Path, help='Geometry warm start; contact history/spin are rebuilt, not an exact solver checkpoint')
    ap.add_argument('--probe-duration', type=float, default=.1)
    ap.add_argument('--dt', type=float)
    ap.add_argument('--bin-size', type=float, default=.08)
    ap.add_argument('--cd-frequency', type=int, default=40)
    ap.add_argument('--sample-interval', type=float, default=.01)
    ap.add_argument('--load-settle', type=float, default=.8)
    ap.add_argument('--load-damping',type=float,default=0.,help='Vertical viscous damping rate during preparation only, 1/s')
    ap.add_argument('--load-ramp',type=float,default=0.,help='Smooth weight ramp during preparation only, seconds')
    ap.add_argument('--no-snapshots', action='store_true')
    ap.add_argument('--disable-gpu-timers', action='store_true', help='Disable per-section CUDA event instrumentation, not physical checks')
    ap.add_argument('--local-status',action='store_true',help='Only write this run status; a parallel supervisor owns the shared monitor')
    ap.add_argument('--contact-mesh',type=Path)
    ap.add_argument('--cache-slot',choices=['0','1'])
    ap.add_argument('--grain-mm',type=float,default=16.,help='Diameter of each component sphere; each grain is a three-sphere clump')
    ap.add_argument('--bed-only',action='store_true',help='Settle a new bed with the wheel fixed above it')
    ap.add_argument('--bed-duration',type=float,default=1.6)
    ap.add_argument('--bed-seed',type=int,default=20261211)
    ap.add_argument('--host-cores',type=int,default=4,help='Limit this solver process to this many Linux CPUs; does not change global WSL settings')
    ap.add_argument('--host-nice',type=int,default=10)
    ap.add_argument('--host-yield-ms',type=float,default=100.,help='Release the host briefly after each synchronized output interval')
    args = ap.parse_args()
    if not (2<=args.host_cores<=8 and 0<=args.host_nice<=19 and 0<=args.host_yield_ms<=1000):
        ap.error('Invalid host responsiveness settings')
    available_cpus=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,available_cpus[-args.host_cores:])
    os.nice(args.host_nice)
    if not args.name.replace('_', '').isalnum() or not 0 < args.drive_duration <= 6:
        ap.error('Invalid run name or duration')
    if sum((args.probe,args.smoke,args.bed_only))>1:
        ap.error('Select one test mode')
    if not (6<=args.grain_mm<=32 and .1<=args.bed_duration<=6):ap.error('Invalid grain size or bed duration')
    if not (.001<=args.sample_interval<=.1 and 0<args.probe_duration<=.5 and 0<args.load_settle<=2
            and 0<args.bin_size<=.2 and 1<=args.cd_frequency<=500
            and 0<=args.load_damping<=500 and 0<=args.load_ramp<=args.load_settle):
        ap.error('Invalid diagnostic settings')
    out = ROOT / 'runs' / args.name
    out.mkdir(parents=True, exist_ok=False)
    frame_dir = out / 'frames'; frame_dir.mkdir()
    if args.cache_slot is not None:
        cache=ROOT/'.cache'/('parallel_slot_'+args.cache_slot)
        os.environ['DEME_JIT_CACHE_DIR']=str(cache/'compiled')
        os.environ['DEME_PERSISTENT_JITIFY_CACHE']=str(cache/'jitify_headers.bin')
    settle, load_settle = (.02, .02) if args.smoke else (0. if args.initial_bed else 1.2, args.load_settle)
    drive_start = settle + load_settle
    duration = .04 if args.smoke else args.drive_duration
    target = args.bed_duration if args.bed_only else args.probe_duration if args.probe else drive_start + duration
    step = args.sample_interval
    scale = .02 if args.smoke else args.grain_mm/1600.
    dt = args.dt or (5e-6 if args.smoke else 2.5e-6*args.grain_mm/16.)
    if not 1e-7<=dt<=1e-5:ap.error('Time step outside diagnostic range')
    state = dict(status='running', stage='setup', run=args.name, protocol=args.protocol,
                 physical_time_s=0., target_s=target, started_epoch=time.time(),
                 gpu='NVIDIA GPU selected by CUDA_VISIBLE_DEVICES', drive_start_s=drive_start, drive_duration_s=duration,
                 probe_only=args.probe, smoke_only=args.smoke, bed_only=args.bed_only,
                 linux_pid=os.getpid(), model=model_description())
    state['host_resource_policy']=dict(cpu_affinity=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),
                                       yield_ms_per_output_interval=args.host_yield_ms)
    history, manifest = [], []

    def save():
        state['updated_epoch'] = time.time()
        try:
            r = subprocess.run([shutil.which('nvidia-smi') or '/usr/lib/wsl/lib/nvidia-smi',
                                '--query-gpu=utilization.gpu,memory.used,power.draw',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3)
            state['gpu_inventory_telemetry'] = r.stdout.strip().splitlines()
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        atomic_json(out / 'status.json', state)
        if not args.local_status:
            atomic_json(ROOT / 'drive_status.json', state)
            tmp = ROOT / 'drive_status.js.tmp'
            tmp.write_text('window.DRIVE_STATUS=' + json.dumps(dict(state, history=history)) + ';', encoding='utf-8')
            tmp.replace(ROOT / 'drive_status.js')
        print(json.dumps({k: state[k] for k in ('status', 'stage', 'run', 'physical_time_s',
                          'target_s', 'eta_seconds', 'gpu_util_percent', 'error') if k in state}), flush=True)

    try:
        save()
        import numpy as np
        import deme
        from terrain_state import safe_wheel_center
        solver = deme.DEMSolver([0]); solver.SetVerbosity('INFO')
        solver.SetCudaDebugSync(False); solver.SetDEME2MeshBehavior(True)
        if args.disable_gpu_timers:solver.SetGPUTimersEnabled(False)
        solver.SetNoForceRecord()
        wheel_mat = solver.LoadMaterial(dict(E=1e9, nu=.3, CoR=.6, mu=.5, Crr=.01, Cspin=0.))
        soil_mat = solver.LoadMaterial(dict(E=1e9, nu=.3, CoR=.4, mu=.5, Crr=.01, Cspin=0.))
        solver.SetMaterialPropertyPair('mu', wheel_mat, soil_mat, .8)
        solver.SetMaterialPropertyPair('CoR', wheel_mat, soil_mat, .6)
        solver.InstructBoxDomainDimension([-1., 1.], [-.5, .5], [-1., 1.5])
        solver.InstructBoxDomainBoundingBC('top_open', soil_mat)
        solver.AddBCPlane([0., 0., -.5], [0., 0., 1.], soil_mat)
        mesh = args.contact_mesh or ROOT / 'geometry/weekend_smooth.obj'
        mesh = mesh.resolve()
        verts=np.array([[float(a) for a in line.split()[1:4]] for line in mesh.read_text().splitlines() if line.startswith('v ')])
        bounds=[float(a) for pair in zip(verts.min(axis=0),verts.max(axis=0)) for a in pair]
        wheel = solver.AddWavefrontMeshObject(str(mesh), wheel_mat)
        wheel.SetMass(QUARTER_MASS); wheel.SetMOI([IX, IY, IX]); wheel.SetFamily(10)
        wt = solver.Track(wheel)
        density = 2600.
        template = solver.LoadClumpType(density * 4.2520508,
                                       [density * v for v in (1.6850426, 1.6375114, 2.1187753)],
                                       str(ROOT / 'vendor/DEM-Engine/data/clumps/triangular_flat.csv'), soil_mat)
        template.Scale(scale); template.AssignName('triangular_ground')
        # A rotated three-sphere clump fits in radius 1.21*scale. Keep its
        # lowest possible surface above the floor at both tested resolutions.
        bed_center_z = -.5 + .25 + 1.5*scale
        positions = deme.DEMBoxHCPSampler([0., 0., bed_center_z], [.95, .475, .25], scale * 2.7)
        initial = np.load(args.initial_bed) if args.initial_bed else None
        if initial is not None:
            source_config=json.loads((args.initial_bed.parent.parent/'config.json').read_text(encoding='utf-8'))
            if abs(source_config['clump_scale_m']-scale)>1e-9:
                raise ValueError('Initial bed grain size does not match the requested template')
            positions=initial['positions'].tolist()
        bed = solver.AddClumps([template] * len(positions), positions)
        bed.SetFamily(0); bt = solver.Track(bed)
        solver.SetFamilyFixed(10)
        solver.SetFamilyPrescribedLinVel(11, '0', '0', 'none', False)
        solver.SetFamilyPrescribedAngVel(11, '0', '0', '0', False)
        if args.load_damping or args.load_ramp:
            command=(f'const float lu=fminf(1.f,fmaxf(0.f,(t-{settle:.9f}f)/{args.load_ramp:.9f}f));const float load=lu*lu*(3.f-2.f*lu);'
                     if args.load_ramp else 'const float load=1.f;')
            solver.AddFamilyPrescribedAcc(11,'none','none',f'{G:.9f}f*(1.f-load)-{args.load_damping:.9f}f*vZ',command)
        solver.SetFamilyPrescribedLinVel(12, 'none', '0', 'none', False)
        solver.SetFamilyPrescribedAngVel(12, '0', 'none', '0', False)
        alpha, pre = motor_cuda(drive_start, RAMPS[args.protocol])
        solver.AddFamilyPrescribedAngAcc(12, 'none', alpha, 'none', pre)
        max_v = solver.CreateInspector('clump_max_absv')
        solver.SetTimeStepSize(dt); solver.SetGravitationalAcceleration([0., 0., -G])
        solver.SetMaxVelocity(20.); solver.SetErrorOutVelocity(35.)
        solver.SetExpandSafetyMultiplier(1.); solver.SetCDUpdateFreq(args.cd_frequency); solver.DisableAdaptiveUpdateFreq()
        solver.SetInitBinSize(args.bin_size)
        config = dict(solver='DEME', version=deme.__version__, gpu_devices=solver.GetGPUDeviceIDs(),
                      upstream_commit='0f159620466d956b1a064b87688477e691f2abe5',
                      model=model_description(), protocol=args.protocol, ramp_s=RAMPS[args.protocol],
                      bed_settle_s=settle, wheel_load_settle_s=load_settle, drive_duration_s=duration,
                      dt_s=dt, clumps=len(positions), component_spheres=bed.GetNumSpheres(),
                      component_diameter_m=1.6*scale, clump_scale_m=scale, initial_orientation_seed=args.bed_seed,
                      domain_m=[[-1,1],[-.5,.5],[-1,1.5]], bed_floor_z_m=-.5,
                      contact_mesh=str(mesh.relative_to(ROOT)), grain_density_kg_m3=density,
                      contact_mesh_bounds_m=bounds,
                      material_E_Pa=1e9, material_nu=.3, soil_mu=.5, wheel_soil_mu=.8,
                      soil_CoR=.4, wheel_soil_CoR=.6, rolling_friction=.01,
                      probe_only=args.probe, smoke_only=args.smoke, bed_only=args.bed_only,
                      initial_bed=str(args.initial_bed) if args.initial_bed else None,
                      contact_history_rebuilt=initial is not None, sample_interval_s=step,
                      contact_update_frequency=args.cd_frequency, initial_bin_size_m=args.bin_size,
                      gpu_event_timers=solver.GetGPUTimersEnabled(),
                      load_damping_rate_s_inv=args.load_damping,load_weight_ramp_s=args.load_ramp,
                      host_resource_policy=state['host_resource_policy'],
                      frame_format='Clump center, xyzw orientation and velocity; reconstruct the three spheres exactly',
                      average_forces='Momentum change / output interval, including gravity correction for Fz',
                      note='Smaller coarse grains, not resolved fine sand or a calibrated rover prediction.')
        atomic_json(out / 'config.json', config)
        state.update(stage='cuda_initialization', clumps=config['clumps'], spheres=config['component_spheres'],
                     component_diameter_mm=1600*scale)
        save(); init = time.perf_counter(); solver.Initialize()
        state['initialization_wall_s'] = time.perf_counter() - init
        # Rotate each owner and its inertia together, preserving clump geometry.
        rng = np.random.default_rng(config['initial_orientation_seed'])
        quats = rng.normal(size=(len(positions),4))
        quats /= np.linalg.norm(quats, axis=1, keepdims=True)
        if initial is not None:quats=initial['quaternions_xyzw']
        bt.SetOriQ(quats.tolist())
        if initial is not None:bt.SetVel(initial['velocities'].tolist())
        wt.SetPos([-.60, 0., .80])
        start = time.perf_counter(); last_save = start
        state['simulation_started_epoch']=time.time()
        steps = round(target / step)
        reference_surface = None; initial_drive_x = None; motor_work = 0.
        previous = None; stop_reason = 'requested_physical_duration'
        phase = 'bed_settling'
        with (out / 'history.csv').open('w', newline='') as fh:
            writer = None
            for k in range(steps + 1):
                if k:
                    solver.DoDynamicsThenSync(step)
                    time.sleep(args.host_yield_ms/1000.)
                t = float(solver.GetSimTime())
                if not (args.probe or args.bed_only) and k == round(settle / step):
                    cp = np.asarray(bt.Positions())
                    reference_surface = float(np.quantile(cp[:,2], .98) + .8*scale)
                    placement, details=safe_wheel_center(cp,bt.OrientationQuaternions(),scale,bounds)
                    wt.SetPos(placement)
                    state['placement']=details
                    solver.ChangeFamily(10, 11); phase = 'wheel_load_settling'
                    state['bed_max_speed_before_loading_m_s'] = float(max_v.GetValue())
                    state['reference_surface_z_m'] = reference_surface
                if not (args.probe or args.bed_only) and k == round(drive_start / step):
                    solver.ChangeFamily(11, 12); phase = 'free_driving'
                    initial_drive_x = float(wt.Pos()[0])
                p, v, q = list(wt.Pos()), list(wt.Vel()), list(wt.OriQ())
                omega = float(wt.AngVelLocal()[1])
                active = phase == 'free_driving'
                load_fraction=throttle(t,settle,args.load_ramp) if phase=='wheel_load_settling' and args.load_ramp else 1.
                torque = motor_torque(t, omega, drive_start, RAMPS[args.protocol]) if active else 0.
                contact = [float(a)*QUARTER_MASS for a in wt.ContactAcc()]
                fx_avg = fz_avg = ty_avg = 0.
                if previous and previous['stage'] == phase and phase != 'bed_settling':
                    interval = t - previous['time_s']
                    fx_avg = QUARTER_MASS*(v[0]-previous['vx_m_s'])/interval if active else 0.
                    fz_avg = QUARTER_MASS*((v[2]-previous['vz_m_s'])/interval+G)
                    if phase=='wheel_load_settling':
                        fz_avg=QUARTER_MASS*((v[2]-previous['vz_m_s'])/interval
                            +G*.5*(load_fraction+previous['load_fraction'])
                            +args.load_damping*.5*(v[2]+previous['vz_m_s']))
                    if active:
                        ty_avg = IY*(omega-previous['omega_rad_s'])/interval-.5*(torque+previous['motor_torque_Nm'])
                        motor_work += .5*(max(0.,torque*omega)+max(0.,previous['motor_power_per_wheel_W']))*interval*4
                tread_speed = RADIUS*omega
                speed_scale = max(abs(tread_speed), abs(v[0]), .02)
                row = dict(time_s=t, drive_time_s=max(0., t-drive_start), stage=phase,
                           x_m=float(p[0]), z_m=float(p[2]), vx_m_s=float(v[0]), vz_m_s=float(v[2]),
                           omega_rad_s=omega, motor_torque_Nm=torque,
                           throttle=throttle(t,drive_start,RAMPS[args.protocol]) if active else 0.,
                           load_fraction=load_fraction,
                           motor_power_per_wheel_W=torque*omega, vehicle_motor_work_J=motor_work,
                           distance_m=float(p[0]-initial_drive_x) if initial_drive_x is not None else 0.,
                           slip_ratio=(tread_speed-v[0])/speed_scale if active else 0.,
                           slip_valid=active and max(abs(tread_speed),abs(v[0]))>.03,
                           sinkage_m=reference_surface-(p[2]-RADIUS) if reference_surface is not None else 0.,
                           Fx_contact_instant_N=contact[0], Fz_contact_instant_N=contact[2],
                           Fx_interval_N=fx_avg, Fz_interval_N=fz_avg, Ty_interval_Nm=ty_avg,
                           vehicle_Fx_interval_N=4*fx_avg,
                           vehicle_kinetic_energy_J=.5*VEHICLE_MASS*(v[0]**2+v[2]**2)+4*.5*IY*omega**2,
                           wheel_quaternion_xyzw=[float(a) for a in q])
                numeric = [value for value in row.values() if isinstance(value,(float,int))]
                if not all(math.isfinite(a) for a in numeric):
                    raise RuntimeError('Nonfinite wheel state or contact result')
                if writer is None:
                    writer = csv.DictWriter(fh,fieldnames=list(row)); writer.writeheader()
                writer.writerow(row); fh.flush(); history.append(row); previous = row
                # Full clump state only at 10 Hz during motion and 5 Hz during settling.
                checkpoint = k % max(1,round((.1 if active else .2)/step)) == 0 or k == steps
                boundary = active and p[0] >= .72
                if (checkpoint or boundary) and not args.no_snapshots:
                    name = f'clumps_{len(manifest):04d}.npz'
                    np.savez_compressed(frame_dir/name,
                                        positions=np.asarray(bt.Positions(),dtype=np.float32),
                                        quaternions_xyzw=np.asarray(bt.OrientationQuaternions(),dtype=np.float32),
                                        velocities=np.asarray(bt.Velocities(),dtype=np.float32),clump_scale_m=scale)
                    manifest.append(dict(frame=len(manifest),time_s=t,drive_time_s=row['drive_time_s'],
                                         clumps_npz=name,position=p,quaternion_xyzw=q,metrics=row))
                    atomic_json(out/'frames.json',manifest)
                    fh.flush()
                if checkpoint or boundary or time.perf_counter()-last_save>12:
                    elapsed = time.perf_counter()-start
                    rate = t/elapsed if t else 0.
                    state.update(stage=phase,physical_time_s=t,simulation_wall_s=elapsed,
                                 physical_s_per_wall_s=rate,eta_seconds=max(0.,target-t)/rate if rate else None,
                                 latest=row,frames=len(manifest),max_grain_speed_m_s=float(max_v.GetValue()))
                    save(); last_save=time.perf_counter()
                if boundary:
                    stop_reason='wheel_reached_safe_domain_limit'; break
        driving = [r for r in history if r['stage']=='free_driving']
        valid = [r for r in driving if r['slip_valid']]
        result = dict(status='completed',protocol=args.protocol,stop_reason=stop_reason,
                      simulation_started_epoch=state['simulation_started_epoch'],simulation_finished_epoch=time.time(),
                      physical_time_s=float(solver.GetSimTime()),simulation_wall_s=time.perf_counter()-start,
                      drive_time_s=history[-1]['drive_time_s'],distance_m=history[-1]['distance_m'],
                      final_speed_m_s=history[-1]['vx_m_s'],final_spin_rad_s=history[-1]['omega_rad_s'],
                      final_sinkage_m=history[-1]['sinkage_m'],motor_work_J=motor_work,
                      mean_valid_slip_ratio=sum(r['slip_ratio'] for r in valid)/len(valid) if valid else None,
                      reference_surface_z_m=reference_surface,frames=len(manifest),probe_only=args.probe,smoke_only=args.smoke,bed_only=args.bed_only,
                      note='Bed/test only' if args.probe or args.smoke or args.bed_only else 'Transient symmetric vehicle model; uncalibrated coarse granular material.')
        bed_positions=np.asarray(bt.Positions());bed_velocity=np.asarray(bt.Velocities())
        result['bed_checks']=dict(mean_z_m=float(np.mean(bed_positions[:,2])),
                                 rms_speed_m_s=float(np.sqrt(np.mean(np.sum(bed_velocity**2,axis=1)))),
                                 max_grain_speed_m_s=float(max_v.GetValue()),contact_count=int(solver.GetNumContacts()))
        result['steps_estimated']=result['physical_time_s']/dt
        result['mean_step_wall_ms']=1000*result['simulation_wall_s']/result['steps_estimated']
        atomic_json(out/'result.json',result)
        state.update(status='completed',stage='probe_complete' if args.probe or args.smoke else 'drive_complete',
                     result=result,physical_time_s=result['physical_time_s'],eta_seconds=0)
        save(); solver.ShowTimingStats();solver.ShowThreadCollaborationStats()
    except BaseException as exc:
        state.update(status='failed',error=str(exc))
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        save(); raise

if __name__ == '__main__':
    main()
