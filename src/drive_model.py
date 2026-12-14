"""Symmetric four-wheel longitudinal/heave model and bounded motor law.

One DEM wheel carries M/4 translational inertia. Wheel spin inertia excludes
the chassis. Four identical independent soil patches give M*x'' = 4*Fx.
This is a symmetry reduction, not four separately resolved wheel tracks.
"""
import math

G = 9.81
RADIUS = .25
WHEEL_MASS = 100 / G
QUARTER_MASS = 200 / G
VEHICLE_MASS = 4 * QUARTER_MASS
IY = WHEEL_MASS * RADIUS**2 / 2
IX = WHEEL_MASS * (3 * RADIUS**2 + .2**2) / 12
STALL_TORQUE = 30.0
NO_LOAD_OMEGA = 1.6
RAMPS = {'gentle': 1.5, 'rapid': .1}

def throttle(t, start, ramp):
    u = min(1., max(0., (t - start) / ramp))
    return u * u * (3 - 2 * u)

def motor_torque(t, omega, start, ramp):
    return throttle(t, start, ramp) * STALL_TORQUE * min(1., max(0., 1. - omega / NO_LOAD_OMEGA))

def motor_cuda(start, ramp, full_throttle=False):
    """Public family prescription; evaluated on GPU at every DEM time step."""
    pre = (f'const float u = fminf(1.f, fmaxf(0.f, (t - {float(start):.9f}f) / {float(ramp):.9f}f));'
           + ('const float command = 1.f;' if full_throttle else 'const float command = u*u*(3.f-2.f*u);')
           + f'const float drive_torque = command * {STALL_TORQUE:.9f}f * '
             f'fminf(1.f,fmaxf(0.f,1.f-omgBarY/{NO_LOAD_OMEGA:.9f}f));')
    return f'drive_torque / {IY:.12f}f', pre

def analytical_unloaded_omega(t):
    return NO_LOAD_OMEGA * (1 - math.exp(-STALL_TORQUE * t / (IY * NO_LOAD_OMEGA)))

def model_description():
    return dict(vehicle_mass_kg=VEHICLE_MASS,quarter_translational_mass_kg=QUARTER_MASS,
                physical_wheel_mass_kg=WHEEL_MASS,wheel_spin_inertia_kg_m2=IY,
                nominal_wheel_load_N=200.,gravity_m_s2=G,wheel_radius_m=RADIUS,
                motor_stall_torque_Nm=STALL_TORQUE,motor_no_load_rad_s=NO_LOAD_OMEGA,
                maximum_mechanical_power_per_wheel_W=STALL_TORQUE*NO_LOAD_OMEGA/4,
                torque_command_ramp_s=RAMPS,
                equations=['(M/4) x_ddot = Fx_contact', '(M/4) z_ddot = Fz_contact - (M/4) g',
                           'Iw omega_dot = torque_motor + torque_contact_y', 'vehicle Fx = 4 Fx_contact'],
                assumptions=['Four identical wheel loads and statistically identical independent ground patches',
                             'Straight driving; lateral motion, chassis pitch/roll/yaw are constrained',
                             'Rigid wheels; no pneumatic tire deformation or suspension model',
                             'No rear-wheel interaction with the front-wheel rut',
                             'Terrestrial illustrative parameters; not a calibrated VIPER product model'])
