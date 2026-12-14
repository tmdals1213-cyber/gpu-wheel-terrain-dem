# Physics, diagnostics and interpretation

For one wheel, `(M/4) x_ddot = Fx`, `(M/4) z_ddot = Fz - (M/4) g` and
`Iw omega_dot = tau_motor + tau_contact`. `M = 4 * 200 / 9.81 kg`.
The illustrative motor uses 30 N m stall torque, 1.6 rad/s no-load speed and
a smooth throttle ramp of 0.1 s (rapid) or 1.5 s (gentle). Comparing these ramps
over the same duration does not impose equal motor energy.

The contact model is history-dependent Hertz elasticity/damping, tangential
friction capped by Coulomb friction, and rolling resistance. E = 1 GPa,
nu = 0.3, grain density = 2600 kg/m3, soil friction = 0.5, wheel/soil friction
= 0.8, restitution = 0.4 (soil) / 0.6 (wheel/soil), rolling coefficient = 0.01.
These are illustrative inputs, not fitted natural-sand parameters.

`SetDEME2MeshBehavior(True)` selects the legacy triangle-contact behavior in
DEME 3.2.0. It does not revert the whole solver. The solver source is unmodified.
The step at 8 mm is 1.25 microseconds. Smaller constituent spheres change both
the granular material and numerical cost; the 16/12/8 mm series is not a CFD
mesh-convergence study. Different wheel surface volumes use the same assigned
mass and inertia to isolate a restricted shape comparison.

Slip is `(R*omega - V)/max(abs(R*omega),abs(V),0.02 m/s)`; averages exclude
samples with both speeds below 0.03 m/s. A mean instantaneous slip is not
generally equal to one minus the ratio of integrated travel to tread travel.
Travel is displacement since release into free driving.

The solver does not save individual contact histories (`SetNoForceRecord`).
The exported interval forces and spin torque are reconstructed from momentum
increments at 10 ms output spacing. They are not instantaneous force chains.
Motor work uses output-time trapezoidal integration, not a microstep energy audit.
The force-history vehicle replay is a consistency check of the same data, not
an independent second simulation or an experimental validation.

There is one physical wheel/soil patch. Chassis pitch, roll, yaw, lateral motion,
suspension, pneumatic deformation and front/rear-wheel rut interaction are absent.
Four rendered wheels repeat the symmetric response. The visual body adds no mass.
Surface reconstruction is a smoothed upper envelope, hiding internal voids and
overhangs; raw clump positions/orientations remain the physical record. Fine sand
texture and dunes add no simulated grains. Continuous rendering repeats a recorded
tail and phase-matches wheel rotation; it does not extend the computed domain.

The verification script checks free motion, continuous motor torque, inertia and
mass scaling against analytical values. It does not establish soil calibration,
force-peak accuracy, statistical significance or a general tire-design ranking.
