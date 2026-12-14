# GPU wheel–terrain DEM: code-only example

Three rigid-wheel comparisons on coarse granular terrain: smooth / rapid,
chevron / rapid, and chevron / gentle. The wheel accelerates under a continuous
motor torque; its forward speed and spin are not prescribed during driving.

This repository contains source, setup, input geometry and reproduction notes.
It deliberately contains **no simulation results, particle archives or videos**.

## Model and origin

- Project Chrono [DEM-Engine](https://github.com/projectchrono/DEM-Engine), DEME 3.2.0.
- History-dependent Hertz contact, damping, Coulomb friction and rolling resistance.
- One resolved wheel/soil patch with quarter-vehicle translational mass.
- Four identical independent responses give an illustrative symmetric vehicle.
- 8 mm component spheres, three overlapping spheres per rigid grain; approximately
  528,609 grains / 1,585,827 component spheres in the final setup.
- Rigid radius 0.25 m, width 0.20 m, 200 N nominal wheel load; 0.6 s preparation
  followed by up to 3 s driving. A safe domain-exit condition can end a run early.

The original work used one RTX 5080 under Linux/WSL. Publishing this archive did
not rerun CUDA; the portable entry points received CPU checks only. GPU driver
and package compatibility must be checked on another machine. See
[method and limitations](docs/method.md) and [change history](docs/changes.md).

## Reproduce on Linux

Use an allocated NVIDIA GPU, Python supported by the pinned DEME distribution,
and a compatible CUDA/driver environment. No administrator installation or
driver update is performed by these scripts.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/generate_wheels.py
CUDA_VISIBLE_DEVICES=0 python src/verify_drive.py

# Prepare the shared bed, not a driven-wheel result.
CUDA_VISIBLE_DEVICES=0 python src/run_drive.py --name bed_08 --bed-only \
  --grain-mm 8 --bed-duration 1.6 --contact-mesh geometry/weekend_smooth.obj \
  --dt 0.00000125 --disable-gpu-timers --local-status

CUDA_VISIBLE_DEVICES=0 python src/run_case.py 01-smooth-rapid
CUDA_VISIBLE_DEVICES=0 python src/run_case.py 02-chevron-rapid
CUDA_VISIBLE_DEVICES=0 python src/run_case.py 03-chevron-gentle
```

Replace GPU `0` with your allocation. This archive uses one visible GPU per
solver process; it does not promise a multi-GPU speedup. On two allocated GPUs,
independent cases may run in separate checkouts/workspaces so that JIT caches
and output files are not shared. The scripts do not reserve a shared server GPU.

`run_case.py ... --dry-run` prints the command without importing DEME or starting
CUDA. Existing run directories are not overwritten. A warm bed restores position,
orientation and linear velocity, **not** grain spin or tangential contact history;
these are rebuilt during loading. The original Linux dependency snapshot is in
`environment/original-linux-lock.txt`, not a universal driver compatibility claim.

## Rebuild visual scenes after computing results

```bash
python -m pip install -r requirements-visualization.txt
python src/prepare_textures.py
python src/prepare_vehicle_story.py
python src/prepare_drive_surface.py --run 01_smooth_rapid
python src/render_vehicle_story.py --run 01_smooth_rapid --mode particles \
  --contact-zoom --wheel-readable --preview
```

Repeat surface preparation for each case. Use `--mode vehicle --desert` for the
vehicle view. Rendering needs a working VTK/OpenGL or EGL/OSMesa environment;
on a headless server this is separate from CUDA solver execution. ParaView's
`pvpython --no-mpi` can also run the VTK renderer. The social-video compositor,
synthetic narration, host-specific launch services and previously generated
frames are not included. Grain motion comes from saved DEM data; desert texture,
vehicle body and repeated terrain are explicitly cosmetic. See the method note.

## License

BSD-3-Clause. Upstream source and clump-template attribution are retained in
[NOTICE.txt](NOTICE.txt), [LICENSE](LICENSE), and `provenance.json`.
