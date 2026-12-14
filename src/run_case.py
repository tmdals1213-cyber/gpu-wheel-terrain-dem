"""Launch one shared-bed comparison; --dry-run never imports DEME or starts CUDA."""
from pathlib import Path
import argparse,json,os,shlex,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('case',choices=['01-smooth-rapid','02-chevron-rapid','03-chevron-gentle'])
    ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--name')
    args=ap.parse_args()
    cfg=json.loads((ROOT/('DEM_Granular-RigidBody_GPU_Python_'+args.case)/'case.json').read_text())
    bed=ROOT/cfg['generated_bed']; manifest=bed/'frames.json'
    frame=None
    if manifest.exists():
        items=json.loads(manifest.read_text()); frame=bed/'frames'/items[-1]['clumps_npz']
    elif not args.dry_run:
        ap.error('Shared bed missing; generate bed_08 as described in README.md')
    if frame is not None and not frame.is_file():ap.error('Last bed frame is missing')
    cmd=[sys.executable,str(ROOT/'src/run_drive.py'),'--name',args.name or cfg['name'],
         '--protocol',cfg['protocol'],'--grain-mm',str(cfg['grain_mm']),
         '--contact-mesh',str(ROOT/cfg['contact_mesh']),'--initial-bed',str(frame or bed/'frames/LAST_FRAME.npz'),
         '--drive-duration',str(cfg['drive_duration_s']),'--load-settle',str(cfg['load_settle_s']),
         '--dt',str(cfg['dt_s']),'--sample-interval',str(cfg['sample_interval_s']),
         '--bin-size',str(cfg['bin_size_m']),'--cd-frequency',str(cfg['contact_update_frequency']),
         '--bed-seed',str(cfg['seed']),'--disable-gpu-timers','--local-status']
    print(shlex.join(cmd),flush=True)
    if not args.dry_run:
        if not os.environ.get('CUDA_VISIBLE_DEVICES'):ap.error('Set CUDA_VISIBLE_DEVICES to your allocated GPU')
        subprocess.run(cmd,cwd=ROOT,check=True)
if __name__=='__main__':main()
