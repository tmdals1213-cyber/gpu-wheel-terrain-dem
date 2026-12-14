"""Rendering-only procedural appearance; no additional simulated grains."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'media/surface_assets';out.mkdir(parents=True,exist_ok=True)

rng=np.random.default_rng(427);n=2048
fine=gaussian_filter(rng.normal(size=(n,n)).astype('float32'),.5)
fine/=fine.std()
mid=gaussian_filter(rng.normal(size=(n,n)).astype('float32'),7);mid/=mid.std()
coarse=gaussian_filter(rng.normal(size=(n,n)).astype('float32'),45);coarse/=coarse.std()
tone=np.clip(1+.09*fine+.04*mid+.025*coarse,.68,1.3)
rgb=np.clip(tone[...,None]*np.array([168,139,97]),0,255).astype('uint8')
Image.fromarray(rgb).save(out/'sand_albedo.png')
gy,gx=np.gradient(fine)
norm=np.stack([-.45*gx,-.45*gy,np.ones_like(gx)],axis=-1)
norm/=np.linalg.norm(norm,axis=-1,keepdims=True)
Image.fromarray(np.clip((norm*.5+.5)*255,0,255).astype('uint8')).save(out/'sand_normal.png')

out=ROOT/'media/vehicle_story';out.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(103);n=1024
fine=rng.normal(0,1,(n,n));coarse=gaussian_filter(rng.normal(0,1,(n,n)),7,mode='wrap');coarse/=coarse.std()
tone=1+.035*fine+.012*coarse
rgb=tone[:,:,None]*np.array([219,189,137])[None,None,:]
Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(out/'desert_albedo.png')
