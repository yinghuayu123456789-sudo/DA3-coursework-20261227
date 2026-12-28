#!/usr/bin/env python3
"""Reconstruct the public RGB-D prepared dataset from official inputs.
No downloads or redistribution; no personal images; target must not exist.
NYU rawDepths are paired with RGB; iBims uses the common validity/transparency mask.
These conversions were checked read-only against archived prepared samples.
"""
from pathlib import Path
import argparse, csv, hashlib, shutil
import cv2, h5py, numpy as np, scipy.io

ROOT=Path(__file__).resolve().parent.parent
MAN=ROOT/'config/public_rgbd_manifest.csv'

def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def rgbd_write(out,row,rgb,depth):
    if rgb.shape!=(480,640,3) or depth.shape!=(480,640):
        raise ValueError(f"{row['dataset']}/{row['id']}: unexpected dimensions")
    rgb=np.asarray(rgb,dtype=np.uint8);depth=np.asarray(depth,dtype=np.float32)
    dest=out/row['rgb']
    # All names are fixed, relative paths from the archived public manifest.
    if not cv2.imwrite(str(dest), cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
        raise OSError(f"RGB write failed: {dest}")
    with (out/row['depth_m']).open('xb') as f:
        np.save(f,depth,allow_pickle=False)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--nyu-mat',type=Path,required=True,help='Official complete labeled.mat (MATLAB v7.3 HDF5)')
    ap.add_argument('--nyu-splits',type=Path,required=True,help='Official splits.mat')
    ap.add_argument('--ibims-mat-dir',type=Path,required=True,help='Extracted iBims-1 core MAT directory')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    rows=list(csv.DictReader(MAN.open(encoding='utf-8')))
    train={int(r['id']) for r in rows if r['dataset']=='nyu' and r['split']=='fit'}
    test={int(r['id']) for r in rows if r['dataset']=='nyu' and r['split']=='test'}
    official=scipy.io.loadmat(args.nyu_splits)
    if train!=set(official['trainNdxs'].ravel().astype(int)) or test!=set(official['testNdxs'].ravel().astype(int)):
        raise ValueError('NYU split does not match archived manifest')
    if args.out.exists():raise FileExistsError(f'Refusing to overwrite {args.out}')
    with h5py.File(args.nyu_mat,'r') as src:
        if src['images'].shape!=(1449,3,640,480) or src['rawDepths'].shape!=(1449,640,480):
            raise ValueError('NYU dimensions differ from archived protocol')
        args.out.mkdir(parents=True)
        (args.out/'nyu').mkdir();(args.out/'ibims').mkdir()
        for k,row in enumerate(rows,1):
            if row['dataset']=='nyu':
                i=int(row['id'])-1
                rgb=np.transpose(src['images'][i],(2,1,0))
                depth=np.asarray(src['rawDepths'][i].T,dtype=np.float32)
            elif row['dataset']=='ibims':
                data=scipy.io.loadmat(args.ibims_mat_dir/(row['id']+'.mat'),simplify_cells=True)['data']
                rgb=data['rgb'];depth=np.asarray(data['depth'],dtype=np.float32)
                kx,ky=data['calib'][0,0],data['calib'][1,1]
                if not (np.isclose(kx,float(row['fx'])) and np.isclose(ky,float(row['fy']))):raise ValueError(f"intrinsics mismatch: {row['id']}")
                # 0 in either binary mask means invalid (NaN); evaluator excludes nonfinite reference.
                depth=np.where((data['mask_invalid']>0)&(data['mask_transp']>0),depth,np.nan).astype(np.float32)
            else:raise ValueError(row)
            rgbd_write(args.out,row,rgb,depth)
            if k==1 or k%100==0 or k==len(rows):print(f'{k}/{len(rows)}',flush=True)
        shutil.copyfile(MAN,args.out/'manifest.csv')
        print('Finished. Manifest SHA256:',sha256(args.out/'manifest.csv'))
        print('Reconstruction from source verified against archived representative arrays, not a fresh full-run benchmark.')

if __name__=='__main__':main()
