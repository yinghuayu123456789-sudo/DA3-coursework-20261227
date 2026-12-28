#!/usr/bin/env python3
"""Portable public reproduction of the DA3 course experiment. Frozen algorithm; only paths, GPU guard, and optional private-board evaluation adapted for portability."""
import argparse,csv,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import cv2,torch
from depth_anything_3.api import DepthAnything3

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'data/public_rgbd'
CKPT=ROOT/'models/da3metric'
KNOTS=np.array([0.5,1.5,3.,6.,9.],float)
NAMES=['DA3','DA3_global_scale','DA3_affine','DA3_distance_scale']
def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def key(s):return hashlib.sha256(('DA3-coursework-v1|'+s).encode()).hexdigest()
def dump(path,data):
    with path.open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvout(path,rows):
    if not rows:raise ValueError(f'empty {path}')
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_split():
    rs=list(csv.DictReader((DATA/'manifest.csv').open()))
    assert len(rs)==1549
    ids=[(x['dataset'],x['id']) for x in rs];assert len(set(ids))==len(ids)
    nyu_train=[x for x in rs if x['dataset']=='nyu' and x['split']=='fit']
    nyu_test=[x for x in rs if x['dataset']=='nyu' and x['split']=='test']
    ibims=[x for x in rs if x['dataset']=='ibims' and x['split']=='test']
    scenes={x['scene'] for x in nyu_train}; assert not scenes.intersection(x['scene'] for x in nyu_test)
    assert (len(nyu_train),len(nyu_test),len(ibims))==(795,654,100)
    val_scenes=set(sorted(scenes,key=key)[:50])
    fit=[x for x in nyu_train if x['scene'] not in val_scenes]
    val=[x for x in nyu_train if x['scene'] in val_scenes]
    assert set(x['scene'] for x in fit).isdisjoint(x['scene'] for x in val)
    bright=sorted(nyu_test,key=lambda x:key('brightness|'+x['id']))[:60]
    return fit,val,nyu_test,ibims,bright
def read_gt(row):
    z=np.load(DATA/row['depth_m'],allow_pickle=False)
    return z
def mask(z):
    return np.isfinite(z)&(z>=.001)&(z<=10.)
def metrics(q,z):
    e=q-z;a=np.abs(e)
    return dict(mae_m=float(a.mean()),rmse_m=float(np.sqrt(np.mean(e**2))),absrel=float(np.mean(a/z)),delta1=float(np.mean(np.maximum(q/z,z/q)<1.25)),bias_m=float(e.mean()))
def image_metrics(q,z):
    m=mask(z)
    if q.shape != z.shape or not m.any() or not np.all(np.isfinite(q[m])&(q[m]>0)):raise RuntimeError('invalid evaluated predictions')
    return metrics(q[m].astype(np.float64),z[m].astype(np.float64))
def group_summary(rows,keys):
    groups={}
    for x in rows: groups.setdefault(tuple(x[k] for k in keys),[]).append(x)
    out=[]
    for k,vs in sorted(groups.items()):
        a={n:v for n,v in zip(keys,k)};a['n_images']=len(vs)
        for metric in ('mae_m','rmse_m','absrel','delta1','bias_m'):a[metric]=float(np.mean([x[metric] for x in vs]))
        out.append(a)
    return out
def features(q):
    """Linear interpolation basis for depth-conditioned multiplicative scale; out-of-range nearest endpoint."""
    idx=np.searchsorted(KNOTS,q,side='right')-1
    idx=np.clip(idx,0,len(KNOTS)-2)
    t=np.clip((q-KNOTS[idx])/(KNOTS[idx+1]-KNOTS[idx]),0,1)
    mat=np.zeros((q.size,len(KNOTS)),np.float64);r=np.arange(q.size)
    mat[r,idx]=1-t;mat[r,idx+1]=t
    return mat*q[:,None]
def regress(fit,cache):
    # Equal images; regular subsampling is fixed to reduce memory/time. Every candidate uses same points.
    Gs=np.zeros((1,1)); hs=np.zeros(1)
    Ga=np.zeros((2,2));ha=np.zeros(2)
    Gd=np.zeros((5,5));hd=np.zeros(5)
    n=0;counts=np.zeros(5)
    for row in fit:
        d=np.load(cache/f"{row['dataset']}_{row['id']}.npy",allow_pickle=False)
        z=read_gt(row)
        pred=d[::4,::4];gt=z[::4,::4];m=mask(gt)
        q=pred[m].astype(np.float64);y=gt[m].astype(np.float64)
        if q.size==0 or not np.all(np.isfinite(q)&(q>0)):raise ValueError(row)
        B=np.column_stack((q,np.ones_like(q))); F=features(q);w=1./q.size
        Gs[0,0]+=w*(q@q);hs[0]+=w*(q@y)
        Ga+=w*(B.T@B);ha+=w*(B.T@y)
        Gd+=w*(F.T@F);hd+=w*(F.T@y)
        counts+=np.count_nonzero(F,axis=0);n+=q.size
    # Fixed modest regularizer toward physical identity factors; bounded range to reduce extrapolation.
    # Candidate gain factors solved by ridge then clipped, not a claim of exact constrained optimum.
    lam=.01*float(np.trace(Gd))/Gd.shape[0]
    scale=float(np.linalg.solve(Gs,hs)[0]);affine=np.linalg.solve(Ga,ha)
    scales=np.clip(np.linalg.solve(Gd+lam*np.eye(5),hd+lam*np.ones(5)),.8,1.2)
    return {'global_scale':scale,'affine':affine.tolist(),'knots_m':KNOTS.tolist(),'distance_scales':scales.tolist(),'ridge':lam,'fit_sampled_pixels':n,'knot_support_sampled_pixels':counts.astype(int).tolist(),'calibration_fit_stride_px':4}
def apply(name,q,p):
    if name=='DA3': x=q
    elif name=='DA3_global_scale':x=q*p['global_scale']
    elif name=='DA3_affine':x=q*p['affine'][0]+p['affine'][1]
    elif name=='DA3_distance_scale':x=q*np.interp(q,p['knots_m'],p['distance_scales'])
    else:raise KeyError(name)
    return np.maximum(.001,x).astype(np.float32)
def load_model():
    if not os.environ.get('CUDA_VISIBLE_DEVICES'):raise RuntimeError('Set CUDA_VISIBLE_DEVICES to exactly one GPU you are authorized to use')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('CUDA unavailable or more than one visible card')
    probe=torch.zeros(1,device='cuda:0'); del probe
    model=DepthAnything3.from_pretrained(str(CKPT))
    if getattr(model,'model_name',None)!='da3metric-large':raise ValueError('wrong checkpoint variant')
    model.to('cuda:0').eval()
    return model
@torch.inference_mode()
def predict(net,bgr,fx,fy):
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    out=net.inference([rgb],process_res=504,process_res_method='upper_bound_resize')
    q=np.asarray(out.depth[0],np.float32)
    h,w=bgr.shape[:2];ph,pw=out.processed_images.shape[1:3]
    if q.shape!=(ph,pw):raise ValueError(f'Depth/processed-image grid {q.shape} versus {(ph,pw)}')
    focal=(float(fx)*pw/w+float(fy)*ph/h)/2
    z=cv2.resize(q*(focal/300.),(w,h),interpolation=cv2.INTER_LINEAR)
    if z.shape!=(h,w) or not np.all(np.isfinite(z)) or np.any(z<=0):raise RuntimeError('invalid metric depth; do not silently clip invalid outputs')
    return z.astype(np.float32)
def sample_image(row):
    bgr=cv2.imread(str(DATA/row['rgb']),cv2.IMREAD_COLOR)
    if bgr is None:raise ValueError(f'cannot open {row}')
    return bgr
def save_pred(path,q):
    # New path only; no overwrite. Crash leaves an explicit partial artefact.
    with path.open('xb') as f:np.save(f,q,allow_pickle=False)
def baseline_phase(net,rows,cache,label):
    for n,row in enumerate(rows,1):
        q=predict(net,sample_image(row),row['fx'],row['fy'])
        save_pred(cache/f"{row['dataset']}_{row['id']}.npy",q)
        if n==1 or n%25==0 or n==len(rows): print(f'PROGRESS {label}: {n}/{len(rows)}',flush=True)
def compare(rows,cache,p,label):
    result=[]
    for row in rows:
        q=np.load(cache/f"{row['dataset']}_{row['id']}.npy",allow_pickle=False)
        z=read_gt(row)
        for m in NAMES:
            result.append(dict(dataset=row['dataset'],split=label,id=row['id'],scene=row['scene'],category=row['category'],method=m,**image_metrics(apply(m,q,p),z)))
    return result
def predicted_depth_bins(rows,cache,p,method,split):
    bins=[0.,.5,1.5,3.,6.,10.,float('inf')]
    out=[]
    for row in rows:
        q=np.load(cache/f"{row['dataset']}_{row['id']}.npy",allow_pickle=False);z=read_gt(row)
        a=apply(method,q,p);valid=mask(z)
        for lo,hi in zip(bins[:-1],bins[1:]):
            m=valid&(z>=lo)&(z<hi)
            if m.any():
                out.append(dict(dataset=row['dataset'],split=split,id=row['id'],method=method,gt_range_m=f'{lo:g}-{hi:g}',n_pixels=int(m.sum()),**metrics(a[m].astype(np.float64),z[m].astype(np.float64))))
    return out
def board_eval(net,run,p):
    geom=ROOT/'data/self_captured/geometry'
    with (geom/'geometry_report.json').open() as f:g=json.load(f)
    fx,fy=g['K'][0][0],g['K'][1][1]
    with (geom/'heldout_reference_points.csv').open() as f:points=list(csv.DictReader(f))
    names=sorted({x['image'] for x in points})
    assert names==['03.jpg','06.jpg','09.jpg','12.jpg','15.jpg']
    board_dir=run/'board_predictions';board_dir.mkdir()
    rows=[];point_rows=[]
    for n in names:
        im=cv2.imread(str(ROOT/'data/self_captured/chessboard'/n),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        if im.shape[1]>im.shape[0]:im=cv2.rotate(im,cv2.ROTATE_90_COUNTERCLOCKWISE)
        assert im.shape[:2]==(4096,3072)
        q=predict(net,im,fx,fy)
        coords=[x for x in points if x['image']==n];assert len(coords)==54
        u=np.array([float(x['u_px_canonical']) for x in coords],np.float32)
        v=np.array([float(x['v_px_canonical']) for x in coords],np.float32)
        z=np.array([float(x['z_ref_m']) for x in coords],np.float64)
        for m in NAMES:
            pred=apply(m,q,p)
            if m in ('DA3',p['selected_method']):
                if not (board_dir/f'{m}_{Path(n).stem}.npy').exists():save_pred(board_dir/f'{m}_{Path(n).stem}.npy',pred)
            values=cv2.remap(pred,u[:,None],v[:,None],cv2.INTER_LINEAR).ravel().astype(np.float64)
            if not np.all(np.isfinite(values)&(values>0)):raise RuntimeError('invalid chessboard')
            rows.append(dict(dataset='chessboard_pnp',split='self_geometry_holdout',id=n,method=m,**metrics(values,z)))
            for i,(zz,pp) in enumerate(zip(z,values)):point_rows.append(dict(image=n,corner_index=i,method=m,z_pnp_m=float(zz),prediction_m=float(pp),signed_error_m=float(pp-zz)))
        print('PROGRESS board',n,flush=True)
    csvout(run/'board_per_image.csv',rows);csvout(run/'board_point_errors.csv',point_rows);csvout(run/'board_summary.csv',group_summary(rows,['dataset','split','method']))
    return rows

def main():
    global DATA, CKPT
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--data',type=Path,default=DATA);ap.add_argument('--checkpoint',type=Path,default=CKPT);ap.add_argument('--include-private-board',action='store_true',help='Requires separately available authorized self-captured data; default skips this phase.')
    args=ap.parse_args();DATA=args.data.resolve();CKPT=args.checkpoint.resolve();run=args.out
    if not (DATA/'manifest.csv').is_file() or not (CKPT/'model.safetensors').is_file():raise FileNotFoundError('Missing prepared public manifest or DA3 checkpoint; see README')
    if run.exists():raise FileExistsError(run)
    run.mkdir(parents=True);cache=run/'baseline_predictions';cache.mkdir()
    cv2.setNumThreads(2);torch.set_num_threads(2)
    fit,val,test,ibims,bright=load_split()
    dump(run/'protocol.json',dict(mode='smoke' if args.smoke else 'formal',cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),checkpoint_sha256=hash_file(CKPT/'model.safetensors'),manifest_sha256=hash_file(DATA/'manifest.csv'),source_commit=(ROOT/'config/DA3_git_commit.txt').read_text().strip(),python=torch.__version__,cuda_runtime=torch.version.cuda,opencv=cv2.__version__,fit_n=len(fit),val_n=len(val),nyu_test_n=len(test),ibims_n=len(ibims),brightness_n=len(bright),depth_range_m=[.001,10.],mask='finite GT in [.001,10] (prepared iBims invalid pixels NaN); identical across methods',macro='equal image metrics',fit_scene_count=len({x['scene'] for x in fit}),val_scene_count=len({x['scene'] for x in val}),image_ids_fit=[x['id'] for x in fit],image_ids_val=[x['id'] for x in val],preprocessing='DA3Metric Large local weights, process_res=504 upper_bound_resize, fx,fy scaled to processed H,W, canonical depth times focal/300, resize prediction to source; lower clip 0.001m for all evaluated variants',predetermined_knots_m=KNOTS.tolist(),selection='fit only on scene-disjoint train; choose smallest validation macro MAE including identity; test data never used to select'))
    net=load_model()
    if args.smoke:
        row=fit[0];q=predict(net,sample_image(row),row['fx'],row['fy']);save_pred(cache/'smoke.npy',q)
        met=image_metrics(q,read_gt(row));dump(run/'smoke.json',dict(id=row['id'],shape=list(q.shape),dtype=str(q.dtype),metrics=met,max_cuda_MiB=torch.cuda.max_memory_allocated()/2**20))
        print('SMOKE_OK',flush=True); return
    # First infer and calibrate only development pool.
    baseline_phase(net,fit,cache,'NYU fit')
    baseline_phase(net,val,cache,'NYU validation')
    p=regress(fit,cache)
    vr=compare(val,cache,p,'validation')
    vs=group_summary(vr,['dataset','split','method'])
    p['selected_method']=min(vs,key=lambda x:(x['mae_m'],NAMES.index(x['method'])))['method']
    p['validation_macro']=vs
    csvout(run/'validation_per_image.csv',vr);csvout(run/'validation_summary.csv',vs);dump(run/'frozen_calibration.json',p)
    print('FROZEN',json.dumps(p,ensure_ascii=False),flush=True)
    baseline_phase(net,test,cache,'NYU test')
    baseline_phase(net,ibims,cache,'iBims test')
    tr=compare(test,cache,p,'test')+compare(ibims,cache,p,'external_analysis')
    csvout(run/'public_per_image.csv',tr);csvout(run/'public_summary.csv',group_summary(tr,['dataset','split','method']))
    bins=[]
    for m in dict.fromkeys(['DA3',p['selected_method'],'DA3_distance_scale']):
        bins+=predicted_depth_bins(test,cache,p,m,'nyu_test')+predicted_depth_bins(ibims,cache,p,m,'ibims_external')
    csvout(run/'distance_per_image.csv',bins);csvout(run/'distance_summary.csv',group_summary(bins,['dataset','split','method','gt_range_m']))
    # Matched 60-image digital attenuation; all parameters already frozen.
    bright_rows=[]
    for n,row in enumerate(bright,1):
        bgr=sample_image(row);z=read_gt(row)
        for level in (100,70,40):
            q=np.load(cache/f"nyu_{row['id']}.npy",allow_pickle=False) if level==100 else predict(net,np.rint(bgr.astype(np.float32)*level/100).astype(np.uint8),row['fx'],row['fy'])
            for m in dict.fromkeys(['DA3',p['selected_method'],'DA3_distance_scale']):
                bright_rows.append(dict(dataset='nyu',split='brightness_paired60',id=row['id'],method=m,brightness_pct=level,**image_metrics(apply(m,q,p),z)))
        if n==1 or n%10==0:print(f'PROGRESS brightness {n}/{len(bright)}',flush=True)
    csvout(run/'brightness_per_image.csv',bright_rows);csvout(run/'brightness_summary.csv',group_summary(bright_rows,['dataset','split','method','brightness_pct']))
    if args.include_private_board: board_eval(net,run,p)
    dump(run/'completed.json',{'status':'complete','private_board_included':args.include_private_board,'selected_method':p['selected_method'],'actual_gpu_count':torch.cuda.device_count(),'max_cuda_MiB':torch.cuda.max_memory_allocated()/2**20,'unix_time':time.time()})
    print('FORMAL_OK',flush=True)
if __name__=='__main__':main()
