#!/usr/bin/env python3
"""CPU replay of frozen known-size geometry and original DA3/DASC canonical caches.
No model loading, no GPU, no fitting. Optional redacted public RGB is not used to regenerate q.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1]
GEOM=ROOT/'scripts/geometry_anchor'
sys.path.insert(0,str(GEOM))
from geometry_anchor_predict import geom_one
LOCK=GEOM/'locked_rgb_corners.json'
PROTO=GEOM/'geometry_stage_protocol.json'
ARCH=ROOT/'results/geometry_anchor'
REAL=ROOT/'results/real_nearfield'
PHOTOS=ROOT/'assets/real_nearfield/photo_manifest.csv'
CAL=ROOT/'results/frozen_calibration.json'
METHODS=('DA3','DASC','Geometry_only','DA3_geometry_anchor')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readjson(p):return json.loads(p.read_text(encoding='utf-8'))
def readcsv(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def writecsv(p,rr):
 with p.open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def writejson(p,val):
 with p.open('x',encoding='utf-8') as f:json.dump(val,f,ensure_ascii=False,indent=2,allow_nan=False)
def summarize(rows,method,scope,level='all'):
 valid=[r for r in rows if r[method+'_median_m'] is not None]
 z=np.array([r['reference_m'] for r in valid]); p=np.array([r[method+'_median_m'] for r in valid]);e=p-z
 return {'scope':scope,'nominal_rear_level':level,'method':method,'n':len(e),'n_distinct_reference_levels':len(set(z)),'mae_m':float(np.abs(e).mean()),'rmse_m':float(np.sqrt(np.mean(e*e))),
         'absrel':float(np.mean(np.abs(e)/z)),'delta1':float(np.mean(np.maximum(p/z,z/p)<1.25)),'bias_m':float(e.mean()),'within_10cm_count':int(np.sum(np.abs(e)<=.10))}
def geometric_stage():
 # No measurement manifest, labels, or cached DA3 prediction used here.
 lock=readjson(LOCK);frozen=readjson(ARCH/'frozen_geometry_predictions.json')
 assert sha(LOCK)=='d63ec3ad25bfbf0220c2cb7ef725820fe35be65b367d07f069d747589684b2a6'
 assert sha(ARCH/'frozen_geometry_predictions.json')=='ae551b4bc58d3a12cfb3c3c31898301ffb4b29e740397fb435ffa9ba8d0f4f92'
 assert sha(PROTO)==frozen['protocol_sha256'] and sha(GEOM/'geometry_anchor_predict.py')==frozen['geometry_code_sha256']
 assert lock['depth_label_used'] is False and lock['DA3_output_used'] is False and lock['physical_dimension_used'] is False
 assert (frozen['front_width_mm'],frozen['front_height_mm'])==(20.,100.)
 K=np.array(lock['K_landscape']);D=np.array(lock['D_landscape']);out={}
 delta=0.
 for r,old in zip(lock['records'],frozen['results']):
  assert r['filename']==old['filename'] and r['photo_sha256']==old['photo_sha256']
  ans=geom_one(r,.020,.100,K,D)
  # New OpenCV versions can differ near the eligibility gate; fail visibly, never silently change archive.
  assert ans['status']==old['status'],(r['filename'],ans['status'],old['status'])
  if ans['roi_median_m'] is not None:
   diff=abs(ans['roi_median_m']-old['roi_median_m']);delta=max(delta,diff)
   assert diff<1e-6,(r['filename'],diff)
  out[r['filename']]={**ans,'photo_sha256':r['photo_sha256'],'roi':r['locator_roi']}
 assert len(out)==24 and sum(v['status']=='accepted' for v in out.values())==18
 return K,out,delta
def replay(out):
 cv2.setNumThreads(1)
 K,geoms,geometric_delta=geometric_stage()
 # Geometry outputs now finalized before loading reference labels and originally frozen canonical q.
 m=readcsv(REAL/'measurement_and_roi_manifest_24.csv')
 pm={r['filename']:r for r in readcsv(PHOTOS)}
 old={(r['filename'],r['method']):r for r in readcsv(REAL/'per_image_24.csv')}
 frozen=readjson(CAL)
 assert sha(CAL)=='520f0232bf7e4435b11dad7eaa1ce7a2747e19331217d05a3e358b15614fe74b'
 assert frozen['knots_m']==[.5,1.5,3.,6.,9.] and frozen['selected_method']=='DA3_distance_scale'
 rows=[];max_old_diff=0.;max_scaled_diff=0.;max_saved_map_diff=0.
 assert len(m)==len(pm)==24 and len(old)==96 and set(pm)==set(geoms)=={r['filename'] for r in m}
 for r in m:
  name=r['filename'];g=geoms[name];pic=pm[name]
  assert r['photo_sha256']==g['photo_sha256']==pic['original_file_sha256']
  public=ROOT/pic['public_rgb_path']
  assert sha(public)==pic['public_file_sha256'];assert pic['wood_geometry_crop_pixels_equal']=='True'
  qp=ROOT/pic['original_canonical_cache_path']
  assert sha(qp)==pic['original_canonical_cache_sha256']
  q=np.load(qp,allow_pickle=False);assert q.shape==(378,504) and q.dtype==np.float32 and np.isfinite(q).all() and np.all(q>0)
  z=float(r['gt_m']);lev=float(r['nominal_rear_m']);off=float(r['surface_offset_m'])
  assert off==.018 and abs(z-(lev-off))<1e-8
  roi=[int(r['roi_'+key]) for key in ['x0','y0','x1','y1']];assert roi==g['roi'];x0,y0,x1,y1=roi
  f=(float(K[0,0])*504/4096+float(K[1,1])*378/3072)/2
  assert abs(f-float(old[(name,'DA3')]['processed_focal_px']))<1e-8
  base=cv2.resize(q*(f/300.),(4096,3072),interpolation=cv2.INTER_LINEAR).astype(np.float32)
  methods={'DA3':base,'DA3_global_scale':base*frozen['global_scale'],
           'DA3_affine':base*frozen['affine'][0]+frozen['affine'][1],
           'DA3_distance_scale':base*np.interp(base,frozen['knots_m'],frozen['distance_scales'])}
  med={}
  for key,x in methods.items():
   v=float(np.median(np.maximum(.001,x[y0:y1,x0:x1]).astype(np.float32)))
   md=abs(v-float(old[(name,key)]['roi_median_m']));max_old_diff=max(max_old_diff,md)
   assert md<=1e-6,(name,key,md);med[key]=v
  geo=g['roi_median_m'];gain=anchor=None;anchored_path=ARCH/'anchored_metric_depth_maps'/(Path(name).stem+'.npy')
  if geo is not None:
   gain=geo/med['DA3'];anchor=float(np.median(np.maximum(.001,base[y0:y1,x0:x1]).astype(np.float64)*gain))
   max_scaled_diff=max(max_scaled_diff,abs(anchor-geo))
   pred=np.load(anchored_path,allow_pickle=False);assert pred.shape==(378,504) and np.isfinite(pred).all() and np.all(pred>0)
   dense=cv2.resize(pred,(4096,3072),interpolation=cv2.INTER_LINEAR)
   e=float(np.max(np.abs(dense.astype(np.float64)-np.maximum(.001,base).astype(np.float64)*gain)))
   max_saved_map_diff=max(max_saved_map_diff,e);assert e<2e-6
   del dense
  else:
   assert not anchored_path.exists()
  one={'filename':name,'reference_m':z,'nominal_rear_m':lev,'geometry_status':g['status'],'geometry_reprojection_rms_px':g.get('reprojection_rms_px'),
       'DA3_median_m':med['DA3'],'DASC_median_m':med['DA3_distance_scale'],'DA3_global_scale_median_m':med['DA3_global_scale'],'DA3_affine_median_m':med['DA3_affine'],
       'Geometry_only_median_m':geo,'DA3_geometry_anchor_median_m':anchor,'geometry_scale_factor':gain}
  rows.append(one)
  del base,methods
 accepted=[r for r in rows if r['geometry_status']=='accepted']
 assert len(accepted)==18
 summary=[summarize(rows,m,'all24_original') for m in METHODS[:2]]+[summarize(accepted,m,'same_accepted_subset') for m in METHODS]
 ref=readcsv(ARCH/'summary.csv');assert len(summary)==len(ref)==6
 for x,y in zip(summary,ref):
  assert (x['scope'],x['method'])==(y['scope'],y['method'])
  for key in ('n','n_distinct_reference_levels','mae_m','rmse_m','absrel','delta1','bias_m','within_10cm_count'):
   assert abs(float(x[key])-float(y[key]))<=3e-6,(x['method'],key,x[key],y[key])
 coverage=[]
 for lev in sorted({r['nominal_rear_m'] for r in rows}):
  rr=[r for r in rows if r['nominal_rear_m']==lev];ok=[r for r in rr if r['geometry_status']=='accepted']
  coverage.append({'nominal_rear_m':lev,'total':len(rr),'accepted':len(ok)})
 if out.exists():raise FileExistsError(out)
 out.mkdir(parents=True)
 writecsv(out/'per_image.csv',rows);writecsv(out/'summary.csv',summary);writecsv(out/'coverage.csv',coverage)
 writejson(out/'audit.json',{'status':'complete','n_images':24,'n_accepted':18,'geometry_max_archive_delta_m':geometric_delta,
             'baseline_max_archive_delta_m':max_old_diff,'geometry_anchor_roi_max_delta_m':max_scaled_diff,'saved_map_full_reconstruction_max_delta_m':max_saved_map_diff,
             'statement':'Archived original-q replay, no model weights loaded, no fitting or target-dependent selection. Only known-size wood ROI accuracy checked; not dense accuracy or generalization.'})
 print('REPLAY_OK',json.dumps(summary,ensure_ascii=False),flush=True)
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,required=True);s=a.parse_args()
 if s.out.exists():raise FileExistsError(s.out)
 replay(s.out.resolve())
if __name__=='__main__':main()
