#!/usr/bin/env python3
"""Geometry-only known rectangle single-image depth; no depth labels or neural predictions."""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np,cv2
HERE=Path(__file__).resolve().parent
LOCK=HERE/'locked_rgb_corners.json'
PROTO=HERE/'geometry_stage_protocol.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plane_depth(roi,K,D,n,c):
 a,b,x1,y1=map(int,roi)
 xx,yy=np.meshgrid(np.arange(a,x1,dtype=np.float64),np.arange(b,y1,dtype=np.float64))
 uv=np.stack((xx.ravel(),yy.ravel()),axis=-1)
 u=cv2.undistortPoints(uv[:,None,:],K,D)[:,0,:]
 den=u@n[:2]+n[2]
 z=c/den
 if not np.isfinite(z).all() or not (z>0).all():return None
 return z
def rms(pred,obs):
 return float(np.sqrt(np.mean(np.sum((pred-obs)**2,axis=1))))
def geom_one(rec,width_m,height_m,K,D):
 obs=np.array(rec['undistorted_face_corners_tl_tr_br_bl'],np.float64)
 obj=np.array([[-width_m/2,-height_m/2,0],[width_m/2,-height_m/2,0],
               [width_m/2,height_m/2,0],[-width_m/2,height_m/2,0]],np.float64)
 zero=np.zeros(5)
 nsol,rv,tv,*other=cv2.solvePnPGeneric(obj,obs,K,zero,flags=cv2.SOLVEPNP_IPPE)
 if nsol<=0:return dict(status='rejected_no_planar_solution',roi_median_m=None,reprojection_rms_px=None,solution_count=0)
 threshold=max(4.5,2*max(e['tolerance_px'] for e in rec['edge_debug']))
 feasible=[]
 for r,t in zip(rv,tv):
  R=cv2.Rodrigues(r)[0];t=t.reshape(3);n=R[:,2];c=float(n@t)
  if c<=0 or not ((obj@R.T+t)[:,2]>0).all():continue
  pred=cv2.projectPoints(obj,r,t,K,zero)[0][:,0,:]
  error=rms(pred,obs);z=plane_depth(rec['locator_roi'],K,D,n,c)
  if z is None or error>threshold:continue
  feasible.append((error,float(np.median(z)),float(np.quantile(z,.25)),float(np.quantile(z,.75))))
 if not feasible:return dict(status='rejected_reprojection_or_physical_gate',roi_median_m=None,reprojection_rms_px=None,solution_count=0,reprojection_threshold_px=threshold)
 feasible.sort();error,med,q25,q75=feasible[0]
 close=[x for x in feasible if x[0]-error<=1.]
 span=max(x[1] for x in close)-min(x[1] for x in close)
 status='accepted' if span<=max(.05,.10*med) else 'rejected_ambiguous_plane_depth'
 return dict(status=status,roi_median_m=med if status=='accepted' else None,
             geometry_candidate_roi_median_m=med,roi_q25_m=q25,roi_q75_m=q75,reprojection_rms_px=error,
             reprojection_threshold_px=threshold,solution_count=len(feasible),close_solution_depth_span_m=span)
def main():
 a=argparse.ArgumentParser(description=__doc__)
 a.add_argument('--front-width-mm',required=True,type=float)
 a.add_argument('--front-height-mm',required=True,type=float)
 a.add_argument('--dimension-source',required=True,help='Record confirmed user measured FRONT face sizes, not rear thickness')
 a.add_argument('--out',required=True,type=Path)
 s=a.parse_args()
 if not (np.isfinite(s.front_width_mm) and np.isfinite(s.front_height_mm) and s.front_width_mm>0 and s.front_height_mm>0 and len(s.dimension_source.strip())>=5):raise ValueError('Require actual measured front sizes and source.')
 lock=json.loads(LOCK.read_text());K=np.array(lock['K_landscape']);D=np.array(lock['D_landscape'])
 if lock['status']!='FROZEN_RGB_ONLY_BEFORE_PHYSICAL_DIMENSIONS_AND_DEPTH_SCORING':raise ValueError('Need RGB-locked corners')
 out=s.out.resolve()
 if out.exists() or out.parent!=HERE:raise ValueError('new variant output directory required')
 out.mkdir()
 results=[]
 for r in lock['records']:
  info=geom_one(r,s.front_width_mm/1000,s.front_height_mm/1000,K,D)
  results.append(dict(filename=r['filename'],photo_sha256=r['photo_sha256'],face_visibility=r['face_visibility'],**info))
 meta=dict(rgb_lock_sha256=sha(LOCK),protocol_sha256=sha(PROTO),geometry_code_sha256=sha(__file__),
           front_width_mm=s.front_width_mm,front_height_mm=s.front_height_mm,dimension_source=s.dimension_source,
           n_images=len(results),n_accepted=sum(r['status']=='accepted' for r in results),results=results,
           statement='Predictions generated solely from RGB face geometry with measured size and prior approximate camera; no true depths, DA3 output, tuning, or scoring.')
 with (out/'frozen_geometry_predictions.json').open('x',encoding='utf-8') as f:json.dump(meta,f,indent=2,ensure_ascii=False,allow_nan=False)
 print(json.dumps({'n_images':len(results),'n_accepted':meta['n_accepted'],'sha256':sha(out/'frozen_geometry_predictions.json')},indent=2))
if __name__=='__main__':main()
