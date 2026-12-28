#!/usr/bin/env python3
"""Calibration and held-out chessboard reference depths; no learned-depth model is run."""
import argparse, csv, hashlib, io, json, math
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import numpy as np
import cv2
from PIL import Image, ExifTags
cv2.setNumThreads(1)

def rms(a,b): return float(np.sqrt(np.mean(np.sum((a.reshape(-1,2)-b.reshape(-1,2))**2,axis=1))))
def aslist(a): return np.asarray(a).tolist()
def writecsv(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('zip_path',type=Path); p.add_argument('out',type=Path)
    args=p.parse_args()
    out=args.out
    if out.exists(): raise FileExistsError(f'Refusing to overwrite {out}')
    out.mkdir(parents=True)
    pattern=(9,6); square=0.024; size=(3072,4096)
    held={3,6,9,12,15}
    obj=np.zeros((54,3),np.float32); obj[:,:2]=np.mgrid[0:9,0:6].T.reshape(-1,2)*square
    names=[]; image_points={}; metadata={}; failures=[]
    with ZipFile(args.zip_path) as z:
        jpg=sorted(n for n in z.namelist() if n.lower().endswith('.jpg'))
        if [PurePosixPath(n).name for n in jpg] != [f'{i:02d}.jpg' for i in range(1,18)]: raise ValueError('Unexpected archive names')
        for member in jpg:
            name=PurePosixPath(member).name; b=z.read(member)
            with Image.open(io.BytesIO(b)) as pil:
                exif=pil.getexif(); orig=pil.size
                if exif.get(274,1)!=1: raise ValueError(f'{name}: nontrivial EXIF rotation')
                ex=exif.get_ifd(34665)
                metadata[name]={"original_wh":list(orig),"exif_make":str(exif.get(271,'')),"exif_model":str(exif.get(272,'')),"exif_35mm_focal_eq":str(ex.get(41989,'')),"sha256":hashlib.sha256(b).hexdigest(),"rotation":"ccw90" if orig[0]>orig[1] else "none"}
            im=cv2.imdecode(np.frombuffer(b,dtype=np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            if im is None: raise RuntimeError(name)
            if im.shape[1]>im.shape[0]: im=cv2.rotate(im,cv2.ROTATE_90_COUNTERCLOCKWISE)
            if im.shape[:2] != (size[1],size[0]): raise ValueError(f'{name}: unexpected size')
            gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            small=cv2.resize(gray,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH|cv2.CALIB_CB_NORMALIZE_IMAGE|cv2.CALIB_CB_FAST_CHECK
            ok,c=cv2.findChessboardCorners(small,pattern,flags)
            detector='classic'
            if not ok:
                ok,c=cv2.findChessboardCornersSB(small,pattern,cv2.CALIB_CB_NORMALIZE_IMAGE)
                detector='SB_fallback'
            if not ok:
                failures.append(name);print('FAIL',name,flush=True); continue
            c=cv2.cornerSubPix(gray,c*2,(11,11),(-1,-1),(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,50,1e-4)).astype(np.float32)
            names.append(name);image_points[name]=c
            metadata[name]['detector']=detector
            v=im.copy(); cv2.drawChessboardCorners(v,pattern,c,True)
            cv2.imwrite(str(out/f'{name[:-4]}_corners.jpg'),cv2.resize(v,(768,1024)))
            print('detected',name,detector,flush=True)
    if failures: raise RuntimeError(f'Incomplete corner detection: {failures}. Do not silently change holdout split.')
    cal=[n for n in names if int(n[:2]) not in held]
    test=[n for n in names if int(n[:2]) in held]
    def calibrate(sub):
        return cv2.calibrateCamera([obj.copy() for _ in sub],[image_points[n] for n in sub],size,None,None)
    err,K,dist,rv,tv=calibrate(cal)
    def pose(name,k,d,ids=None):
        if ids is None: ids=np.arange(len(obj))
        ok,r,t=cv2.solvePnP(obj[ids].copy(),image_points[name][ids].copy(),k,d,flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok: raise RuntimeError(f'{name}: solvePnP failed')
        R=cv2.Rodrigues(r)[0]
        points=(R@obj.astype(np.float64).T+t.reshape(3,1)).T
        if np.any(points[:,2]<=0): raise RuntimeError(f'{name}: negative depth')
        proj=cv2.projectPoints(obj,r,t,k,d)[0]
        center=R@obj.mean(axis=0).astype(np.float64)+t.reshape(3)
        return points,proj,center,r,t
    cal_rms={n:rms(image_points[n],cv2.projectPoints(obj,r,t,K,dist)[0]) for n,r,t in zip(cal,rv,tv)}
    print('cal RMS',err,'K',K.tolist(),flush=True)
    # Refit intrinsics after leaving out one calibration image at a time, without using any held-out image for intrinsics.
    sens={n:[] for n in test}
    alt={}
    for excluded in cal:
        ae,ak,ad,_,_=calibrate([n for n in cal if n != excluded])
        alt[excluded]={"cal_rms_px":float(ae),"fx_px":float(ak[0,0]),"fy_px":float(ak[1,1])}
        for n in test: sens[n].append(pose(n,ak,ad)[0][:,2])
    rows=[]; summaries=[]; full={}
    fit=np.where((np.arange(54)//9+np.arange(54)%9)%3!=0)[0]
    check=np.where((np.arange(54)//9+np.arange(54)%9)%3==0)[0]
    for name in test:
        pts,pred,c,r,t=pose(name,K,dist)
        _,p_check,cc,_,_=pose(name,K,dist,fit)
        hold_rms=rms(image_points[name],pred)
        cross_rms=rms(image_points[name][check],p_check[check])
        ss=np.asarray(sens[name])
        sdev=np.std(ss,axis=0,ddof=1)
        shift=np.max(np.abs(ss-pts[:,2]),axis=0)
        errors=np.linalg.norm(image_points[name].reshape(-1,2)-pred.reshape(-1,2),axis=1)
        summary={"image":name,"n_points":54,"z_center_m":float(c[2]),"range_center_m":float(np.linalg.norm(c)),"min_z_m":float(pts[:,2].min()),"max_z_m":float(pts[:,2].max()),"pnp_reprojection_rms_px":hold_rms,"held_corner_reprojection_rms_px":cross_rms,"pose_fit_corner_count":len(fit),"pose_check_corner_count":len(check),"split_pose_center_delta_m":float(abs(c[2]-cc[2])),"leave_one_calibration_out_z_std_mean_m":float(np.mean(sdev)),"leave_one_calibration_out_max_abs_shift_m":float(shift.max())}
        summaries.append(summary)
        full[name]={"rvec":aslist(r),"tvec_m":aslist(t)}
        print('held',summary,flush=True)
        for i,((u,v),point) in enumerate(zip(image_points[name].reshape(-1,2),pts)):
            x,y=(metadata[name]['original_wh'][0]-1-float(v),float(u)) if metadata[name]['rotation']=='ccw90' else (float(u),float(v))
            rows.append({"image":name,"corner_index":i,"col":i%9,"row":i//9,"u_px_canonical":float(u),"v_px_canonical":float(v),"u_px_original":x,"v_px_original":y,"z_ref_m":float(point[2]),"range_ref_m":float(np.linalg.norm(point)),"reprojection_error_px":float(errors[i]),"calibration_leave_one_out_z_std_m":float(sdev[i])})
    writecsv(out/'heldout_reference_points.csv',rows)
    writecsv(out/'heldout_geometry_summary.csv',summaries)
    np.savez_compressed(out/'calibration_12_views.npz',K=K,dist=dist,image_size_wh=np.array(size),calibration_filenames=np.array(cal),holdout_filenames=np.array(test),object_points_m=obj,**{f'corners_{n[:-4]}':image_points[n] for n in names})
    doc={"source_archive_sha256":hashlib.sha256(args.zip_path.read_bytes()).hexdigest(),"opencv_version":cv2.__version__,"reported_square_size_m":square,"pattern_inner_corners":list(pattern),"canonical_wh":list(size),"calibration_images":cal,"holdout_images":test,"split_rule":"fixed 03,06,09,12,15 prior to evaluation; held out from camera-intrinsic fitting, not independently measured distances","calibration_rms_px":float(err),"K":aslist(K),"distortion":aslist(dist.ravel()),"calibration_view_rms_px":cal_rms,"leave_one_calibration_out_intrinsics":alt,"self_captured_holdout_geometry":summaries,"poses_holdout":full,"metadata":metadata,"warning":"All z/range references derive from PnP using a reported square size, no independent distance measurements here. Reprojection and leave-one-out assess consistency, not absolute distance accuracy. No DA3/EC-AMDE model inference or fitting was performed. Prior all-image calibration existed; this is a new fixed holdout split for intrinsic estimation. No claims of full-scene dense ground truth."}
    (out/'geometry_report.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__': main()
