"""Render public, privacy-reviewed RGB copies with archived predictions.
Masked areas in photographs are not inference input; depth outputs are the original archive.
"""
from pathlib import Path
import argparse,csv,json
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
ROOT=Path(__file__).resolve().parent.parent
def rows(path):
 with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,required=True);args=a.parse_args()
 if args.out.exists():raise FileExistsError(args.out)
 m={r['filename']:r for r in rows(ROOT/'results/real_nearfield/measurement_and_roi_manifest_24.csv')}
 photo={r['filename']:r for r in rows(ROOT/'assets/real_nearfield/photo_manifest.csv')}
 allrows=rows(ROOT/'results/geometry_anchor/per_image_geometry_24.csv')
 cal=json.loads((ROOT/'results/frozen_calibration.json').read_text())
 k=np.asarray(json.loads((ROOT/'scripts/geometry_anchor/locked_rgb_corners.json').read_text())['K_landscape'])
 f=(float(k[0,0])*504/4096+float(k[1,1])*378/3072)/2
 wanted=(.2,.25,.5,.6)
 selected=[]
 for lv in wanted:
  rr=[r for r in allrows if float(r['nominal_rear_m'])==lv]
  selected.append(next((r for r in rr if r['geometry_status']=='accepted'),rr[0]))
 fig,axs=plt.subplots(len(selected),4,figsize=(12.7,2.6*len(selected)),layout='constrained',squeeze=False)
 norm=Normalize(vmin=0.,vmax=1.,clip=True);mp=ScalarMappable(norm=norm,cmap='viridis')
 for i,r in enumerate(selected):
  item=photo[r['filename']];r0=m[r['filename']]
  x0,y0,x1,y1=[int(r0['roi_'+x]) for x in ('x0','y0','x1','y1')]
  im=cv2.imread(str(ROOT/item['public_rgb_path']),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
  q=np.load(ROOT/item['original_canonical_cache_path'],allow_pickle=False)
  base=np.maximum(.001,cv2.resize(q*(f/300),(4096,3072),interpolation=cv2.INTER_LINEAR)).astype(np.float32)
  dsc=np.maximum(.001,base*np.interp(base,cal['knots_m'],cal['distance_scales'])).astype(np.float32)
  valid=r['geometry_status']=='accepted';anchor=base*float(r['geometry_scale_factor']) if valid else None
  ax=axs[i];ax[0].imshow(cv2.cvtColor(cv2.resize(im,(1024,768),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
  ax[0].set_title(f"{r['filename']} | approx. ref. {float(r['reference_m'])*100:.1f} cm",fontsize=10)
  for j,name,vals,key in [(1,'DA3',base,'DA3'),(2,'DASC',dsc,'DASC'),(3,'DA3 + known-size anchor',anchor,'DA3_geometry_anchor')]:
   if vals is None:
    ax[j].imshow(np.full((768,1024,3),.91));ax[j].text(.5,.5,'RGB quality gate rejected\nNo geometric estimate',transform=ax[j].transAxes,ha='center',va='center',fontsize=10)
    ax[j].set_title(name,fontsize=10)
   else:
    ax[j].imshow(cv2.resize(vals,(1024,768),interpolation=cv2.INTER_NEAREST),norm=norm,cmap='viridis');ax[j].set_title(f"{name}\nROI {100*float(r[key+'_median_m']):.1f} cm",fontsize=10)
  for j,A in enumerate(ax):
   if j<3 or valid:A.add_patch(Rectangle((x0/4,y0/4),(x1-x0)/4,(y1-y0)/4,fc='none',ec='red',lw=1.6))
   A.axis('off')
 fig.suptitle('Public RGB copies and archive predictions | Only red wood ROI evaluated',fontsize=12)
 fig.colorbar(mp,ax=axs.ravel().tolist(),shrink=.83,label='Depth (m), values >1m saturate for display only')
 args.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.out,dpi=160);plt.close(fig)
if __name__=='__main__':main()
