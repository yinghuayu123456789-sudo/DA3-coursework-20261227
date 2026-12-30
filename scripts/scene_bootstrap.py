"""Scene-clustered paired MAE bootstrap for archived NYU test. Not a training rerun."""
from pathlib import Path
import argparse,csv,json
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',required=True,type=Path);args=a.parse_args()
 if args.out.exists():raise FileExistsError(args.out)
 with (ROOT/'results/public_per_image.csv').open(encoding='utf-8-sig') as f:allrows=list(csv.DictReader(f))
 r=[x for x in allrows if x['dataset']=='nyu' and x['split']=='test']
 methods=['DA3','DA3_global_scale','DA3_distance_scale']
 table={(x['scene'],x['id'],x['method']):float(x['mae_m']) for x in r}
 ids=sorted({(x['scene'],x['id']) for x in r})
 assert len(ids)==654 and all((s,i,m) in table for s,i in ids for m in methods)
 scenes=sorted({s for s,i in ids}); assert len(scenes)==215
 sizes=np.array([sum(s0==s for s0,i in ids) for s in scenes],dtype=np.float64)
 rng=np.random.default_rng(20261227)
 indices=rng.integers(0,len(scenes),size=(20000,len(scenes)))
 denom=sizes[indices].sum(axis=1)
 results={}
 for baseline in methods[:2]:
  d=np.array([table[(s,i,'DA3_distance_scale')]-table[(s,i,baseline)] for s,i in ids])
  sums=np.array([sum(val for (s0,_),val in zip(ids,d) if s0==s) for s in scenes])
  boot=sums[indices].sum(axis=1)/denom
  results[baseline]={'n_images':len(d),'n_scenes':len(scenes),'mean_delta_m':float(d.mean()),'median_delta_m':float(np.median(d)),
     'improved':int((d<0).sum()),'worsened':int((d>0).sum()),'percentile_ci95_m':np.quantile(boot,[.025,.975]).tolist()}
 data={'seed':20261227,'replicates':20000,'method':'Resample scenes with replacement (sorted scene IDs); retain all images for every drawn scene, image-equal macro per resample; paired DASC minus comparator. Same bootstrap draws for both.', 'results':results}
 args.out.parent.mkdir(parents=True,exist_ok=True)
 with args.out.open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
 print(json.dumps(data,indent=2))
if __name__=='__main__':main()
