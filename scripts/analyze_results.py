#!/usr/bin/env python3
"""Re-analyze archived or freshly reproduced public metrics (CPU only)."""
from pathlib import Path
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE='DA3';AD='DA3_distance_scale'
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(p,rs):
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def summarize(rs):
    d={}
    for r in rs:
        if r['method'] in (BASE,AD):d.setdefault((r['dataset'],r['id']),{})[r['method']]=r
    case=[];stat={}
    for ds in ('nyu','ibims'):
        dif=sorted([(float(x[AD]['mae_m'])-float(x[BASE]['mae_m']),i,x) for (a,i),x in d.items() if a==ds],key=lambda a:(a[0],a[1]))
        vals=np.array([x[0] for x in dif])
        s=dict(n=len(vals),improved=int((vals<0).sum()),worse=int((vals>0).sum()),tied=int((vals==0).sum()),median_delta_mae_m=float(np.median(vals)),mean_delta_mae_m=float(vals.mean()))
        if ds=='nyu':
            groups={}
            for delta,i,x in dif:groups.setdefault(x[BASE]['scene'],[]).append(delta)
            gs=list(groups.values());sums=np.array([sum(v) for v in gs]);counts=np.array([len(v) for v in gs])
            ids=np.random.default_rng(20261227).integers(0,len(gs),size=(2000,len(gs)))
            means=sums[ids].sum(axis=1)/counts[ids].sum(axis=1)
            s['cluster_bootstrap_95_interval_m']=np.quantile(means,[.025,.975]).tolist();s['scene_count']=len(gs)
        stat[ds]=s
        for (delta,i,x),label in ((dif[0],'largest_improvement'),(dif[-1],'largest_regression')):
            case.append(dict(dataset=ds,id=i,selection=label,category=x[BASE]['category'],base_mae_m=float(x[BASE]['mae_m']),corrected_mae_m=float(x[AD]['mae_m']),delta_mae_m=delta,base_bias_m=float(x[BASE]['bias_m']),corrected_bias_m=float(x[AD]['bias_m'])))
    return stat,case
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,default=Path(__file__).resolve().parent.parent/'results');ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    stat,case=summarize(rows(a.results/'public_per_image.csv'))
    (a.out/'paired_analysis.json').write_text(json.dumps(stat,indent=2),encoding='utf-8');write_csv(a.out/'case_selection.csv',case)
    s=rows(a.results/'public_summary.csv')
    fig,ax=plt.subplots(figsize=(8,3.2),layout='constrained')
    datasets=['nyu','ibims'];names=[BASE,'DA3_global_scale','DA3_affine',AD];labels=['DA3','Global scale','Affine','DASC']
    for i,(name,label) in enumerate(zip(names,labels)):
        vals=[float(next(r['mae_m'] for r in s if r['dataset']==ds and r['method']==name)) for ds in datasets]
        xs=np.arange(2)+(i-1.5)*.18
        bars=ax.bar(xs,vals,.17,label=label,color=['.25','.45','.65','.83'][i],edgecolor='black',linewidth=.5)
        ax.bar_label(bars,fmt='%.3f',fontsize=8,padding=2)
    ax.set_xticks([0,1],['NYU (654)','iBims-1 (100)']);ax.set_ylim(0,.30);ax.set_ylabel('Macro MAE (m)');ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=4,frameon=False)
    fig.savefig(a.out/'public_mae.png',dpi=220);plt.close(fig)
    print(json.dumps(stat,indent=2))
if __name__=='__main__': main()
