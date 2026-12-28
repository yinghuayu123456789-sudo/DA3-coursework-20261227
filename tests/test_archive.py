from pathlib import Path
import csv,hashlib,json,sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_results import summarize,rows

class ArchivedResults(unittest.TestCase):
    def test_manifest_hash_and_splits(self):
        p=ROOT/'config/public_rgbd_manifest.csv'
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'91c491829823dfa29867fe3015a8f2cac8824e07e96b046cdc244e336b7c6ff1')
        rs=rows(p);self.assertEqual(len(rs),1549)
        self.assertEqual(len({(r['dataset'],r['id']) for r in rs}),1549)
        train=[r for r in rs if r['dataset']=='nyu' and r['split']=='fit']
        test=[r for r in rs if r['dataset']=='nyu' and r['split']=='test']
        self.assertEqual((len(train),len(test)),(795,654))
        self.assertTrue(set(r['scene'] for r in train).isdisjoint(r['scene'] for r in test))
    def test_actual_public_means_and_paired_analysis(self):
        r=rows(ROOT/'results/public_per_image.csv')
        summary=rows(ROOT/'results/public_summary.csv')
        for s in summary:
            group=[float(q['mae_m']) for q in r if q['dataset']==s['dataset'] and q['split']==s['split'] and q['method']==s['method']]
            self.assertEqual(len(group),int(s['n_images']))
            self.assertAlmostEqual(float(np.mean(group)),float(s['mae_m']),places=12)
        stat,case=summarize(r);stored=json.loads((ROOT/'results/paired_analysis.json').read_text())
        self.assertEqual((stat['nyu']['improved'],stat['ibims']['improved']),(429,27))
        for dataset in stored:
            for k,v in stored[dataset].items():np.testing.assert_allclose(stat[dataset][k],v,atol=1e-12)
        old=rows(ROOT/'results/case_selection.csv')
        self.assertEqual([(x['dataset'],x['id']) for x in old],[(x['dataset'],x['id']) for x in case])
    def test_validation_selection(self):
        rr=rows(ROOT/'results/validation_summary.csv')
        frozen=json.loads((ROOT/'results/frozen_calibration.json').read_text())
        self.assertEqual(min(rr,key=lambda x:float(x['mae_m']))['method'],frozen['selected_method'])
        self.assertEqual(frozen['selected_method'],'DA3_distance_scale')
    def test_source_syntax(self):
        for p in (ROOT/'scripts').glob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')

if __name__=='__main__':unittest.main()
