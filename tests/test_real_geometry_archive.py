from pathlib import Path
import sys,unittest,csv,json,hashlib,tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from reproduce_real import geometric_stage,replay
sys.path.insert(0,str(ROOT/'scripts/geometry_anchor'))
from test_geometry_synthetic import Suite as SyntheticGeometry
class RealGeometryArchiveTests(unittest.TestCase):
 def test_geometry_without_labels(self):
  _,g,d=geometric_stage()
  self.assertEqual(len(g),24)
  self.assertEqual(sum(x['status']=='accepted' for x in g.values()),18)
  self.assertLess(d,1.e-6)
 def test_frozen_real_replay(self):
  with tempfile.TemporaryDirectory() as p:
   out=Path(p)/'replay'
   replay(out)
   a=json.loads((out/'audit.json').read_text())
   self.assertEqual((a['n_images'],a['n_accepted']),(24,18))
   self.assertLess(a['baseline_max_archive_delta_m'],1.e-6)
   self.assertLess(a['geometry_anchor_roi_max_delta_m'],1.e-6)
if __name__=='__main__':unittest.main()
