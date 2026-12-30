import unittest,cv2,numpy as np
from geometry_anchor_predict import geom_one,plane_depth
class Suite(unittest.TestCase):
 def test_synthetic_plane_pose(self):
  K=np.array([[700.,0,320],[0,705.,240],[0,0,1.]])
  D=np.zeros(5);w=.04;h=.21
  obj=np.array([[-w/2,-h/2,0],[w/2,-h/2,0],[w/2,h/2,0],[-w/2,h/2,0]])
  r=np.array([.13,.2,-.07]);t=np.array([.04,.02,.8]);R=cv2.Rodrigues(r)[0]
  obs=cv2.projectPoints(obj,r,t,K,D)[0][:,0,:]
  rec={'undistorted_face_corners_tl_tr_br_bl':obs.tolist(),'locator_roi':[340,235,350,245],'edge_debug':[dict(tolerance_px=2.5)]*4}
  out=geom_one(rec,w,h,K,D)
  self.assertEqual(out['status'],'accepted')
  z=plane_depth(rec['locator_roi'],K,D,R[:,2],R[:,2]@t)
  self.assertAlmostEqual(out['roi_median_m'],float(np.median(z)),places=8)
 def test_front_parallel_axial_not_slant(self):
  K=np.array([[700.,0,320],[0,700,240],[0,0,1.]])
  z=plane_depth([500,500,505,505],K,np.zeros(5),np.array([0.,0,1.]),.75)
  np.testing.assert_allclose(z,.75)
if __name__=='__main__':unittest.main(verbosity=2)
