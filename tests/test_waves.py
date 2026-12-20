import unittest
import numpy as np
from maritime.waves import DirectionalSea, WaveParameters, grid_mesh, moving_pose


class WaveTests(unittest.TestCase):
    def test_motion_through_spatial_slope(self):
        class Plane:
            def elevation(self, x, y, t): return .1*np.asarray(x)-.2*np.asarray(y)
        node=dict(kind="ship",position_m=[0.,0.,0.],travel_velocity_m_s=[5.,0.,0.],mast_m=15.)
        p=moving_pose(Plane(),node,2.)
        normal=np.array([-.1,.2,1.]);normal/=np.linalg.norm(normal)
        np.testing.assert_allclose(p["base"],[10.,0.,1.],atol=1e-12)
        np.testing.assert_allclose(p["antenna"],p["base"]+15*normal,atol=1e-12)
        np.testing.assert_allclose(p["velocity"],[5.,0.,.5],atol=1e-9)

    def test_spectrum_and_repeatability(self):
        a, b = DirectionalSea(), DirectionalSea()
        self.assertAlmostEqual(a.record()["significant_height_from_spectrum_m"], 1.)
        self.assertLess(a.dispersion_error, 1e-12)
        np.testing.assert_array_equal(a.phase, b.phase)
        xy = np.arange(10.)
        self.assertGreater(np.std(a.elevation(0, xy, 0)), .001)
        self.assertGreater(np.std(a.elevation(xy, 0, 0)), .001)
        x, y, vertices, faces = grid_mesh(-10, 10, -10, 10, 2)
        a.prepare_grid(x, y)
        xx, yy = np.meshgrid(x, y)
        np.testing.assert_allclose(a.grid_height(.5), a.elevation(xx, yy, .5), atol=6e-8)
        normal = np.cross(vertices[faces[:, 1]]-vertices[faces[:, 0]], vertices[faces[:, 2]]-vertices[faces[:, 0]])
        self.assertTrue(np.all(normal[:, 2] > 0))

    def test_flat_and_pose_velocity(self):
        sea = DirectionalSea(WaveParameters(significant_height_m=0))
        node = dict(kind="ship", position_m=[100, 20, 0], travel_velocity_m_s=[5, 0, 0], mast_m=15.)
        p = moving_pose(sea, node, 2)
        np.testing.assert_allclose(p["antenna"], [110, 20, 15])
        np.testing.assert_allclose(p["velocity"], [5, 0, 0], atol=1e-8)
        sea = DirectionalSea()
        p = moving_pose(sea, node, 2)
        np.testing.assert_allclose(p["rotation"].T @ p["rotation"], np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(p["antenna"]-p["base"]), 15.)
        a, b = moving_pose(sea, node, 2.001), moving_pose(sea, node, 1.999)
        np.testing.assert_allclose(p["velocity"], (a["antenna"]-b["antenna"])/.002)


if __name__ == "__main__": unittest.main()
