import unittest
import numpy as np
from maritime.channel_power import band_power


class BandPowerTests(unittest.TestCase):
    def test_analytic_limits(self):
        self.assertEqual(band_power([], []), 0.)
        self.assertAlmostEqual(band_power([3+4j], [1e-6]), 25.)
        self.assertAlmostEqual(band_power([1, -1], [0, 0]), 0.)
        self.assertAlmostEqual(band_power([1, -1], [0, 1/180e3]), 2.)

    def test_matches_frequency_quadrature(self):
        c = np.array([1+.2j, -.8+.1j, .3-.6j])
        tau = np.array([3e-6, 4e-6, 8e-6])
        f = (np.arange(16384)+.5)/16384*180e3-90e3
        h = np.sum(c[None, :] * np.exp(-2j*np.pi*f[:, None]*tau), axis=1)
        self.assertAlmostEqual(band_power(c, tau), float(np.mean(abs(h)**2)), places=8)
        self.assertAlmostEqual(band_power(c, tau+1), band_power(c, tau), places=9)


if __name__ == "__main__":
    unittest.main()
