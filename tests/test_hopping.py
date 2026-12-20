import unittest
import numpy as np
from maritime import hopping as h


class HoppingTests(unittest.TestCase):
    def test_power_and_collisions(self):
        p = np.array([[[10., 2.], [3., 12.]]] * 3)
        serving = np.array([0, 1])
        np.testing.assert_allclose(h.sinr(p, [0, 0], serving, 1), [2.5, 4.])
        np.testing.assert_allclose(h.sinr(p, [0, 1], serving, 1), [10., 12.])
        np.testing.assert_allclose(h.sinr(p, [0, 1], np.array([-1, 1]), 1), [0, 12.])

    def test_patterns_and_optimum(self):
        patterns = h.patterns(4)
        self.assertEqual(patterns.shape, (1296, 3, 4))
        np.testing.assert_array_equal(np.sort(patterns, axis=1), np.broadcast_to(np.arange(3)[None, :, None], patterns.shape))
        p = np.ones((3, 4, 4))
        p[:, np.arange(4), np.arange(4)] = 10
        result = h.choose(p, patterns, np.arange(4), 1.)
        score = h.sinr(p, result, np.arange(4), 1.).mean(axis=0).min()
        all_scores = h.sinr(p, patterns, np.arange(4), 1.).mean(axis=1).min(axis=1)
        self.assertEqual(score, all_scores.max())

    def test_causal_and_deterministic(self):
        p = np.random.default_rng(3).uniform(.1, 2, (12, 3, 4, 8))
        serving = h.association(p)
        a = h.adaptive_schedule(p, serving, 1.)
        q = p.copy(); q[6:] *= np.arange(1, 5)[None, None, :, None]
        b = h.adaptive_schedule(q, serving, 1.)
        np.testing.assert_array_equal(a[:6], b[:6])
        np.testing.assert_array_equal(a, h.adaptive_schedule(p, serving, 1.))
        delayed = h.adaptive_schedule(p, serving, 1., 1)
        np.testing.assert_array_equal(delayed[3:6], a[:3])

    def test_unreachable_and_one_cell(self):
        result = h.evaluate(np.zeros((3, 3, 1, 2)), [30], random_seeds=range(1))
        self.assertEqual(result["serving_cell_index"], [-1, -1])
        self.assertEqual(result["algorithms"]["adaptive"]["minimum_sinr_db"], [None, None])
        p = np.ones((3, 1, 1)) * 2
        np.testing.assert_allclose(h.sinr(p, [0], np.array([0]), .5), [4])


if __name__ == "__main__": unittest.main()
