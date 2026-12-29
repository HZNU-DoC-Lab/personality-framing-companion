import unittest

import numpy as np

from ipm.statistics.aggregates import bh, checks, contrasts, load, slope


class TestResults(unittest.TestCase):
    def test_sign_and_size(self):
        d, c = contrasts([-0.1], [-0.4])
        np.testing.assert_allclose([d, c], [0.3, -0.3])

    def test_before_averaging(self):
        np.testing.assert_allclose(contrasts([1, -1], [2, -2]), [0, -1])

    def test_modes(self):
        self.assertEqual(slope([-1, 0, 1], [-3, 0, 3]), 3)
        self.assertEqual(slope([-1, 0, 1], [-3, 0, 3], True), -3)
        with self.assertRaises(ValueError):
            slope([0], [0])

    def test_multiplicity(self):
        np.testing.assert_allclose(bh([0.2, 0.001, 0.01]), [0.2, 0.003, 0.015])

    def test_missing_tests(self):
        b = load("basis")
        self.assertEqual(len(b), 30)
        self.assertEqual(b.estimate.isna().sum(), 10)
        self.assertTrue(b.loc[b.estimate.isna(), "p"].eq(1).all())
        np.testing.assert_allclose(bh(b.p), b.q)

    def test_doses(self):
        a = load("doses")
        self.assertEqual(len(a), 840)
        self.assertTrue(a["size"].eq(60).all())
        self.assertTrue(a[a.dose == 0]["mean"].eq(0).all())
        self.assertTrue(
            a.groupby(["model", "precision", "task", "mode", "component"])
            .dose.nunique()
            .eq(7)
            .all()
        )

    def test_results(self):
        checks()
