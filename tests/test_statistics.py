"""Small synthetic checks for paired inference. Never used for manuscript estimates."""

import importlib.util
import unittest

import numpy as np
import pandas as pd


@unittest.skipUnless(importlib.util.find_spec("statsmodels"), "requires configs/statistics.txt")
class Statistics(unittest.TestCase):
    def test_contrast_mapping(self):
        from ipm.statistics.inference import contrasts

        rows = [
            dict(
                model="toy",
                task="toy",
                parent="test",
                item="test",
                trait="x",
                facet="x",
                format="x",
                type="primary",
                bank="x",
                order=i,
                pole=p,
                Y=y,
            )
            for i in (0, 1)
            for p, y in [("high", 3.0), ("low", 1.0)]
        ]
        np.testing.assert_equal(contrasts(pd.DataFrame(rows)).delta.values, [2, 2])
        with self.assertRaises(ValueError):
            contrasts(pd.DataFrame(rows[:2]))
        with self.assertRaises(ValueError):
            contrasts(pd.DataFrame(rows + rows))

    def test_adjustment_and_resampling(self):
        from ipm.statistics.inference import adjust, infer

        x = np.array([1.0, 2.0, -1.0, -2.0, 0.0])
        a = infer(x, draws=100, flips=100)
        self.assertEqual(a, infer(x, draws=100, flips=100))
        self.assertEqual(a["p"], 1)
        f = pd.DataFrame(dict(family=["a", "a"], p=[0.01, 0.04]))
        np.testing.assert_allclose(
            adjust(f, ["family"], expected=3, method="holm").q, [0.03, 0.08]
        )

    def test_signed_and_absolute_slopes(self):
        from ipm.statistics.inference import slopes

        rows = []
        for mode in ["transfer", "removal"]:
            for name, k in [("full", -0.5), ("readable", -0.1), ("orthogonal", -0.4)]:
                for dose in [-2, -1, -0.5, 0, 0.5, 1, 2]:
                    x = dose if mode == "transfer" else -dose
                    rows.append(
                        dict(
                            model="toy",
                            task="toy",
                            parent="toy",
                            order=0,
                            layer=0,
                            mode=mode,
                            component=name,
                            basis="A",
                            dose=dose,
                            x=x,
                            E=x * k,
                            base=0.0,
                            edited=x * k,
                            H=0.0,
                            L=0.0,
                            N=0.0,
                            input_id="i",
                            axis_id="a",
                            state_id="s",
                            requested=abs(x),
                            realized=abs(x),
                        )
                    )
        f = pd.DataFrame(rows)
        s, _ = slopes(f)
        np.testing.assert_allclose(s.signed, 0.3)
        np.testing.assert_allclose(s.C, -0.3)
        with self.assertRaises(ValueError):
            slopes(f.iloc[:-1])

    def test_predictive_folds(self):
        from ipm.statistics.inference import m7

        rng = np.random.default_rng(42)
        rows = []
        for task in range(5):
            for parent in range(10):
                for layer in range(3):
                    for mode in ["transfer", "removal"]:
                        for order in range(2):
                            x = rng.normal(size=6)
                            rows.append(
                                dict(
                                    model="toy",
                                    task=str(task),
                                    parent=f"test-{task}-{parent}",
                                    order=order,
                                    layer=layer,
                                    mode=mode,
                                    absY=abs(x[0]),
                                    gap=x[1],
                                    length=abs(x[2]),
                                    R=x[3],
                                    G=x[4],
                                    C=x[5],
                                )
                            )
        f = pd.DataFrame(rows)
        a, b = m7(f, draws=8)
        self.assertEqual((len(a), len(b)), (5, 50))
        self.assertFalse(b.duplicated(["task", "parent"]).any())
        np.testing.assert_allclose(a.estimate.iloc[-1], b.R.mean() - b.G.mean())
        with self.assertRaises(ValueError):
            m7(f.iloc[1:], draws=8)
        shifted = f.copy()
        shifted["parent"] = "R23-R-1-" + shifted.parent.str.split("-").str[-1]
        with self.assertRaises(ValueError):
            m7(shifted, draws=8)

    def test_exact_matrix_permutation(self):
        from ipm.statistics.similarity import compare

        v = np.arange(25.0).reshape(5, 5)
        x = np.triu(v, 1)
        x = x + x.T
        rho, p = compare(x, x)
        self.assertAlmostEqual(rho, 1.0)
        self.assertAlmostEqual(p, 1 / 120)
        with self.assertRaises(ValueError):
            compare(x[:4], x)
