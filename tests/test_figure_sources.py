import unittest

import numpy as np
import pandas as pd

from ipm.statistics.aggregates import ROOT, load
from ipm.visualization.figures import TABLES


def source(name):
    return pd.read_csv(ROOT / "data" / "panels" / (name + ".csv"))


class FigureSources(unittest.TestCase):
    def test_panel_tables(self):
        self.assertEqual(sum(len(source(k)) for k in TABLES), 62)
        self.assertEqual(set(TABLES), {p.stem for p in (ROOT / "data" / "panels").glob("*.csv")})

    def test_behavior(self):
        fields = ["model", "task"]
        s = source("behavior").set_index(fields).sort_index()
        a = load("behavior").set_index(fields).sort_index()
        acc = load("accuracy").set_index(fields).sort_index()
        self.assertTrue(a.index.equals(s.index) and acc.index.equals(s.index))
        np.testing.assert_allclose(
            s[["margin", "margin_lo", "margin_hi"]], a[["estimate", "lo", "hi"]], atol=5.01e-6
        )
        np.testing.assert_allclose(s.q, a.q, rtol=5.1e-5)
        np.testing.assert_array_equal(s.detected, a.H1)
        np.testing.assert_array_equal(s.reliable, a.H1 & a.H2)
        np.testing.assert_allclose(s.accuracy_pp, acc.pp, atol=0.000501)

    def test_edits(self):
        keys = ["model", "task", "precision"]
        s = source("interventions").set_index(keys).sort_index()
        a = load("edits")
        for fam, col in [
            ("H6", "removal"),
            ("H7", "transfer"),
            ("H8", "signed"),
            ("strength", "strength"),
        ]:
            x = a[a.family == fam].set_index(keys).sort_index()
            self.assertTrue(s.index.equals(x.index))
            np.testing.assert_allclose(s[col + "_q"], x.q.where(x.estimate.notna()), rtol=5.1e-5)
            if fam in ("H8", "strength"):
                np.testing.assert_allclose(
                    s[[col, col + "_lo", col + "_hi"]], x[["estimate", "lo", "hi"]], atol=5.01e-6
                )

    def test_readout(self):
        s = source("readout")
        a = load("readout")
        np.testing.assert_array_equal(
            s[["model", "task", "selective", "eligible"]],
            a[["model", "task", "selective", "process_eligible"]],
        )
        np.testing.assert_allclose(s.q, a.read_q)

    def test_prediction(self):
        s = source("prediction")
        a = load("prediction")
        np.testing.assert_allclose(
            s[["baseline", "readout", "gradient", "both"]],
            a[["baseline", "R", "G", "both"]],
            atol=5.01e-7,
        )
        np.testing.assert_allclose(
            s[["reduction", "reduction_lo", "reduction_hi"]],
            a[["estimate", "lo", "hi"]],
            atol=5.01e-6,
        )
        np.testing.assert_allclose(s.adjusted_p, a.q, rtol=5.1e-5)

    def test_norms(self):
        s = source("norms")
        self.assertListEqual(list(s.node), ["M6E0", "M6F0", "M6E1", "M6F1", "M8B0"])
        self.assertTrue(s.request.eq(s.pairs).all())
        n = load("norms")
        t = n.groupby(["model", "precision"], sort=False)
        np.testing.assert_array_equal(s.delivered[:4], t.pairs.sum() - t.mismatch.sum())
        self.assertEqual(s.delivered.iloc[4], 73)
