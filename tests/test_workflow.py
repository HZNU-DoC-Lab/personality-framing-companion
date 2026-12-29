"""Software tests. No prompts, corpus records or checkpoints are needed."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ipm.experiments.eligibility import constrain
from ipm.statistics.aggregates import load
from ipm.visualization.panels import frames
from ipm.workflow import ROOT, external, graph, plan, run_stage


class GraphTests(unittest.TestCase):
    def test_dependency_order(self):
        seen = set()
        for key, (_, *deps) in plan([]).items():
            self.assertTrue(set(deps) <= seen)
            seen.add(key)
        self.assertEqual(set(graph()), seen)
        self.assertEqual(len(seen), 24)
        self.assertNotIn("M8B0", plan(["M7"]))
        self.assertNotIn("M1L3", seen)
        self.assertIn("M5G3", seen)
        self.assertNotIn("M6E2", seen)
        self.assertEqual(list(plan(["M2343"])), ["M1D3", "M2343"])

    def test_eligibility(self):
        rows = [dict(set=s, task="T2", parent="held") for s in ["Core", "Companion", "Ambiguous"]]
        self.assertEqual([r["eligibility"] for r in constrain(rows, "held")], ["core_only"])
        self.assertEqual(len(list(constrain(rows, "elsewhere"))), 2)

    def test_input_boundary(self):
        with self.assertRaises(ValueError):
            external(ROOT / "inputs")

    def test_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)

            def abort(d, c):
                (c / "checkpoint").write_text("fixture")
                raise RuntimeError("stop")

            def complete(d, c):
                self.assertEqual((c / "checkpoint").read_text(), "fixture")
                (d / "output").write_text("verified")

            with self.assertRaises(RuntimeError):
                run_stage(base, "trial", "unit", abort)
            (base / "trial.lock").touch()
            with self.assertRaises(FileExistsError):
                run_stage(base, "trial", "unit", complete)
            (base / "trial.lock").unlink()
            self.assertEqual(run_stage(base, "trial", "unit", complete), "written")
            self.assertEqual(run_stage(base, "trial", "unit", abort), "reused")
            with self.assertRaises(ValueError):
                run_stage(base, "trial", "changed", complete)
            (base / "trial/output").write_text("corrupt")
            with self.assertRaises(ValueError):
                run_stage(base, "trial", "unit", complete)

    def test_rebuild_panel_data(self):
        tables = frames(None)
        for name, df in tables.items():
            ref = pd.read_csv(ROOT / "data/panels" / (name + ".csv"))
            if name == "behavior":
                np.testing.assert_allclose(df.accuracy_pp, ref.accuracy_pp, atol=0.000501, rtol=0)
                ref = ref.drop(columns="accuracy_pp")
            pd.testing.assert_frame_equal(df[list(ref)], ref, rtol=5.1e-5, atol=5.01e-6)
        np.testing.assert_array_equal(tables["behavior"].specific, load("behavior").H3)
