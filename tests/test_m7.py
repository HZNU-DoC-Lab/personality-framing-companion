"""Run from the repository root with python -m unittest discover -s tests -p test_m7.py."""
import csv
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_m7", ROOT / "scripts" / "check_m7.py")
m7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m7)


class TestM7(unittest.TestCase):
    def test_all_estimates_and_families(self):
        report = m7.audit()
        self.assertEqual(len(report), 30)
        for name in m7.ANALYSES:
            counts = [sum(r["method"] == method and r["analysis"] == name for r in report)
                      for method in ("Holm", "BH")]
            self.assertEqual(counts, [2, 8])
        endpoint = next(r for r in report if r["analysis"] == "endpoint"
                        and r["model"] == "qwen35_4b" and r["method"] == "Holm")
        self.assertAlmostEqual(endpoint["recalculated_q"], .07878424315136973)
        self.assertGreater(endpoint["reported_lo"], 0)

    def test_correction_order_and_ties(self):
        self.assertEqual(m7.adjust([.25, .0625, .0625, 1], "BH"), [1/3, .125, .125, 1])
        self.assertEqual(m7.adjust([.6, .3], "Holm"), [.6, .6])
        with self.assertRaises(ValueError):
            m7.adjust([float("nan")], "BH")

    def test_reject_corruption(self):
        for name, key, value in [("M7_Holm", "estimate", "0"), ("M7_BH", "q", "0"),
                                 ("M7_BH", "analysis", "task"), ("mean_errors", "n", "49"),
                                 ("availability", "status", "estimated")]:
            with self.subTest(field=key), tempfile.TemporaryDirectory() as td:
                data = Path(td)
                shutil.copytree(m7.DATA / "m7", data / "m7")
                shutil.copy(m7.DATA / "prediction.csv", data)
                path = data / "m7" / (name + ".csv")
                records = m7.rows(path)
                records[0][key] = value
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
                with self.assertRaises(ValueError):
                    m7.audit(data)
