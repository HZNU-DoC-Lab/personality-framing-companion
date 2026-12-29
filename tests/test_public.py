"""No model inference or protected inputs required."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from ipm.io import atomic
from ipm.records import required_records, index
from ipm.statistics.public import holm, recalculate
from ipm.visualization import figures
from ipm.assets import asset


class PublicContract(unittest.TestCase):
    def test_holm_order(self):
        np.testing.assert_allclose(holm([0.4, 0.01, 0.012]), [0.4, 0.03, 0.03])
        with self.assertRaises(ValueError):
            holm([np.nan])

    def test_unavailable(self):
        t = recalculate()
        self.assertEqual(sum(~t["basis"].estimable), 10)
        self.assertEqual(t["precision"].sign_agrees.isna().sum(), 6)
        self.assertTrue(t["prediction"].error_difference.gt(0).all())

    def test_required_file_scope(self):
        with TemporaryDirectory() as d, patch("ipm.assets.ROOT", Path(d).resolve()):
            p = Path(d) / "a.csv"
            p.write_bytes(b"one")
            (Path(d) / "MANIFEST.csv").write_text(
                "path,bytes,sha256\na.csv,3," + hashlib.sha256(b"one").hexdigest() + "\n"
            )
            self.assertEqual(asset("a.csv").read_bytes(), b"one")
            p.write_bytes(b"two")
            with self.assertRaises(ValueError):
                asset("a.csv")

    def test_receipt_index(self):
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            self.assertEqual(len(set(required_records())), 61)
            receipts = {}
            for name in required_records():
                key, sub = name.split("/")
                (root / key).mkdir(exist_ok=True)
                (root / name).write_bytes(name.encode())
                receipts.setdefault(key, {})[sub] = hashlib.sha256(name.encode()).hexdigest()
            for stage, data in receipts.items():
                atomic(root / stage / "receipt.json", dict(stage=stage, files=data))
            self.assertEqual(index(root, "test")["receipts"].keys(), receipts.keys())
            (root / name).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                index(root, "test")

    def test_partial_plot(self):
        with (
            TemporaryDirectory() as tmp,
            patch("sys.argv", ["figures", "--figures", "4", "--formats", "svg", "--out", tmp]),
        ):
            with patch.object(figures, "asset", wraps=asset) as calls:
                figures.main()
                self.assertEqual(
                    [c.args[0] for c in calls.call_args_list], ["data/panels/prediction.csv"]
                )
                self.assertTrue((Path(tmp) / "Figure_4.svg").is_file())
