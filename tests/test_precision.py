"""Run the actual hook and cached dose sweep on an artificial CPU decoder."""

import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(
    all(importlib.util.find_spec(k) for k in ("torch", "pyarrow", "statsmodels")),
    "requires experiment packages",
)
class Precision(unittest.TestCase):
    def test_paired_replay(self):
        from types import SimpleNamespace

        import pandas as pd
        import torch

        from ipm.experiments.backend import forward
        from ipm.experiments.inference import MODELS
        from ipm.experiments.precision import ARMS, compare

        class TinyLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.input_layernorm = torch.nn.Identity()
                self.post_attention_layernorm = torch.nn.Identity()
                self.linear = torch.nn.Linear(16, 16)

            def forward(self, x):
                x = x + self.linear(self.input_layernorm(x))
                return x + self.linear(self.post_attention_layernorm(x))

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [torch.nn.Identity() for _ in range(14)] + [TinyLayer()]
                )
                self.embed = torch.nn.Embedding(10, 16)

            def forward(self, input_ids, **unused):
                x = self.embed(input_ids)
                for b in self.layers:
                    x = b(x)
                return SimpleNamespace(logits=x)

        def check_fixture(tmp_path):
            torch.manual_seed(9)
            m = Tiny().eval().requires_grad_(False).bfloat16()
            bank = {
                k: v.numpy()
                for k, v in zip(
                    ["readable", "orthogonal", "full"], torch.linalg.qr(torch.randn(16, 3)).Q.T
                )
            }
            answers = [0, 1]
            key = MODELS[1]
            inputs = []
            for i in range(5):
                for order in [0, 1]:
                    for p, pole in enumerate(["high", "low", "none"]):
                        ids = [i, p + order]
                        x = dict(input_ids=torch.tensor([ids]))
                        z, h = forward(m, x, [13], answers)
                        inputs.append(
                            dict(
                                task=f"T{i + 1}",
                                parent=f"D-{i}-001",
                                model=key,
                                split="D",
                                order=order,
                                set="Core",
                                type="neutral" if p == 2 else "primary",
                                bank="A",
                                target="N",
                                trait="N",
                                facet="N1",
                                format="system",
                                pole=pole,
                                sign=1,
                                prompt=pole,
                                ids=ids,
                                h13=h[13][0].numpy(),
                                Y=float(z[0, 0] - z[0, 1]),
                            )
                        )
            f = pd.DataFrame(inputs)

            def run():
                return compare(
                    m,
                    key,
                    f,
                    {("N", 13, "original"): bank},
                    answers,
                    tmp_path,
                    "fixture",
                    "cpu",
                    tmp_path,
                )

            result = run()
            assert len(result) == 840 and len(result[result.dose == 0]) == 120
            assert set(result.arm) == set(ARMS)
            assert result.requested_mismatch.max() < 1e-5
            assert result[result.precision == "fp32"].realized_mismatch.max() < 1e-5
            assert result[result.precision == "bf16"].realized_mismatch.max() > 1e-5
            assert (result[result.dose == 0].E == 0).all()
            assert not any(
                layer._forward_hooks or layer._forward_pre_hooks for layer in m.modules()
            )
            from ipm.experiments.inference import edit_trials
            from ipm.statistics.audit import audit_edits, comparison
            from ipm.statistics.estimates import dose_outputs
            from ipm.statistics.inference import slopes

            extra = []
            for row in inputs:
                ids = [row["ids"][0], row["ids"][1] + 4]
                z, h = forward(m, dict(input_ids=torch.tensor([ids])), [13], answers)
                extra.append(
                    dict(
                        row,
                        parent=row["parent"] + "-002",
                        ids=ids,
                        h13=h[13][0].numpy(),
                        Y=float(z[0, 0] - z[0, 1]),
                    )
                )
            multi = pd.DataFrame(inputs + extra)

            def formal(edge):
                return pd.concat(
                    edit_trials(
                        m,
                        key,
                        multi,
                        {("N", 13, "original"): bank},
                        answers,
                        tmp_path,
                        "synthetic",
                        "cpu",
                        edge=edge,
                    ),
                    ignore_index=True,
                )

            bf = formal(False)
            fp = formal(True)
            assert not audit_edits(bf, False).actual_match.all()
            assert audit_edits(fp, True).actual_match.all()
            assert len(comparison(bf, fp)) == len(bf) == 840
            for frame in (bf, fp):
                assert len(slopes(frame)[0]) == 40
                dose_outputs(frame, tmp_path)
            m.forward = lambda **k: self.fail("unexpected second compute")
            pd.testing.assert_frame_equal(run(), result, check_exact=True)
            pd.testing.assert_frame_equal(formal(True), fp, check_exact=True)
            f["split"] = "R"
            with self.assertRaises(PermissionError):
                run()

        with tempfile.TemporaryDirectory() as directory:
            check_fixture(Path(directory))
