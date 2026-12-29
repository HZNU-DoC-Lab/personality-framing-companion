"""CPU fixtures with independent toy tensors, no model downloads."""

import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class Interventions(unittest.TestCase):
    def test_edit_lifetime(self):
        import torch

        from ipm.experiments.backend import residual_edit

        transform = torch.nn.Identity()
        x = torch.zeros((2, 3, 4))
        with residual_edit(transform, torch.ones(4)):
            y = transform(x)
        self.assertTrue(torch.equal(y[:, :-1], x[:, :-1]))
        self.assertTrue(y[:, -1].eq(1).all())
        self.assertTrue(transform(x).eq(0).all())

    def test_gradient(self):
        from types import SimpleNamespace

        import torch

        from ipm.experiments.gradients import derivatives

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([torch.nn.Identity()])

            def forward(self, x, use_cache=False):
                return SimpleNamespace(logits=self.layers[0](x) * 2)

        net = Net()
        _, g = derivatives(net, {"x": torch.zeros(1, 2, 3)}, [0], [0, 1], [1])
        self.assertEqual(g[0].tolist(), [[2.0, -2.0, 0.0]])
        self.assertEqual(len(net.layers[0]._forward_hooks), 0)

    def test_fp16_basis(self):
        import torch

        from ipm.experiments.directions import author_bank

        rng = torch.Generator().manual_seed(6)
        high = torch.randn(8, 12, generator=rng)
        weights = torch.randn(4, 12, generator=rng)
        with tempfile.TemporaryDirectory() as directory:
            bank, qc = author_bank(
                Path(directory) / "test.pt",
                "toy",
                high,
                torch.zeros_like(high),
                torch.eye(12),
                weights,
            )
            self.assertEqual(qc["qr_columns"], 4)
            for v in bank.values():
                self.assertAlmostEqual(float(torch.as_tensor(v).norm()), qc["magnitude"], places=5)
