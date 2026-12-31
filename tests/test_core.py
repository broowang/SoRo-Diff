import unittest

import numpy as np
import torch

from diffusion_core.bspline import bsplines, spec
from diffusion_core.model import sample
from scripts.monitor_noise import monitor_noise


class CoreTests(unittest.TestCase):
    def test_periodic_basis(self):
        for w in ("inner", "outer"):
            u, v = bsplines(w, np.linspace(0, 1, 11), np.linspace(0, 1, 13))
            self.assertEqual([u.shape[1], v.shape[1]], list(spec(w)["size"])[:2])
            np.testing.assert_allclose(u.sum(1), 1)
            np.testing.assert_allclose(v.sum(1), 1)
            np.testing.assert_allclose(v[0], v[-1], atol=1e-12)

    def test_monitor(self):
        a = monitor_noise()
        self.assertEqual(len(a), 20)
        for k, x in monitor_noise().items():
            self.assertEqual(
                x.shape, (8, 3, 74, 24) if k.endswith("inner") else (8, 3, 80, 48)
            )
            self.assertEqual(x.dtype, np.float32)
            np.testing.assert_array_equal(x, a[k])

    def test_ddim(self):
        times = []

        def denoise(x, t, c):
            times.append(int(t[0]))
            return {w: torch.zeros_like(v) for w, v in x.items()}

        streams = {"outer": {"mask": torch.tensor([[[0.0, 1.0]]])}}
        y, noise = sample(denoise, streams, torch.zeros(1, 3), 306)
        self.assertEqual((len(times), times[0], times[-1]), (50, 999, 0))
        self.assertEqual(float(noise["outer"][0, 0, 0, 0]), 0)
        self.assertTrue(torch.equal(y["outer"], torch.zeros_like(y["outer"])))
