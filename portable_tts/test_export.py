import unittest

import torch
from espnet2.gan_tts.vits.transform import piecewise_rational_quadratic_transform

from portable_tts.export_onnx import inverse_spline


class InverseSplineTest(unittest.TestCase):
    def test_matches_espnet_with_tails_and_endpoints(self):
        rng = torch.Generator().manual_seed(27)
        x = torch.tensor([[[-8.0, -5.0, -3.2, 0.0, 1.5, 5.0, 8.0]]])
        widths, heights, derivatives = (torch.randn(*x.shape, count, generator=rng)
                                        for count in (10, 10, 9))
        expected, _ = piecewise_rational_quadratic_transform(
            x, widths, heights, derivatives, inverse=True, tails="linear", tail_bound=5.0)
        actual = inverse_spline(x, widths, heights, derivatives, 5.0)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
