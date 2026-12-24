"""Quick CPU checks, no data or checkpoints needed.   python -m pytest tests"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arch.sadfm_arch import SADFM, make_band_masks, trust_maps


def images(b=1, h=96, w=80):
    torch.manual_seed(0)
    return [torch.rand(b, 3, h, w) * 2 - 1 for _ in range(4)]


@pytest.mark.parametrize("size", [(64, 64), (96, 80), (75, 101)])
def test_bands_sum_to_one(size):
    m = make_band_masks(*size)
    assert m.shape[0] == 26
    assert torch.allclose(m.sum(0), torch.ones(m.shape[1:]), atol=1e-5)


def test_orientation():
    """Vertical edges (variation along x) belong to the 0 degree bands."""
    img = torch.sin(torch.arange(64) * 2 * torch.pi * 16 / 64).expand(64, 64)
    energy = (torch.fft.rfft2(img).abs() ** 2 * make_band_masks(64, 64)).sum((1, 2))
    by_angle = energy[2:].view(6, 4).sum(0)
    assert by_angle.argmax() == 0


def test_all_weight_on_gt_returns_gt():
    net, imgs = SADFM(), images()
    alpha = torch.zeros(1, 4, 26, 6, 5)
    alpha[:, 0] = 1
    assert torch.allclose(net.mix(alpha, imgs), imgs[0], atol=1e-4)


def test_untrained_network_is_the_average():
    net, imgs = SADFM(), images()
    out, alpha = net(imgs[0] * 0.5 + 0.5, c=0.5, imgs=imgs)
    assert torch.allclose(alpha.sum(1), torch.ones_like(alpha[:, 0]))
    assert torch.allclose(out, sum(imgs) / 4, atol=1e-4)


def test_trust_maps():
    gt = images()[0]
    C, E = trust_maps(gt * 0.5 + 0.5, [gt])[0]
    assert C.min() > 0.99 and E.abs().max() < 1e-3                      # SR identical to GT
    C, E = trust_maps(gt * 0.25 + 0.5, [gt])[0]
    assert C.min() > 0.99 and abs(E.mean().item() - 0.301) < 0.01       # twice the contrast: same C, higher E
    C, _ = trust_maps(gt * 0.5 + 0.5, [images()[1]])[0]
    assert C.abs().mean() < 0.2                                         # unrelated texture


@pytest.mark.parametrize("kwargs", [{}, {"trust_map": False}, {"num_angles": 1}, {"spatial": False}])
def test_variants_train(kwargs):
    net, imgs = SADFM(**kwargs), images(b=2)
    out, _ = net(imgs[0] * 0.5 + 0.5, c=0.3, imgs=imgs)
    assert out.shape == imgs[0].shape
    out.square().mean().backward()
    assert net.head.weight.grad.abs().sum() > 0
