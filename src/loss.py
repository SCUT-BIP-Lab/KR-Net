"""Losses used by KR-Net (paper Eq. 1-2 and Eq. 6-8).

Ported from ``src/model/loss/proxy_loss.py`` and ``src/model/loss/ssim_loss.py``
of the research repository.  The only changes are cosmetic: no ``.cuda()``
calls and no deprecated ``Variable``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AMSoftmax(nn.Module):
    """Additive-margin softmax (paper Eq. 2; margin m=0.5, scale s=30).

    A learnable class-prototype matrix ``W`` (the "proxy" of the paper) is
    L2-normalised, the target logit is penalised by ``m`` and all logits are
    scaled by ``s`` before the cross-entropy.
    """

    def __init__(self, in_feats, n_classes, m=0.5, s=30.0):
        super().__init__()
        self.m = m
        self.s = s
        self.in_feats = in_feats
        self.W = nn.Parameter(torch.randn(in_feats, n_classes))
        nn.init.xavier_normal_(self.W, gain=1.0)
        self.ce = nn.CrossEntropyLoss()

    def forward(self, x, label):
        assert x.shape[1] == self.in_feats, \
            f'feature dim is {x.shape[1]}, but the head expects {self.in_feats}'
        x = F.normalize(x, p=2, dim=1)
        w = F.normalize(self.W, p=2, dim=0)
        cosine = x @ w
        one_hot = F.one_hot(label, num_classes=self.W.shape[1]).to(cosine.dtype)
        return self.ce(self.s * (cosine - self.m * one_hot), label)


def _gaussian_window(window_size, sigma, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    gauss = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    return gauss / gauss.sum()


def ssim_map(img1, img2, window_size=11, sigma=1.5):
    """Per-pixel SSIM map, so the caller can weight it with a hand mask."""
    channels = img1.shape[1]
    window = _gaussian_window(window_size, sigma, img1.device, img1.dtype)
    window = (window[:, None] @ window[None, :]).expand(
        channels, 1, window_size, window_size
    ).contiguous()
    pad = window_size // 2

    mu1 = F.conv2d(img1, window, padding=pad, groups=channels)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channels)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=channels) - mu1_mu2

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )


class SSIMLoss(nn.Module):
    """``1 - SSIM`` returned as a per-pixel map (paper Eq. 7)."""

    def __init__(self, window_size=11, sigma=1.5):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma

    def forward(self, img1, img2):
        return 1.0 - ssim_map(img1, img2, self.window_size, self.sigma)
