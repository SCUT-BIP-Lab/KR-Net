# Demo code for paper:
# [Title]  - "Hierarchical knowledge relay for high-performance dynamic hand
#             gesture authentication"
# [Author] - Yufeng Zhang, Xilai Wang, Wenwei Song, Adams Wai-Kin Kong, Wenxiong Kang
# [Paper]  - Pattern Recognition 185 (2027) 115399
#
# KR-Net: a physiological stream (P) and a behavioural stream (B), trained with
# self-supervised reconstruction on the P-stream, and combined at decision time
# by the Knowledge Relay (coarse-to-fine candidate pruning).

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from src.loss.loss import AMSoftmax, SSIMLoss

__all__ = [
    'Model_KRNet',
    'KRNet',
    'KnowledgeRelay',
    'HaarDWT2D',
    'MultiScaleEnhancement',
    'Decoder',
]


def _resnet18(pretrained=False):
    """ResNet-18 without downloading weights unless explicitly requested."""
    if pretrained:
        try:
            from torchvision.models import ResNet18_Weights
            return torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        except ImportError:  # torchvision < 0.13
            return torchvision.models.resnet18(pretrained=True)
    return torchvision.models.resnet18(weights=None)


def _flag(conf, key, default=True):
    value = conf.get(key, default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ('true', 't', '1', 'yes', 'y')


##############################################################################
# Wavelet Pyramid Module (Sec. 3.2.1)
##############################################################################
class HaarDWT2D(nn.Module):
    """J-level 2-D Haar DWT with zero padding.

    Purpose-identical to ``pytorch_wavelets.DWTForward(J=J, wave='haar',
    mode='zero')`` used by the research code, but implemented with two 2x2
    strided convolutions so that the demo only needs PyTorch.

    ``forward(x)`` returns ``(ll, highs)`` where ``highs`` is a flat list of the
    three high-frequency sub-bands per level (LH, HL, HH), matching the order in
    which ``Wavelet_Pyramid_Conv.apply_dwt`` flattens them.
    """

    def __init__(self, levels=2):
        super().__init__()
        self.levels = levels
        norm = 2 ** 0.5
        lo = torch.tensor([1.0, 1.0]) / norm
        hi = torch.tensor([-1.0, 1.0]) / norm
        for name, kernel in (('ll', torch.outer(lo, lo)),
                             ('lh', torch.outer(lo, hi)),
                             ('hl', torch.outer(hi, lo)),
                             ('hh', torch.outer(hi, hi))):
            self.register_buffer(name, kernel.view(1, 1, 2, 2), persistent=False)

    def _decompose(self, x):
        if x.shape[-2] % 2 or x.shape[-1] % 2:  # zero pad to an even size
            x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2))
        channels = x.shape[1]
        out = [F.conv2d(x, getattr(self, name).repeat(channels, 1, 1, 1),
                        stride=2, groups=channels)
               for name in ('ll', 'lh', 'hl', 'hh')]
        return out[0], out[1:]

    def forward(self, x):
        highs = []
        for _ in range(self.levels):
            x, level_highs = self._decompose(x)
            highs.extend(level_highs)
        return x, highs


##############################################################################
# Multi-scale Enhancement Module (Sec. 3.3, Fig. 3)
##############################################################################
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )

    def forward(self, x):
        b, c = x.shape[:2]
        avg = self.fc(self.avg_pool(x).view(b, c))
        mx = self.fc(self.max_pool(x).view(b, c))
        return torch.sigmoid(avg + mx).view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.max(dim=1, keepdim=True)[0]
        return torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class FeatureStage(nn.Module):
    """One MEM stage: concat -> 3x3 -> 3x3 (+ residual) -> CBAM -> optional pool."""

    def __init__(self, in_channels_list, mid_channels, out_channels,
                 ca_reduction=8, sa_kernel_size=7, downsample=True):
        super().__init__()
        total_in = sum(in_channels_list)
        self.conv1 = nn.Conv2d(total_in, mid_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.residual = nn.Conv2d(total_in, out_channels, 1, bias=False)
        self.ca = ChannelAttention(out_channels, reduction=ca_reduction)
        self.sa = SpatialAttention(kernel_size=sa_kernel_size)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        if downsample:
            # Fig. 3: a 3x3 conv followed by 2x down-sampling
            self.downsample_conv = nn.Conv2d(out_channels, out_channels, 3, padding=1)
            self.downsample_pool = nn.AvgPool2d(2, 2)

    def forward(self, feats, use_attention=True):
        x = torch.cat(feats, dim=1)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out))) + self.residual(x)
        if use_attention:
            weight = torch.sigmoid(self.ca(out) + self.sa(out))
            out = out * weight
        down = None
        if self.downsample:
            down = self.downsample_pool(self.downsample_conv(out))
        return out, down


class MultiScaleEnhancement(nn.Module):
    """MEM: aggregates F1..F4 bottom-up and pools every stage to a vector."""

    def __init__(self, out_dim=256, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        self.stage1 = FeatureStage([64], 32, 32, 2, 5, downsample=True)
        self.stage2 = FeatureStage([32, 128], 64, 32, 2, 5, downsample=True)
        self.stage3 = FeatureStage([32, 256], 96, 64, 4, 3, downsample=True)
        self.stage4 = FeatureStage([64, 512], 192, 128, 8, 3, downsample=False)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = out_dim

    def forward(self, f1, f2, f3, f4):
        s1, d1 = self.stage1([f1], self.use_attention)
        s2, d2 = self.stage2([d1, f2], self.use_attention)
        s3, d3 = self.stage3([d2, f3], self.use_attention)
        s4, _ = self.stage4([d3, f4], self.use_attention)
        pooled = torch.cat([self.pool(s).flatten(1) for s in (s1, s2, s3, s4)], dim=1)
        return pooled  # 32 + 32 + 64 + 128 = 256


##############################################################################
# VQGAN-style decoder for the reconstruction branch (Sec. 3.3)
##############################################################################
def _normalize(channels, num_groups=32):
    return nn.GroupNorm(num_groups=num_groups, num_channels=channels,
                        eps=1e-6, affine=True)


def _nonlinearity(x):
    return x * torch.sigmoid(x)  # swish


class ResnetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.norm1 = _normalize(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = _normalize(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = None
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        h = self.conv1(_nonlinearity(self.norm1(x)))
        h = self.conv2(self.dropout(_nonlinearity(self.norm2(h))))
        return (self.skip(x) if self.skip is not None else x) + h


class AttnBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = _normalize(channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        h = self.norm(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        b, c, height, width = q.shape
        q = q.reshape(b, c, height * width).permute(0, 2, 1)     # b, hw, c
        k = k.reshape(b, c, height * width)                      # b, c, hw
        w = torch.bmm(q, k) * c ** -0.5
        w = torch.softmax(w, dim=2).permute(0, 2, 1)             # b, hw, hw
        v = v.reshape(b, c, height * width)
        h = torch.bmm(v, w).reshape(b, c, height, width)
        return x + self.proj_out(h)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode='nearest'))


class Decoder(nn.Module):
    """VQGAN decoder: 7x7 latent -> 224x224 image (``resolution`` is configurable)."""

    def __init__(self, z_channels=512, out_ch=3, ch=64,
                 ch_mult=(1, 1, 2, 2, 4, 8), num_res_blocks=2,
                 attn_resolutions=(7,), resolution=224, dropout=0.0):
        super().__init__()
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        block_in = ch * ch_mult[-1]
        curr_res = resolution // 2 ** (self.num_resolutions - 1)

        self.conv_in = nn.Conv2d(z_channels, block_in, 3, padding=1)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(block_in, block_in, dropout)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(block_in, block_in, dropout)

        self.up = nn.ModuleList()
        for level in reversed(range(self.num_resolutions)):
            blocks = nn.ModuleList()
            attns = nn.ModuleList()
            block_out = ch * ch_mult[level]
            for _ in range(num_res_blocks + 1):
                blocks.append(ResnetBlock(block_in, block_out, dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attns.append(AttnBlock(block_in))
            up = nn.Module()
            up.block, up.attn = blocks, attns
            if level != 0:
                up.upsample = Upsample(block_in)
                curr_res *= 2
            self.up.insert(0, up)

        self.norm_out = _normalize(block_in)
        self.conv_out = nn.Conv2d(block_in, out_ch, 3, padding=1)

    def forward(self, z):
        h = self.conv_in(z)
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h)))
        for level in reversed(range(self.num_resolutions)):
            up = self.up[level]
            for i, block in enumerate(up.block):
                h = block(h)
                if len(up.attn) > 0:
                    h = up.attn[i](h)
            if level != 0:
                h = up.upsample(h)
        return self.conv_out(_nonlinearity(self.norm_out(h)))


##############################################################################
# Behavioural stream (Sec. 3.4)
##############################################################################
class TempConv(nn.Module):
    """Residual 3x1x1 temporal convolution applied to a clip sequence."""

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, (kernel_size, 1, 1),
                              padding=(kernel_size // 2, 0, 0), bias=False)
        self.bn = nn.BatchNorm3d(channels)

    def forward(self, x, clips):
        b, c, h, w = x.shape[0] // clips, *x.shape[1:]
        seq = x.view(b, clips, c, h, w).permute(0, 2, 1, 3, 4)   # B,C,T,H,W
        seq = seq + F.relu(self.bn(self.conv(seq)))
        return seq.permute(0, 2, 1, 3, 4).reshape(b * clips, c, h, w)


class BehaviorStream(nn.Module):
    def __init__(self, out_dim=512, pretrained=False, use_tempconv=True):
        super().__init__()
        self.backbone = _resnet18(pretrained)
        # Sec. 3.4: the stride-2 stem and the max-pool are replaced by one 3x3 conv
        self.backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.backbone.maxpool = nn.Identity()
        self.backbone.fc = nn.Linear(512, out_dim)
        self.temp_conv = TempConv(64) if use_tempconv else None

    def forward(self, clips):
        b, m = clips.shape[:2]
        x = clips.flatten(0, 1)
        bb = self.backbone
        x = bb.maxpool(bb.relu(bb.bn1(bb.conv1(x))))
        x = bb.layer1(x)                                   # 64 x 56 x 56
        if self.temp_conv is not None:
            x = self.temp_conv(x, m)
        x = bb.layer4(bb.layer3(bb.layer2(x)))
        x = torch.flatten(bb.avgpool(x), 1)
        return F.normalize(bb.fc(x).view(b, m, -1).mean(dim=1), dim=1)


##############################################################################
# Knowledge Relay (Sec. 3.5, Fig. 4)
##############################################################################
class KnowledgeRelay:
    """Coarse-to-fine candidate pruning.

    Stage I  : cosine similarity of the physiological feature against the whole
               gallery, keep the Top-K *samples*.
    Stage II : cosine similarity of the behavioural feature restricted to those
               candidates, take the arg-max, then compare it with ``threshold``.

    Features must be L2-normalised; ``enroll`` enforces that.
    """

    def __init__(self, top_k=10, threshold=0.5):
        self.top_k = top_k
        self.threshold = threshold
        self.phy = None
        self.beh = None
        self.identities = None

    def enroll(self, phy_features, beh_features, identities):
        self.phy = F.normalize(torch.as_tensor(phy_features).float(), dim=1)
        self.beh = F.normalize(torch.as_tensor(beh_features).float(), dim=1)
        self.identities = list(identities)
        assert len(self.identities) == self.phy.shape[0] == self.beh.shape[0]
        return self

    @torch.no_grad()
    def identify(self, phy_feature, beh_feature):
        phy = F.normalize(torch.as_tensor(phy_feature).float().view(1, -1), dim=1)
        beh = F.normalize(torch.as_tensor(beh_feature).float().view(1, -1), dim=1)
        phy_sim = (self.phy @ phy.t()).squeeze(1)                  # gallery size
        k = min(self.top_k, phy_sim.numel())
        candidates = torch.topk(phy_sim, k).indices
        beh_sim = (self.beh[candidates] @ beh.t()).squeeze(1)
        best = int(torch.argmax(beh_sim))
        score = float(beh_sim[best])
        return {
            'identity': self.identities[int(candidates[best])],
            'behavioural_similarity': score,
            'physiological_similarity': float(phy_sim[int(candidates[best])]),
            'accepted': score >= self.threshold,
            'num_candidates': k,
        }


##############################################################################
# Full network
##############################################################################
class KRNet(nn.Module):
    """Two-stream KR-Net.

    Args:
        num_classes: number of identities (AM-softmax proxies).
        out_dim: dimension of Y_P and Y_B (512 in the paper).
        image_size: side of the square input frames (224 in the paper).
        clip_len: G, number of gray frames stacked into one LF clip (3).
        pretrained: load ImageNet weights for the ResNet-18 backbones.
        use_mem / use_tempconv / use_attention: ablation switches.
        lambda_color / lambda_struct / lambda_high: Eq. (1) weights (1, 1, 20).
    """

    def __init__(self, num_classes=143, out_dim=512, image_size=224, clip_len=3,
                 pretrained=False, use_mem=True, use_tempconv=True,
                 use_attention=True, lambda_color=1.0, lambda_struct=1.0,
                 lambda_high=20.0):
        super().__init__()
        self.image_size = image_size
        self.clip_len = clip_len
        self.lambda_color = lambda_color
        self.lambda_struct = lambda_struct
        self.lambda_high = lambda_high

        self.register_buffer(
            'pixel_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1),
            persistent=False)
        self.register_buffer(
            'pixel_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1),
            persistent=False)

        # ---- P-stream ----
        self.backbone = _resnet18(pretrained)
        self.mem = MultiScaleEnhancement(out_dim=256, use_attention=use_attention) \
            if use_mem else None
        fc_in = 512 + (self.mem.out_dim if self.mem is not None else 0)
        self.backbone.fc = nn.Linear(fc_in, out_dim)
        self.pool = nn.AdaptiveAvgPool2d(1)

        # ---- B-stream ----
        self.behavior = BehaviorStream(out_dim=out_dim, pretrained=pretrained,
                                       use_tempconv=use_tempconv)

        # ---- Wavelets + reconstruction ----
        self.wpm = HaarDWT2D(levels=2)
        self.decoder = Decoder(z_channels=512, out_ch=3, resolution=image_size)

        # ---- Losses ----
        self.head_phy = AMSoftmax(out_dim, num_classes)
        self.head_beh = AMSoftmax(out_dim, num_classes)
        self.criterion_color = nn.MSELoss(reduction='none')
        self.criterion_structure = SSIMLoss()

    # ------------------------------------------------------------------ #
    def _features(self, x):
        """ResNet-18 multi-scale features of a batch of images."""
        bb = self.backbone
        x = bb.maxpool(bb.relu(bb.bn1(bb.conv1(x))))
        f1 = bb.layer1(x)
        f2 = bb.layer2(f1)
        f3 = bb.layer3(f2)
        f4 = bb.layer4(f3)
        return f1, f2, f3, f4

    def make_lf_clips(self, x):
        """Eq. (3)-(5): gray video -> G-frame clips -> second-order LL."""
        b, t = x.shape[:2]
        gray = 0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2]
        padded = int(math.ceil(t / self.clip_len)) * self.clip_len
        if padded > t:  # repeat the last frame, as the research code does
            gray = torch.cat([gray, gray[:, -1:].repeat(1, padded - t, 1, 1)], dim=1)
        clips = gray.view(b, padded // self.clip_len, self.clip_len, *gray.shape[-2:])
        ll, _ = self.wpm(clips.flatten(0, 1))
        return ll.view(b, padded // self.clip_len, self.clip_len, *ll.shape[-2:])

    # ------------------------------------------------------------------ #
    def forward(self, video, mask=None, labels=None):
        """Run one batch.

        Args:
            video: ``(B, T, 3, H, W)`` RGB frames in [0, 1] (normalised here).
            mask: optional ``(B, T, 1, H, W)`` or ``(B, 1, H, W)`` hand mask.
            labels: ``(B,)`` identity labels; only needed for training.

        Returns a dict with ``phy_feature``/``beh_feature`` and, when ``labels``
        is given, the reconstruction and the loss terms of Eq. (1).
        """
        if video.dim() != 5 or video.shape[2] != 3:
            raise ValueError(f'expected (B, T, 3, H, W), got {tuple(video.shape)}')

        x = (video - self.pixel_mean) / self.pixel_std

        # ---- P-stream: first frame only ----
        first = x[:, 0]
        f1, f2, f3, f4 = self._features(first)
        y_enc = torch.flatten(self.pool(f4), 1)                       # (B, 512)
        parts = [y_enc]
        if self.mem is not None:
            parts.append(self.mem(f1.detach(), f2.detach(), f3.detach(), f4.detach()))
        y_phy = F.normalize(self.backbone.fc(torch.cat(parts, dim=1)), dim=1)

        # ---- B-stream ----
        y_beh = self.behavior(self.make_lf_clips(x))

        out = {'phy_feature': y_phy, 'beh_feature': y_beh}
        if labels is None:
            return out

        # ---- reconstruction branch (P-stream only, Sec. 3.3) ----
        target = first
        recon = self.decoder(f4)

        if mask is None:
            m = torch.ones_like(target[:, :1])
        else:
            m = mask[:, 0] if mask.dim() == 5 else mask
            if m.shape[1] != 1:
                m = m.mean(dim=1, keepdim=True)
            m = m.to(target.dtype)

        loss_color = (self.criterion_color(recon, target) * m ** 2).mean()
        loss_struct = (self.criterion_structure(recon, target) * m ** 2).mean()

        _, pred_high = self.wpm(recon)
        _, target_high = self.wpm(target)
        loss_high = target.new_zeros(())
        for pred_h, target_h in zip(pred_high, target_high):
            m_i = F.interpolate(m, size=pred_h.shape[-2:], mode='bilinear',
                                align_corners=False)
            loss_high = loss_high + (self.criterion_color(pred_h, target_h) * m_i ** 2).mean()

        loss_phy = self.head_phy(y_phy, labels)
        loss_beh = self.head_beh(y_beh, labels)
        loss_auth = loss_phy + loss_beh
        loss = (loss_auth
                + self.lambda_color * loss_color
                + self.lambda_struct * loss_struct
                + self.lambda_high * loss_high)

        out.update({
            'recon': recon,
            'loss': loss,
            'loss_dict': {
                'loss_auth': loss_auth.detach(),
                'loss_auth_phy': loss_phy.detach(),
                'loss_auth_beh': loss_beh.detach(),
                'loss_color': loss_color.detach(),
                'loss_struct': loss_struct.detach(),
                'loss_high': loss_high.detach(),
            },
        })
        return out


class Model_KRNet(nn.Module):
    """``conf``-driven wrapper, following the ``Model_XXX(conf)`` convention.

    ``forward`` returns the ``fis`` dictionary used by the trainer:

    ==================  ====================================================
    ``phy_feature``     Y_P, physiological feature (512-d, L2-normalised)
    ``beh_feature``     Y_B, behavioural feature (512-d, L2-normalised)
    ``id_feature``      alias of ``phy_feature``; the 1:1 EER protocol uses
                        the physiological feature, matching ``cv_feature``
                        in ``src/main/trainerDDP.py`` of the research code
    ``loss``            Eq. (1), only when labels are given
    ``loss_dict``       the individual terms, for logging
    ``recon``           reconstruction of the first frame, for visualisation
    ==================  ====================================================
    """

    def __init__(self, conf):
        super().__init__()
        self.conf = conf
        self.net = KRNet(
            num_classes=int(conf['classes_num']),
            out_dim=int(conf.get('feature_dim', 512)),
            image_size=int(conf.get('image_size', 224)),
            clip_len=int(conf.get('clip_len', 3)),
            pretrained=_flag(conf, 'pretrained', False),
            use_mem=_flag(conf, 'use_mem', True),
            use_tempconv=_flag(conf, 'use_tempconv', True),
            use_attention=_flag(conf, 'use_attention', True),
            lambda_color=float(conf.get('lambda_color', 1.0)),
            lambda_struct=float(conf.get('lambda_struct', 1.0)),
            lambda_high=float(conf.get('lambda_high', 20.0)),
        )

    def forward(self, data, label=None):
        out = self.net(data['RGB'], mask=data.get('mask', None), labels=label)
        fis = {
            'phy_feature': out['phy_feature'],
            'beh_feature': out['beh_feature'],
            'id_feature': out['phy_feature'],
        }
        if 'loss' in out:
            fis['loss'] = out['loss']
            fis['loss_dict'] = out['loss_dict']
            fis['recon'] = out['recon']
        return fis
