"""SADFM: Spatially Adaptive Directional Frequency Mixup.

Replaces CFMG (arch/CFMG_arch.py) as the Stage 1 mask generator. Both mix the original GT
with three super-resolved versions of it (SR 2x / 3x / 4x) in the frequency domain.

              CFMG                          SADFM
  bands       25 rings                      8 rings; the outer 6 are split into 4 orientations
                                            (2 + 6 * 4 = 26 bands)
  weights     one set per image             one set per pixel
  input       GT, its FFT magnitude,        the same + trust maps C and E for each SR image
              lambda

  enhanced(x, y) = sum_k sum_v  alpha[v, k](x, y) * band_k(I_v)(x, y)
                   k: band, v: source (GT, SR 2x, SR 3x, SR 4x), sum_v alpha[v, k] = 1

Ablations: trust_map=False (bands + per-pixel weights only), num_angles=1 (no orientation),
spatial=False (one set of weights per image).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from arch.CFMG_arch import NAFBlock


def make_band_masks(H, W, num_radial=8, num_angles=4, iso_radial=2, kappa=2.0, device="cpu"):
    """Fixed soft band masks on the rfft2 grid: (K, H, W // 2 + 1), summing to 1 at every frequency.

    Order: the `iso_radial` lowest rings, then for every other ring the orientations
    0, 45, 90, 135 degrees. The angle is that of the frequency vector: 0 degrees means the image
    varies along x, i.e. vertical edges.
    """
    fy = torch.fft.fftfreq(H, device=device).view(H, 1)
    fx = torch.fft.rfftfreq(W, device=device).view(1, W // 2 + 1)
    r = torch.sqrt(fx ** 2 + fy ** 2) / math.sqrt(0.5)              # 0 (DC) .. 1 (corner)
    theta = torch.atan2(fy, fx).remainder(math.pi)                    # orientation in [0, pi)

    # rings: Gaussians in r, denser near DC
    centers = torch.linspace(0, 1, num_radial, device=device) ** 2
    width = torch.cat([centers[1:2] - centers[0:1], centers[1:] - centers[:-1]]).clamp(min=1e-3)
    rad = torch.exp(-0.5 * ((r.unsqueeze(0) - centers.view(-1, 1, 1)) / width.view(-1, 1, 1)) ** 2)
    rad = rad / rad.sum(0, keepdim=True)
    if num_angles <= 1:
        return rad

    # orientations: smooth, pi-periodic bumps
    ang_c = torch.arange(num_angles, device=device) * math.pi / num_angles
    ang = torch.exp(kappa * torch.cos(2 * (theta.unsqueeze(0) - ang_c.view(-1, 1, 1))))
    ang = ang / ang.sum(0, keepdim=True)

    masks = [rad[i] for i in range(iso_radial)]
    for i in range(iso_radial, num_radial):
        masks += [rad[i] * ang[a] for a in range(num_angles)]
    return torch.stack(masks)


def gaussian_blur(x, sigma):
    """Separable Gaussian blur with reflect padding. x: (B, 1, H, W)."""
    r = int(3 * sigma)
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


@torch.no_grad()
def trust_maps(gt01, srs):
    """Local relation between each SR image and the GT. No learned parameters.

    gt01: (B, 3, H, W) in [0, 1]; srs: list of (B, 3, H, W) in [-1, 1].
    Returns (B, 2 * len(srs), H, W), ordered C, E, C, E, ...
      C: local correlation of the high frequencies, in [-1, 1]. High = the textures line up.
      E: log10(high-frequency energy of SR / GT) / 2, clamped to +-1.5. 0 = equally strong.
    """
    def high_pass(t):
        gray = 0.299 * t[:, 0:1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3]
        return gray - gaussian_blur(gray, 2.0)

    hg = high_pass(gt01.float())
    eg = gaussian_blur(hg * hg, 8.0)
    maps = []
    for sr in srs:
        hs = high_pass((sr.float() + 1) / 2)
        es = gaussian_blur(hs * hs, 8.0)
        maps.append(gaussian_blur(hs * hg, 8.0) / torch.sqrt(es * eg + 1e-8))
        maps.append((torch.log10((es + 1e-6) / (eg + 1e-6)) / 2).clamp(-1.5, 1.5))
    return torch.cat(maps, 1).to(gt01.dtype)


class SADFM(nn.Module):
    def __init__(self, num_sources=4, width=32, enc_blk_nums=(1, 1, 1, 1), middle_blk_num=1,
                 num_radial=8, num_angles=4, iso_radial=2, spatial=True, trust_map=True):
        super().__init__()
        self.num_sources = num_sources
        self.num_radial, self.num_angles, self.iso_radial = num_radial, num_angles, iso_radial
        self.num_bands = iso_radial + (num_radial - iso_radial) * num_angles if num_angles > 1 else num_radial
        self.spatial = spatial
        self.trust_map = trust_map

        # input: GT (3) + its log FFT magnitude (3) + lambda (1) [+ C and E of each SR image (6)]
        in_ch = 7 + (2 * (num_sources - 1) if trust_map else 0)
        self.intro = nn.Conv2d(in_ch, width, 3, padding=1)
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        ch = width
        for n in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))
            self.downs.append(nn.Conv2d(ch, 2 * ch, 2, 2))
            ch *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(ch) for _ in range(middle_blk_num)])
        self.padder_size = 2 ** len(enc_blk_nums)

        # lambda also modulates every stage: x <- x * (1 + gamma(lambda)) + beta(lambda), identity at init
        emb = 64
        self.lam_embed = nn.Sequential(nn.Linear(1, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
        chans = [width * 2 ** i for i in range(len(enc_blk_nums))] + [ch]
        self.films = nn.ModuleList([nn.Linear(emb, 2 * c) for c in chans])
        for f in self.films:
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)

        # start from an even mix of the four sources
        self.head = nn.Conv2d(ch, num_sources * self.num_bands, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self._mask_cache = {}

    def band_masks(self, H, W, device):
        key = (H, W, str(device))
        if key not in self._mask_cache:
            self._mask_cache[key] = make_band_masks(
                H, W, self.num_radial, self.num_angles, self.iso_radial, device=device)
        return self._mask_cache[key]

    def _film(self, x, i, e):
        gamma, beta = self.films[i](e)[:, :, None, None].chunk(2, dim=1)
        return x * (1 + gamma) + beta

    def predict_weights(self, gt01, lam, imgs):
        """alpha: (B, num_sources, num_bands, h, w) at 1/16 resolution, softmax over the sources."""
        B, _, H, W = gt01.shape
        lam = torch.full((B,), float(lam), device=gt01.device)
        pad = (0, (-W) % self.padder_size, 0, (-H) % self.padder_size)
        x = F.pad(gt01, pad)
        # NOTE: fftshift without `dim` also rolls the batch and channel axes. This is how the released
        # CFMG code computes the same input; kept so that both methods and all checkpoints match.
        fft_mag = torch.log10(torch.abs(torch.fft.fftshift(torch.fft.fftn(x, dim=(-2, -1)))) + 1)
        lam_map = lam.view(B, 1, 1, 1).expand(B, 1, *x.shape[-2:]).to(x.dtype)
        parts = [x, fft_mag, lam_map]
        if self.trust_map:
            parts.append(F.pad(trust_maps(gt01, imgs[1:]), pad))

        x = self.intro(torch.cat(parts, 1))
        e = self.lam_embed(lam.view(B, 1).to(x.dtype))
        for i, (enc, down) in enumerate(zip(self.encoders, self.downs)):
            x = down(self._film(enc(x), i, e))
        x = self._film(self.middle_blks(x), len(self.encoders), e)
        if not self.spatial:
            x = x.mean(dim=(-2, -1), keepdim=True)
        logits = self.head(x)
        return torch.softmax(logits.view(B, self.num_sources, self.num_bands, *logits.shape[-2:]), dim=1)

    def upsample_weights(self, alpha, H, W):
        """Bilinear upsampling, so that neighbouring pixels get similar weights."""
        B, _, _, h, w = alpha.shape
        a = alpha.reshape(B, self.num_sources * self.num_bands, h, w)
        if (h, w) != (1, 1):
            a = F.interpolate(a, size=(H, W), mode="bilinear", align_corners=False)
        return a.view(B, self.num_sources, self.num_bands, *a.shape[-2:])

    def mix(self, alpha, imgs):
        """Weighted sum of the band images of all sources."""
        H, W = imgs[0].shape[-2:]
        masks = self.band_masks(H, W, imgs[0].device)
        a = self.upsample_weights(alpha, H, W)
        with torch.no_grad():
            specs = [torch.fft.rfft2(im.float(), norm="ortho") for im in imgs]
        out = 0
        for k in range(self.num_bands):
            for v in range(self.num_sources):
                with torch.no_grad():
                    band = torch.fft.irfft2(specs[v] * masks[k], s=(H, W), norm="ortho")
                out = out + a[:, v, k].unsqueeze(1) * band
        return out

    def forward(self, gt01, c, imgs):
        """gt01: GT in [0, 1]; c: lambda in [0, 1]; imgs: [GT, SR 2x, SR 3x, SR 4x] in [-1, 1].
        Returns the enhanced GT (about [-1, 1], not clamped) and the low-resolution weights."""
        alpha = self.predict_weights(gt01, c, imgs)
        return self.mix(alpha, imgs), alpha

    def save_model(self, path):
        torch.save(self.state_dict(), path)
