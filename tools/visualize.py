"""Save the Stage 1 internals for one image: trust maps, SR weight maps, band images, enhanced GT."""
import argparse
import os
import sys

import matplotlib
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arch.builder import load_weights
from arch.sadfm_arch import SADFM, trust_maps


def save_map(a, path, lo, hi):
    a = ((a.float().cpu().numpy() - lo) / (hi - lo)).clip(0, 1)
    rgb = matplotlib.colormaps["magma"](a)[..., :3]
    Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(path)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mask_generator", required=True, help="Stage 1 checkpoint of SADFM")
    for k in ("gt", "sr2x", "sr3x", "sr4x"):
        p.add_argument(f"--{k}", required=True, help="image")
    p.add_argument("--crop", type=int, nargs=3, metavar=("TOP", "LEFT", "SIZE"))
    p.add_argument("--lam", type=float, default=0.6)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_weights(SADFM(), args.mask_generator).to(dev).eval()
    imgs = {}
    for k in ("gt", "sr2x", "sr3x", "sr4x"):
        im = Image.open(getattr(args, k)).convert("RGB")
        if args.crop:
            top, left, size = args.crop
            im = im.crop((left, top, left + size, top + size))
        im.save(f"{args.output_dir}/{k}.png")
        imgs[k] = TF.to_tensor(im)[None].to(dev)
    gt01, src = imgs["gt"], [v * 2 - 1 for v in imgs.values()]
    H, W = gt01.shape[-2:]

    maps = trust_maps(gt01, src[1:])[0]
    for i, s in enumerate(("sr2x", "sr3x", "sr4x")):
        save_map(maps[2 * i], f"{args.output_dir}/C_{s}.png", -1, 1)
        save_map(maps[2 * i + 1], f"{args.output_dir}/E_{s}.png", -1, 1)

    enhanced, alpha = net(gt01, c=args.lam, imgs=src)
    TF.to_pil_image((enhanced[0].clamp(-1, 1) * 0.5 + 0.5).cpu()).save(f"{args.output_dir}/enhanced_gt.png")
    sr_weight = 1 - net.upsample_weights(alpha, H, W)[0, 0]        # total weight of the three SR images, per band
    spec, masks = torch.fft.rfft2(src[0], norm="ortho"), net.band_masks(H, W, gt01.device)
    names = [f"ring{r}" for r in range(net.iso_radial)]
    names += [f"ring{r}_{a * 180 // net.num_angles}deg"
              for r in range(net.iso_radial, net.num_radial) for a in range(net.num_angles)]
    for k, name in enumerate(names):
        save_map(sr_weight[k], f"{args.output_dir}/weight_{name}.png", 0, 1)
        band = torch.fft.irfft2(spec * masks[k], s=(H, W), norm="ortho")[0]
        if k == 0:
            band = band * 0.5 + 0.5                                 # lowest band: an ordinary, very blurry image
        else:
            band = 0.5 + 0.45 * band / torch.quantile(band.abs().flatten()[::7], 0.99).clamp(min=1e-6)
        TF.to_pil_image(band.clamp(0, 1).cpu()).save(f"{args.output_dir}/band_{name}.png")


if __name__ == "__main__":
    main()
