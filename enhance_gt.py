"""Stage 1 inference: write the enhanced GT of every image in a list, for one or more lambda values."""
import argparse
import os

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm.auto import tqdm

from arch.builder import add_arch_args, build_mask_generator, enhance, load_weights
from dataloaders.lqgt_dataset import KEYS, read_lists


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arch_args(p)
    p.add_argument("--mask_generator", required=True, help="Stage 1 checkpoint")
    for k in KEYS:
        p.add_argument(f"--{k}", required=True, help="txt list")
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.3])
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_weights(build_mask_generator(args), args.mask_generator).to(dev).eval()
    load = lambda path: TF.to_tensor(Image.open(path).convert("RGB"))[None].to(dev) * 2 - 1
    rows = list(zip(*[read_lists([getattr(args, k)], [1]) for k in KEYS], strict=True))
    for lam in args.lambdas:
        out = f"{args.output_dir}/lambda_{lam:.1f}"
        os.makedirs(out, exist_ok=True)
        for gt, *srs in tqdm(rows, desc=f"lambda {lam:.1f}"):
            with torch.no_grad():
                y = enhance(net, args, load(gt), [load(s) for s in srs], lam)
            name = os.path.splitext(os.path.basename(gt))[0]
            TF.to_pil_image((y[0].clamp(-1, 1) * 0.5 + 0.5).cpu()).save(f"{out}/{name}.png")


if __name__ == "__main__":
    main()
