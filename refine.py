"""Stage 2 inference: refine the outputs of a restoration model with ORNet (writes <output_dir>/lambda_<x>/)."""
import argparse
import glob
import os

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm.auto import tqdm

from arch.builder import build_ornet, load_weights


def refine_folder(net, input_dir, out_dir, lam, dev, fp16=True):
    os.makedirs(out_dir, exist_ok=True)
    for path in tqdm(sorted(glob.glob(f"{input_dir}/*.png")), desc=f"lambda {lam:.1f}"):
        out = f"{out_dir}/{os.path.basename(path)}"
        if os.path.exists(out):
            continue
        x = TF.to_tensor(Image.open(path).convert("RGB"))[None].to(dev)
        with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=fp16 and dev == "cuda"):
            y = net(x, lam)
        TF.to_pil_image(y[0].float().clamp(0, 1).cpu()).save(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ornet", required=True, help="Stage 2 checkpoint")
    p.add_argument("--input_dir", required=True, help="restored images (*.png), e.g. FFTformer outputs")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.3])
    p.add_argument("--no_fp16", action="store_true", help="our evaluation used fp16 inference, like the released code")
    args = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_weights(build_ornet(), args.ornet).to(dev).eval()
    for lam in args.lambdas:
        refine_folder(net, args.input_dir, f"{args.output_dir}/lambda_{lam:.1f}", lam, dev, not args.no_fp16)


if __name__ == "__main__":
    main()
