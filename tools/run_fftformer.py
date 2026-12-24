"""Deblur the GoPro test set with the official FFTformer. The result is the input of ORNet.

  git clone https://github.com/kkkls/FFTformer.git      (the GoPro weights are in the repo)
  python tools/run_fftformer.py --fftformer FFTformer --gopro_test GOPRO_Large/test --output_dir data/gopro_test

Writes <output_dir>/gt (links to the sharp images) and <output_dir>/fftformer, 1,111 images each.
"""
import argparse
import glob
import os
import sys

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm.auto import tqdm


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fftformer", required=True, help="path of the cloned FFTformer repo")
    p.add_argument("--gopro_test", required=True, help="folder with <sequence>/blur and <sequence>/sharp")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    sys.path.insert(0, f"{args.fftformer}/basicsr/models/archs")
    from fftformer_arch import fftformer
    net = fftformer().cuda().eval()
    net.load_state_dict(torch.load(f"{args.fftformer}/pretrain_model/fftformer_GoPro.pth",
                                   map_location="cuda", weights_only=True))

    gt_dir, out_dir = f"{args.output_dir}/gt", f"{args.output_dir}/fftformer"
    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    blurred = sorted(glob.glob(f"{args.gopro_test}/*/blur/*.png"))
    print(len(blurred), "test images (the full set has 1,111)")
    for path in tqdm(blurred):
        seq = os.path.dirname(os.path.dirname(path))
        name = f"{os.path.basename(seq)}_{os.path.basename(path)}"
        if not os.path.exists(f"{gt_dir}/{name}"):
            os.symlink(os.path.abspath(f"{seq}/sharp/{os.path.basename(path)}"), f"{gt_dir}/{name}")
        if os.path.exists(f"{out_dir}/{name}"):
            continue
        x = TF.to_tensor(Image.open(path).convert("RGB"))[None].cuda()
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % 32, 0, -h % 32), mode="reflect")
        with torch.no_grad():
            y = net(x)[0, :, :h, :w]
        TF.to_pil_image(y.clamp(0, 1).cpu()).save(f"{out_dir}/{name}")


if __name__ == "__main__":
    main()
