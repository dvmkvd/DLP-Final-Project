"""Refine the FFTformer outputs with one ORNet at several lambda values and score every image.

Scores are appended to a CSV (method, lambda, image, PSNR, LPIPS, A-FINE, MUSIQ). Finished
(method, lambda) pairs are skipped, so an interrupted run can simply be started again.
"""
import argparse
import os
import sys

import pandas as pd
import pyiqa
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arch.builder import build_ornet, load_weights
from refine import refine_folder

COLUMNS = ["method", "lambda", "image", "PSNR", "LPIPS", "A-FINE", "MUSIQ"]


def make_metrics(dev):
    return {"PSNR": pyiqa.create_metric("psnr", test_y_channel=False, device=dev),
            "LPIPS": pyiqa.create_metric("lpips", device=dev),
            "A-FINE": pyiqa.create_metric("afine_all_scale", device=dev),
            "MUSIQ": pyiqa.create_metric("musiq", device=dev)}


@torch.no_grad()
def score_folder(metrics, folder, gt_dir, names, dev):
    load = lambda path: TF.to_tensor(Image.open(path).convert("RGB"))[None].to(dev)
    rows = []
    for n in tqdm(names, desc="scoring"):
        x, y = load(f"{folder}/{n}"), load(f"{gt_dir}/{n}")
        # A-FINE needs sides that are multiples of 32: 1280 x 720 is cropped to 1280 x 704
        H, W = x.shape[-2] // 32 * 32, x.shape[-1] // 32 * 32
        # clone: some pyiqa metrics modify their input in place
        rows.append({"image": n,
                     "PSNR": metrics["PSNR"](x.clone(), y.clone()).item(),
                     "LPIPS": metrics["LPIPS"](x.clone(), y.clone()).item(),
                     "A-FINE": metrics["A-FINE"](x[..., :H, :W].clone(), y[..., :H, :W].clone()).item(),
                     "MUSIQ": metrics["MUSIQ"](x.clone()).item()})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, help="name in the CSV, e.g. SADFM")
    p.add_argument("--ornet", required=True, help="Stage 2 checkpoint")
    p.add_argument("--input_dir", required=True, help="FFTformer outputs")
    p.add_argument("--gt_dir", required=True)
    p.add_argument("--lambdas", type=float, nargs="+", default=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    p.add_argument("--work_dir", default="results/refined", help="where the refined images are written")
    p.add_argument("--csv", default="results/per_image.csv")
    args = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    names = sorted(n for n in os.listdir(args.gt_dir) if n.endswith(".png"))
    missing = [n for n in names if not os.path.exists(f"{args.input_dir}/{n}")]
    assert names and not missing, f"{len(names)} GT images, {len(missing)} without an input"
    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    table = pd.read_csv(args.csv) if os.path.exists(args.csv) else pd.DataFrame(columns=COLUMNS)

    net, metrics = load_weights(build_ornet(), args.ornet).to(dev).eval(), make_metrics(dev)
    for lam in args.lambdas:
        old = (table["method"] == args.method) & (table["lambda"].astype(float).round(3) == round(lam, 3))
        if old.sum() == len(names):
            print(f"{args.method}, lambda {lam:.1f}: already done")
            continue
        folder = f"{args.work_dir}/{args.method}/lambda_{lam:.1f}"
        refine_folder(net, args.input_dir, folder, lam, dev)
        new = score_folder(metrics, folder, args.gt_dir, names, dev).assign(method=args.method, **{"lambda": lam})
        kept = table[~old]
        table = pd.concat([kept, new[COLUMNS]], ignore_index=True) if len(kept) else new[COLUMNS]
        table.to_csv(args.csv, index=False)
    print(table.groupby(["method", "lambda"])[COLUMNS[3:]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
