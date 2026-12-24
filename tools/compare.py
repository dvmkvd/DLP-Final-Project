"""Compare methods at the same PSNR, from the per-image CSV of tools/evaluate.py (CPU only).

The same lambda gives a different PSNR for each method, so comparing at equal lambda is not fair.
  1. Average curves: interpolate PSNR and each metric over lambda (PCHIP), then read the metric where
     PSNR equals the target.
  2. Per image: the target is the mean PSNR of the two methods on that image at lambda = 0.3 or 0.6.
     Reports the mean difference, a 95 % bootstrap interval over the images, and the share of images
     where method A is better. The interval does not cover the randomness of training.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

METRICS = {"MUSIQ": 1, "A-FINE": -1, "LPIPS": -1}        # 1: higher is better, -1: lower is better


def read_csv(path):
    df = pd.read_csv(path)
    # also accept the column names of our Colab notebook (PSNR↑, LPIPS↓, λ, ...)
    df = df.rename(columns=lambda c: c.rstrip("↑↓")).rename(columns={"λ": "lambda"})
    df = df[df["lambda"].astype(str) != "—"].copy()         # rows without ORNet
    df["lambda"] = df["lambda"].astype(float).round(3)
    return df


def at_psnr(lams, psnr, values, target):
    """psnr, values: (n, L), one lambda curve per row; target: (n,). Returns the values and an in-range mask."""
    grid = np.linspace(lams[0], lams[-1], 1201)
    p = PchipInterpolator(lams, psnr, axis=1)(grid)
    v = PchipInterpolator(lams, values, axis=1)(grid)
    ok = (p.min(1) <= target) & (target <= p.max(1))
    i = np.abs(p - target[:, None]).argmin(1)
    return v[np.arange(len(i)), i], ok


def matched_table(df, psnrs):
    mean = df.groupby(["method", "lambda"])[["PSNR", *METRICS]].mean().reset_index()
    rows = []
    for method, g in mean.groupby("method", sort=False):
        g = g.sort_values("lambda")
        for t in psnrs:
            row = {"method": method, "PSNR": t}
            for m in METRICS:
                v, ok = at_psnr(g["lambda"].values, g["PSNR"].values[None], g[m].values[None], np.array([float(t)]))
                row[m] = v[0] if ok[0] else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def paired_table(df, a, b, lam, n_boot=2000, seed=0):
    curves = {}
    for m in (a, b):
        d = df[df["method"] == m]
        curves[m] = {k: d.pivot(index="image", columns="lambda", values=k) for k in ("PSNR", *METRICS)}
    A, B = curves[a], curves[b]
    imgs = A["PSNR"].index.intersection(B["PSNR"].index)
    target = ((A["PSNR"].loc[imgs, lam] + B["PSNR"].loc[imgs, lam]) / 2).values
    rows = []
    for k, sign in METRICS.items():
        va, oka = at_psnr(A[k].columns.values, A["PSNR"].loc[imgs].values, A[k].loc[imgs].values, target)
        vb, okb = at_psnr(B[k].columns.values, B["PSNR"].loc[imgs].values, B[k].loc[imgs].values, target)
        d = (va - vb)[oka & okb]
        boot = d[np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"metric": k, "images": len(d), f"{a} - {b}": d.mean(), "ci_low": lo, "ci_high": hi,
                     "A better": (d * sign > 0).mean()})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="results/per_image.csv")
    p.add_argument("--psnr", type=float, nargs="+", default=[29, 30, 31, 32, 33])
    p.add_argument("--ours", default="SADFM")
    p.add_argument("--baselines", nargs="*", help="default: every other method in the CSV")
    args = p.parse_args()

    df = read_csv(args.csv)
    t = matched_table(df, args.psnr)
    for m, sign in METRICS.items():
        print(f"\n{m} ({'higher' if sign > 0 else 'lower'} is better) at the same PSNR")
        print(t.pivot(index="method", columns="PSNR", values=m).round(3).to_string())
    for b in args.baselines or [m for m in df["method"].unique() if m != args.ours]:
        for lam in (0.3, 0.6):
            print(f"\nPer image, {args.ours} vs {b}, PSNR at lambda = {lam}")
            print(paired_table(df, args.ours, b, lam).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
