"""Write the txt lists for training (one image path per line; line i is the same image in every list).

Expected folders, each with one *.png per training image:
  GoPro: <gopro>/gt, <gopro>/target_osediff_{2,3,4}x      (2,103 full-size images)
  SIDD:  <sidd>/gt_crops, <sidd>/gt_crops_osediff_{2,3,4}x (30,608 crops of 512 x 512)
"""
import argparse
import os

SCALES = (2, 3, 4)


def pngs(folder):
    return {n for n in os.listdir(folder) if n.lower().endswith(".png")}


def write(out_dir, tag, folders, rename):
    """folders: key -> folder; rename: GT file name -> SR file name candidates."""
    gt_names = sorted(pngs(folders["gt"]))
    lists = {k: [] for k in folders}
    available = {k: pngs(d) for k, d in folders.items()}
    skipped = 0
    for n in gt_names:
        row = {"gt": n}
        for k in folders:
            if k != "gt":
                row[k] = next((c for c in rename(n) if c in available[k]), None)
        if None in row.values():
            skipped += 1
            continue
        for k, name in row.items():
            lists[k].append(os.path.abspath(f"{folders[k]}/{name}"))
    for k, paths in lists.items():
        with open(f"{out_dir}/{tag}_{k}.txt", "w") as f:
            f.writelines(p + "\n" for p in paths)
    print(f"{tag}: {len(lists['gt'])} images" + (f", {skipped} skipped (no SR version)" if skipped else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gopro", required=True)
    p.add_argument("--sidd", required=True)
    p.add_argument("--out", default="lists")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    # the authors' GoPro SR files are named <sequence>-<frame>.png instead of <sequence>_<frame>.png
    write(args.out, "gopro", {"gt": f"{args.gopro}/gt",
                              **{f"sr{s}x": f"{args.gopro}/target_osediff_{s}x" for s in SCALES}},
          rename=lambda n: (n, "-".join(n.rsplit("_", 1))))
    write(args.out, "sidd", {"gt": f"{args.sidd}/gt_crops",
                             **{f"sr{s}x": f"{args.sidd}/gt_crops_osediff_{s}x" for s in SCALES}},
          rename=lambda n: (n,))


if __name__ == "__main__":
    main()
