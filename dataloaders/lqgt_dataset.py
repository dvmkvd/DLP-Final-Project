"""Paired training data read from txt lists: GT and its SR 2x / 3x / 4x versions.

Adapted from the dataset of Ryou et al. The degraded (LQ) images are not needed for training:
Stage 1 mixes the GT with its SR versions, and Stage 2 takes the original GT as input.
"""
import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import transforms

KEYS = ("gt", "sr2x", "sr3x", "sr4x")


def read_lists(paths, repeats):
    """Concatenate txt lists; repeats[i] is how often dataset i appears in one epoch."""
    assert len(paths) == len(repeats), f"{len(paths)} lists but {len(repeats)} repeat factors"
    out = []
    for path, n in zip(paths, repeats):
        with open(path) as f:
            out += [line.strip() for line in f if line.strip()] * n
    return out


class EnhancedGTDataset(torch.utils.data.Dataset):
    """lists: dict with KEYS, each a list of txt paths (one per dataset)."""

    def __init__(self, lists, repeats, resolution):
        self.files = {k: read_lists(lists[k], repeats) for k in KEYS}
        n = {k: len(v) for k, v in self.files.items()}
        assert len(set(n.values())) == 1, f"the lists have different lengths: {n}"
        self.size = (resolution, resolution)

    def __len__(self):
        return len(self.files["gt"])

    def __getitem__(self, idx):
        imgs = {k: Image.open(self.files[k][idx]).convert("RGB") for k in KEYS}
        box = transforms.RandomCrop.get_params(imgs["gt"], output_size=self.size)   # same crop and flip for all
        flip = random.random() < 0.5
        out = {}
        for k, im in imgs.items():
            im = TF.crop(im, *box)
            if flip:
                im = TF.hflip(im)
            t = torch.from_numpy((np.asarray(im) / 255.0).transpose(2, 0, 1).copy()).float()
            out[k] = TF.normalize(t, mean=[0.5], std=[0.5])                         # [0, 1] -> [-1, 1]
        return out
