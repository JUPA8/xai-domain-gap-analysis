# Dataset and split loading for the corrected (v2) pipeline.
#
# splits.json stores the HPC cluster paths from the original training run. The same
# 2000 images are all present locally, so instead of rewriting splits.json (which
# would destroy the record of what was actually trained on) the paths are resolved
# by filename against the local dataset directories.

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from preprocess_v2 import load_image

ROOT = Path(__file__).resolve().parent.parent


def local_index():
    cs = {}
    for split in ["train", "val", "test"]:
        for p in (ROOT / f"leftImg8bit_trainvaltest/leftImg8bit/{split}").rglob("*.png"):
            cs[p.name] = p
    gta = {p.name: p for p in (ROOT / "images").glob("*.png")}
    return cs, gta


def load_splits(splits_path=None):
    """Return {split: [(local_path, label), ...]} using the original splits.json."""
    splits_path = splits_path or ROOT / "splits.json"
    raw = json.load(open(splits_path))
    cs, gta = local_index()

    out = {}
    for split in ["train", "val", "test"]:
        items = []
        for p, lab in zip(raw[split]["paths"], raw[split]["labels"]):
            name = Path(p).name
            src = gta if lab == 1 else cs          # 1 = GTA5 synthetic, 0 = Cityscapes real
            if name not in src:
                raise FileNotFoundError(f"{name} from split '{split}' not found locally")
            items.append((src[name], lab))
        out[split] = items
    return out


class DomainData(Dataset):
    def __init__(self, items, train=False, seed=0):
        self.items = items
        self.train = train
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, e):
        # Augmentation randomness is derived from (seed, epoch, index) so a run is
        # reproducible regardless of how many dataloader workers are used.
        self.epoch = e

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_007 + i) if self.train else None
        x = load_image(path, train=self.train, rng=rng)
        return {
            "image": x,
            "label": torch.tensor(float(label)),
            "path": str(path),
        }
