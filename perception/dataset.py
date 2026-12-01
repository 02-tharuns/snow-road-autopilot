"""PyTorch dataset: CARLA frames with snow added on the fly.

Each item: (image tensor 3xHxW normalised for SegFormer, label tensor HxW with classes
0 background, 1 road, 2 ego lane, 3 lane marking, and with num_classes=5 also 4 roadside
(guardrails, poles, signs, fences, walls, sidewalks/kerbs, terrain, vegetation) - made on the fly from the
saved CARLA semantic tags, so no new data collection is needed).

Snow modes:
    'none'   -> always clear roads            (baseline model)
    'random' -> random level, mostly snowy    (snow model)
    float    -> fixed level, for evaluation   (e.g. 1.0 = heavy)
"""
import csv
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from sim.snow import SnowRenderer

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # ImageNet, RGB
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# CARLA 0.9.15 semantic tags counted as "roadside": Sidewalks 2, Walls 4, Fences 5, Poles 6, TrafficLight 7,
# TrafficSigns 8, Vegetation 9, Terrain 10, Static 20, Ground 25, GuardRail 28
ROADSIDE_TAGS = np.array([2, 4, 5, 6, 7, 8, 9, 10, 20, 25, 28], dtype=np.uint8)
CLS_ROADSIDE = 4


def add_roadside(label, tags):
    """Mark roadside objects (class 4) in a 4-class label, wherever it is still background."""
    label = label.copy()
    label[(label == 0) & np.isin(tags, ROADSIDE_TAGS)] = CLS_ROADSIDE
    return label


def to_tensor(bgr):
    """BGR uint8 HxWx3 -> normalised RGB float tensor 3xHxW."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


def read_ids(root, towns=None, exclude_towns=None):
    ids = []
    with open(os.path.join(root, "meta.csv")) as f:
        for row in csv.DictReader(f):
            t = row["town"]
            if towns and t not in towns:
                continue
            if exclude_towns and t in exclude_towns:
                continue
            ids.append(row["id"])
    return ids


class SnowRoadDataset(Dataset):
    """ids: list of frame ids in `root`, or list of (root, id) pairs to combine several data folders."""

    def __init__(self, root, ids, snow="random", augment=True, seed=0, num_classes=4):
        self.items = [i if isinstance(i, tuple) else (root, i) for i in ids]
        self.num_classes = num_classes
        self.ids, self.snow_mode, self.augment = ids, snow, augment
        self.seed = seed
        self._snow = None  # created lazily inside each worker process

    def __len__(self):
        return len(self.items)

    def _renderer(self):
        if self._snow is None:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info else 0
            self._snow = SnowRenderer(seed=self.seed * 100 + wid)
            self._rng = random.Random(self.seed * 100 + wid)
        return self._snow

    def _level(self):
        if self.snow_mode == "none":
            return 0.0
        if self.snow_mode == "random":
            r = self._rng.random()
            if r < 0.15:
                return 0.0
            if r < 0.45:
                return 1.0                       # extra heavy-snow samples
            return self._rng.uniform(0.2, 1.0)
        return float(self.snow_mode)

    def load(self, i):
        root, fid = self.items[i]
        bgr = cv2.imread(os.path.join(root, "rgb", fid + ".jpg"), cv2.IMREAD_COLOR)
        tags = cv2.imread(os.path.join(root, "tags", fid + ".png"), cv2.IMREAD_UNCHANGED)
        label = cv2.imread(os.path.join(root, "label", fid + ".png"), cv2.IMREAD_UNCHANGED)
        return bgr, tags, label

    def __getitem__(self, i):
        snow = self._renderer()
        bgr, tags, label = self.load(i)
        if self.num_classes >= 5:
            label = add_roadside(label, tags)
        level = self._level()
        img = snow.apply(bgr, tags, level) if level > 0 else bgr

        if self.augment:
            rng = self._rng
            if rng.random() < 0.5:                     # mirror image (left/right)
                img, label = img[:, ::-1], label[:, ::-1]
            if rng.random() < 0.8:                     # brightness / contrast
                a, b = rng.uniform(0.75, 1.25), rng.uniform(-25, 25)
                img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
            if rng.random() < 0.2:                     # slight blur (motion / focus)
                img = cv2.GaussianBlur(img, (5, 5), 0)

        return to_tensor(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(label)).long()
