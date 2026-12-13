"""DRIVE loading, preprocessing, the 5-fold split and the whole-image training set."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

N_FOLDS = 5


@dataclass
class Record:
    id: str
    rgb: np.ndarray   # (H, W, 3) uint8, original photo
    img: np.ndarray   # (H, W) float32, network input
    fov: np.ndarray   # (H, W) bool, field-of-view mask
    gt: np.ndarray    # (H, W) uint8 {0, 1}, 1st-observer vessel label


def preprocess(rgb: np.ndarray, fov: np.ndarray, clip_limit=2.0, gamma=1.2) -> np.ndarray:
    """Green channel -> CLAHE -> gamma -> standardise inside the FOV (0 outside)."""
    g = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(rgb[..., 1])
    g = (g.astype(np.float32) / 255.0) ** (1.0 / gamma)
    vals = g[fov]
    g = (g - vals.mean()) / (vals.std() + 1e-6)
    g[~fov] = 0.0
    return g.astype(np.float32)


def _read_binary(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L")) > 127


def load_split(root: str | Path, split: str) -> list[Record]:
    """Load data/<split>, split = 'training' (21-40) or 'test' (01-20)."""
    d = Path(root) / split
    records = []
    for img_path in sorted((d / "images").glob("*.tif")):
        rid = img_path.name.split("_")[0]
        rgb = np.array(Image.open(img_path).convert("RGB"))
        fov = _read_binary(next((d / "mask").glob(f"{rid}_*mask*.gif")))
        gt = _read_binary(d / "1st_manual" / f"{rid}_manual1.gif").astype(np.uint8)
        records.append(Record(rid, rgb, preprocess(rgb, fov), fov, gt))
    if not records:
        raise FileNotFoundError(f"No .tif images found in {d / 'images'}")
    return records


def make_split(root, k: int):
    """Fold k: val = 4 of the training images (21-24 for k=0, 25-28 for k=1, ...), train = the other 16,
    test = 01-20."""
    if not 0 <= k < N_FOLDS:
        raise ValueError(f"fold must be 0..{N_FOLDS - 1}")
    train_all = load_split(root, "training")
    per = len(train_all) // N_FOLDS
    val = train_all[k * per:(k + 1) * per]
    return train_all[:k * per] + train_all[(k + 1) * per:], val, load_split(root, "test")


class FullImageDataset(Dataset):
    """Random training images with rot90 / flip / intensity augmentation, zero-padded to size x size."""

    def __init__(self, records: list[Record], size=592, n_images=80, augment=True, seed=0):
        self.records = records
        self.size = size
        self.n = n_images
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def _pad(self, a: np.ndarray) -> np.ndarray:
        h, w = a.shape
        top, left = (self.size - h) // 2, (self.size - w) // 2
        out = np.zeros((self.size, self.size), np.float32)
        out[top:top + h, left:left + w] = a
        return out

    def __getitem__(self, _):
        rng = self.rng
        r = self.records[rng.integers(len(self.records))]
        x, y = r.img, r.gt.astype(np.float32)
        if self.augment:
            k = rng.integers(4)
            x, y = np.rot90(x, k), np.rot90(y, k)
            if rng.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if rng.random() < 0.5:
                x, y = x[::-1], y[::-1]
        x, y = self._pad(x), self._pad(y)
        if self.augment:   # after padding, so the padded area gets the same shift
            x = x * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)
        return torch.from_numpy(x)[None], torch.from_numpy(y)[None]
