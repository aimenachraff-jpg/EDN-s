"""EuroSAT-MS loader for the fixed-backbone downstream evaluation (Phase 7).

EuroSAT patches are 64x64 Sentinel-2 L1C TOA reflectance GeoTIFFs with 13
bands.  This project uses the same four 10 m bands as the SR pipeline
(B2, B3, B4, B8), normalised with the train-only Sentinel-2 statistics.

The split is stratified per class and written once to CSV so every model is
evaluated on exactly the same patches.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

EUROSAT_CLASSES: Tuple[str, ...] = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)

# EuroSAT MS band order: B01..B12, B08A.  0-based indices for B2/B3/B4/B8.
SELECTED_BANDS: Tuple[int, ...] = (1, 2, 3, 7)
BAND_NAMES: Tuple[str, ...] = ("B2", "B3", "B4", "B8")
REFLECTANCE_SCALE = 10000.0

Sample = Tuple[str, int]


def find_root(path: str | Path) -> Path:
    """Accept either the zip extraction root or the EuroSAT_MS folder itself."""
    path = Path(path)
    nested = path / "EuroSAT_MS"
    if nested.is_dir():
        return nested
    return path


def scan_samples(root: str | Path) -> List[Sample]:
    """Return (path, label) for every .tif under the class folders."""
    root = find_root(root)
    samples: List[Sample] = []
    for label, class_name in enumerate(EUROSAT_CLASSES):
        class_dir = root / class_name
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.glob("*.tif")):
            samples.append((str(path), label))
    if not samples:
        raise FileNotFoundError(f"no EuroSAT .tif files found under {root}")
    return samples


def stratified_split(
    samples: Sequence[Sample],
    seed: int = 42,
    fractions: Tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> Dict[str, List[Sample]]:
    """Deterministic per-class split; prevents class imbalance across splits."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1.0")

    rng = np.random.default_rng(seed)
    by_class: Dict[int, List[Sample]] = {}
    for sample in samples:
        by_class.setdefault(sample[1], []).append(sample)

    splits: Dict[str, List[Sample]] = {"train": [], "val": [], "test": []}
    for label in sorted(by_class):
        items = list(by_class[label])
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * fractions[0]))
        n_val = int(round(n * fractions[1]))
        # Guarantee at least one sample per split for tiny synthetic datasets.
        n_train = max(1, min(n_train, n - 2))
        n_val = max(1, min(n_val, n - n_train - 1))
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train:n_train + n_val])
        splits["test"].extend(items[n_train + n_val:])

    for name in splits:
        splits[name].sort(key=lambda item: item[0])
    return splits


def write_splits(splits: Dict[str, List[Sample]], out_dir: str | Path) -> Dict[str, Path]:
    """Persist split CSVs (path,label) and return their locations."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for name, samples in splits.items():
        path = out_dir / f"eurosat_{name}.csv"
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "label"])
            writer.writerows(samples)
        paths[name] = path
    return paths


def read_split(path: str | Path) -> List[Sample]:
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [(row["path"], int(row["label"])) for row in rows]


def load_norm_stats(stats_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-band mean/std in B2,B3,B4,B8 order from a stats JSON."""
    import json

    with open(stats_path) as handle:
        payload = json.load(handle)
    bands = payload["bands"]
    mean = np.array([bands[name]["mean"] for name in BAND_NAMES], dtype=np.float32)
    std = np.array([bands[name]["std"] for name in BAND_NAMES], dtype=np.float32)
    return mean, std


class EuroSATDataset(Dataset):
    """4-band EuroSAT patches, normalised with the project's train statistics."""

    def __init__(
        self,
        samples: Sequence[Sample],
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
        augment: bool = False,
        normalize: bool = True,
        seed: int = 42,
    ):
        self.samples = list(samples)
        self.mean = np.zeros(4, dtype=np.float32) if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = np.ones(4, dtype=np.float32) if std is None else np.asarray(std, dtype=np.float32)
        self.augment = augment
        self.normalize = normalize
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def _read_patch(self, path: str) -> np.ndarray:
        with rasterio.open(path) as src:
            arr = src.read(indexes=[index + 1 for index in SELECTED_BANDS]).astype(np.float32)
        arr = np.clip(arr / REFLECTANCE_SCALE, 0.0, 1.0)
        return arr

    def _augment(self, arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < 0.5:
            arr = arr[:, :, ::-1]
        if rng.random() < 0.5:
            arr = arr[:, ::-1, :]
        if rng.random() < 0.5:
            arr = np.rot90(arr, k=int(rng.integers(1, 4)), axes=(1, 2))
        return np.ascontiguousarray(arr)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        arr = self._read_patch(path)
        if self.augment:
            arr = self._augment(arr, self._rng)
        if self.normalize:
            arr = (arr - self.mean[:, None, None]) / (self.std[:, None, None] + 1e-8)
        return torch.from_numpy(arr), int(label)


def class_counts(samples: Iterable[Sample]) -> Dict[str, int]:
    counts = {name: 0 for name in EUROSAT_CLASSES}
    for _, label in samples:
        counts[EUROSAT_CLASSES[label]] += 1
    return counts
