"""Tests for the EuroSAT-MS loader and split logic (synthetic GeoTIFFs)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import rasterio
import torch

from src.downstream.eurosat import (
    EUROSAT_CLASSES,
    EuroSATDataset,
    class_counts,
    load_norm_stats,
    read_split,
    scan_samples,
    stratified_split,
    write_splits,
)


def _write_patch(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.full((13, 64, 64), value, dtype=np.uint16)
    profile = {
        "driver": "GTiff",
        "height": 64,
        "width": 64,
        "count": 13,
        "dtype": "uint16",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)


def _make_root(tmp_path: Path, n_per_class: int = 10) -> Path:
    root = tmp_path / "EuroSAT_MS"
    for label, name in enumerate(EUROSAT_CLASSES[:2]):
        for index in range(n_per_class):
            _write_patch(root / name / f"{name}_{index}.tif", (label + 1) * 1000)
    return root


def test_scan_finds_all_patches(tmp_path):
    root = _make_root(tmp_path, n_per_class=4)
    samples = scan_samples(root)
    assert len(samples) == 8
    assert {label for _, label in samples} == {0, 1}


def test_split_is_deterministic_and_stratified(tmp_path):
    root = _make_root(tmp_path, n_per_class=10)
    samples = scan_samples(root)
    first = stratified_split(samples, seed=42)
    second = stratified_split(samples, seed=42)
    assert first == second
    assert sum(len(part) for part in first.values()) == len(samples)
    for part in first.values():
        counts = class_counts(part)
        assert counts["AnnualCrop"] > 0
        assert counts["Forest"] > 0


def test_split_csv_roundtrip(tmp_path):
    root = _make_root(tmp_path, n_per_class=10)
    splits = stratified_split(scan_samples(root))
    paths = write_splits(splits, tmp_path / "splits")
    loaded = read_split(paths["test"])
    assert loaded == splits["test"]


def test_dataset_returns_normalised_four_band_tensor(tmp_path):
    root = _make_root(tmp_path, n_per_class=2)
    samples = scan_samples(root)[:2]
    mean = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    std = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    dataset = EuroSATDataset(samples, mean=mean, std=std)
    image, label = dataset[0]
    assert image.shape == (4, 64, 64)
    assert image.dtype == torch.float32
    assert isinstance(label, int)
    # Constant 0.1 reflectance -> (0.1 - mean) / std per band.
    assert torch.allclose(image[:, 0, 0], torch.tensor([0.0, -0.5, -0.6667, -0.75]), atol=1e-3)


def test_load_norm_stats_reads_project_json():
    stats_path = Path(__file__).parent.parent.parent / "data" / "metadata" / "sentinel2" / "normalization_stats.json"
    if not stats_path.exists():
        return  # data not present in a clean checkout
    mean, std = load_norm_stats(stats_path)
    assert mean.shape == (4,) and std.shape == (4,)
    assert np.all(std > 0)
