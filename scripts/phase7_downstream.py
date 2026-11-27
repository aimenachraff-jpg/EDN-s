"""Phase 7: fixed-backbone downstream evaluation on EuroSAT-MS.

Protocol (MD-207): train a 4-band scene classifier on HR EuroSAT patches,
freeze it, then evaluate HR, bicubic x4 and SR outputs on identical patches.
Semantic hallucination is the relative accuracy drop versus HR (MD-204,
threshold 15%), plus the per-patch "correct on HR, wrong on SR" rate.

Usage:
    python scripts/phase7_downstream.py --stage split
    python scripts/phase7_downstream.py --stage train --epochs 15
    python scripts/phase7_downstream.py --stage eval
    python scripts/phase7_downstream.py --stage all --epochs 15

The eval stage accepts extra SR checkpoints:
    --model-spec swinir=experiments/checkpoints/swinir_best.pt
    --model-spec realesrgan=experiments/checkpoints/realesrgan_best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.degradation.alsat2b_degradation import create_degradation  # noqa: E402
from src.downstream.classifier import (  # noqa: E402
    SmallCNN,
    evaluate_classifier,
    predict_tensor,
    set_seed,
    train_classifier,
)
from src.downstream.eurosat import (  # noqa: E402
    EUROSAT_CLASSES,
    EuroSATDataset,
    class_counts,
    find_root,
    load_norm_stats,
    read_split,
    scan_samples,
    stratified_split,
    write_splits,
)
from src.downstream.semantic import evaluate_predictions  # noqa: E402
from src.inference.inference import (  # noqa: E402
    bicubic_upscale,
    load_model_from_checkpoint,
)

DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "eurosat"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
STATS_PATH = PROJECT_ROOT / "data" / "metadata" / "sentinel2" / "normalization_stats.json"
CLASSIFIER_CKPT = PROJECT_ROOT / "experiments" / "checkpoints" / "eurosat_classifier.pt"
RESULTS_DIR = PROJECT_ROOT / "results" / "metrics"
TRAIN_OUT = RESULTS_DIR / "phase7_classifier_train.json"
EVAL_OUT = RESULTS_DIR / "phase7_eurosat.json"
DEFAULT_EDSR = PROJECT_ROOT / "experiments" / "checkpoints" / "edsr_small_phase5_best.pt"


def log(message: str) -> None:
    print(message, flush=True)


def prepare_splits(data_root: Path, seed: int = 42) -> dict:
    root = find_root(data_root)
    samples = scan_samples(root)
    splits = stratified_split(samples, seed=seed)
    paths = write_splits(splits, SPLIT_DIR)
    log(f"EuroSAT patches: {len(samples)} under {root}")
    for name, part in splits.items():
        log(f"  {name}: {len(part)} patches, classes={sum(1 for c in class_counts(part).values() if c)}")
    return {name: str(path) for name, path in paths.items()}


def load_splits(seed: int = 42) -> dict:
    expected = {name: SPLIT_DIR / f"eurosat_{name}.csv" for name in ("train", "val", "test")}
    if not all(path.exists() for path in expected.values()):
        prepare_splits(DATA_ROOT, seed=seed)
    return {name: read_split(path) for name, path in expected.items()}


def make_loader(
    samples,
    mean,
    std,
    batch_size,
    train: bool = False,
    normalize: bool = True,
    seed: int = 42,
):
    dataset = EuroSATDataset(
        samples,
        mean=mean,
        std=std,
        augment=train,
        normalize=normalize,
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )


def train_stage(args) -> dict:
    set_seed(args.seed)
    splits = load_splits(seed=args.seed)
    mean, std = load_norm_stats(STATS_PATH)
    train_loader = make_loader(splits["train"], mean, std, args.batch_size, train=True, seed=args.seed)
    val_loader = make_loader(splits["val"], mean, std, args.batch_size)

    model = SmallCNN(in_channels=4, num_classes=len(EUROSAT_CLASSES))
    result = train_classifier(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
    )

    val_metrics = evaluate_classifier(model, val_loader, device=args.device)
    if val_metrics["accuracy"] < args.min_val_accuracy and not args.allow_low_accuracy:
        raise SystemExit(
            f"val accuracy {val_metrics['accuracy']:.4f} < {args.min_val_accuracy:.2f}; "
            "refusing to run downstream evaluation with a degenerate classifier"
        )
    if len(set(val_metrics["predictions"])) < 2 and not args.allow_low_accuracy:
        raise SystemExit("classifier predicts a single class on validation; aborting")

    CLASSIFIER_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": list(EUROSAT_CLASSES),
            "mean": mean,
            "std": std,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "config": {
                "in_channels": 4,
                "num_classes": len(EUROSAT_CLASSES),
                "epochs": args.epochs,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "dataset": "EuroSAT-MS B2/B3/B4/B8",
            },
        },
        CLASSIFIER_CKPT,
    )

    payload = {
        "phase": "phase7_downstream",
        "stage": "classifier_training",
        "dataset": "EuroSAT-MS (B2,B3,B4,B8; 64x64; L1C TOA)",
        "n_train": len(train_loader.dataset),
        "n_val": len(val_loader.dataset),
        "best_val_accuracy": result["best_val_accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "per_class_accuracy": val_metrics["per_class_accuracy"],
        "history": result["history"],
        "elapsed_s": result["elapsed_s"],
        "checkpoint": str(CLASSIFIER_CKPT),
        "seed": args.seed,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_OUT.write_text(json.dumps(payload, indent=2))
    log(f"saved -> {TRAIN_OUT}")
    log(f"classifier -> {CLASSIFIER_CKPT} (val acc {val_metrics['accuracy']:.4f})")
    return payload


def parse_model_specs(args) -> dict:
    specs = {}
    for spec in args.model_spec or []:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"bad --model-spec {spec!r}; expected name=path")
        if name.startswith("swinir"):
            model_type = "swinir"
        elif name.startswith("real"):
            model_type = "realesrgan"
        else:
            model_type = "edsr"
        specs[name] = (model_type, str(PROJECT_ROOT / path if not Path(path).is_absolute() else Path(path)))
    if not specs and DEFAULT_EDSR.exists():
        specs["edsr"] = ("edsr", str(DEFAULT_EDSR))
    return specs


@torch.no_grad()
def eval_stage(args) -> dict:
    set_seed(args.seed)
    if not CLASSIFIER_CKPT.exists():
        raise SystemExit(f"missing classifier checkpoint {CLASSIFIER_CKPT}; run --stage train first")
    checkpoint = torch.load(CLASSIFIER_CKPT, map_location="cpu", weights_only=False)
    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    std = np.asarray(checkpoint["std"], dtype=np.float32)

    splits = load_splits(seed=args.seed)
    test_samples = splits["test"][: args.limit] if args.limit else splits["test"]
    test_loader = make_loader(test_samples, mean, std, args.batch_size, train=False, normalize=False, seed=args.seed)
    log(f"test patches: {len(test_loader.dataset)}")

    classifier = SmallCNN(in_channels=4, num_classes=len(EUROSAT_CLASSES))
    classifier.load_state_dict(checkpoint["model_state_dict"])
    classifier.eval()

    model_specs = parse_model_specs(args)
    sr_models = {}
    for name, (model_type, path) in model_specs.items():
        if not Path(path).exists():
            raise SystemExit(f"checkpoint for {name} not found: {path}")
        log(f"loading {name} ({model_type}) from {path}")
        sr_models[name] = load_model_from_checkpoint(path, model_type, device=args.device)

    degradation = create_degradation(str(PROJECT_ROOT / "configs" / "degradation" / "alsat2b.yaml"))
    mean_t = torch.from_numpy(mean).view(1, 4, 1, 1)
    std_t = torch.from_numpy(std).view(1, 4, 1, 1)

    hr_pred_batches: list = []
    model_pred_batches: dict = {}
    labels_batches: list = []
    started = time.time()

    n_batches = (len(test_loader.dataset) + args.batch_size - 1) // args.batch_size
    for batch_index, batch in enumerate(test_loader):
        hr_raw = batch.float()  # [B,4,64,64] reflectance in [0,1]
        labels = batch[1]
        labels_batches.append(labels.numpy())
        hr_norm = (hr_raw - mean_t) / std_t
        hr_pred_batches.append(predict_tensor(classifier, hr_norm, device=args.device))

        lr_raw = np.stack([degradation.forward_ms_only(patch.numpy()) for patch in hr_raw])
        lr_raw = np.asarray(lr_raw, dtype=np.float32)  # [B,4,16,16]
        bicubic_raw = np.stack([bicubic_upscale(patch, scale=4) for patch in lr_raw])
        bicubic_norm = (torch.from_numpy(bicubic_raw) - mean_t) / std_t
        model_pred_batches.setdefault("bicubic", []).append(predict_tensor(classifier, bicubic_norm, device=args.device))

        lr_norm = (torch.from_numpy(lr_raw) - mean_t) / std_t
        for name, model in sr_models.items():
            with torch.no_grad():
                sr_norm = model(lr_norm.to(args.device)).cpu()
            sr_norm = torch.clamp(sr_norm, -5.0, 5.0)
            model_pred_batches.setdefault(name, []).append(predict_tensor(classifier, sr_norm, device=args.device))

        if (batch_index + 1) % max(n_batches // 5, 1) == 0 or batch_index + 1 == n_batches:
            log(f"  eval progress: batch {batch_index + 1}/{n_batches}")

    labels_array = np.concatenate(labels_batches)
    hr_array = np.concatenate(hr_pred_batches)
    results = {}

    def summarize(name: str, predictions) -> dict:
        preds = np.concatenate(predictions)
        semantic = evaluate_predictions(hr_array, preds, labels_array)
        return {
            "accuracy": float((preds == labels_array).mean()),
            "semantic": semantic,
        }

    results["hr"] = summarize("hr", [hr_array])
    for name, predictions in model_pred_batches.items():
        results[name] = summarize(name, predictions)

    payload = {
        "phase": "phase7_downstream",
        "stage": "fixed_backbone_eval",
        "dataset": "EuroSAT-MS test split (B2,B3,B4,B8; 64x64; L1C TOA)",
        "protocol": "MD-207 fixed backbone: classifier trained on HR, frozen for HR/bicubic/SR",
        "degradation": "ALSAT2BDegradation.forward_ms_only (configs/degradation/alsat2b.yaml)",
        "classifier": {
            "checkpoint": str(CLASSIFIER_CKPT),
            "val_accuracy": checkpoint.get("val_accuracy"),
            "val_macro_f1": checkpoint.get("val_macro_f1"),
        },
        "n_test": int(labels_array.size),
        "elapsed_s": round(time.time() - started, 1),
        "results": results,
        "limitations": [
            "EuroSAT is L1C TOA reflectance; the SR model was trained on L2A surface reflectance.",
            "Downstream labels are scene-level (classification), not per-pixel segmentation.",
        ],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_OUT.write_text(json.dumps(payload, indent=2))
    log(f"saved -> {EVAL_OUT}")
    for name, metrics in results.items():
        semantic = metrics["semantic"]
        log(
            f"  {name:12s} acc={metrics['accuracy']:.4f} "
            f"rel_drop={semantic['relative_drop']:.4f} "
            f"halluc_rate={semantic['semantic_hallucination_rate']:.4f} "
            f"detected={semantic['detected']}"
        )
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["split", "train", "eval", "all"], default="all")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="cap test patches (smoke runs)")
    parser.add_argument("--model-spec", action="append", default=None, help="name=checkpoint path")
    parser.add_argument("--min-val-accuracy", type=float, default=0.80)
    parser.add_argument("--allow-low-accuracy", action="store_true")
    args = parser.parse_args()

    if args.stage in ("split", "all"):
        prepare_splits(args.data_root, seed=args.seed)
    if args.stage in ("train", "all"):
        train_stage(args)
    if args.stage in ("eval", "all"):
        eval_stage(args)


if __name__ == "__main__":
    main()
