"""Train the project PatchTST-style model with a strict chronological split."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from patch_transformer import PatchTransformer
from run_tabular_baselines import FEATURE_SETS, FEATURES, make_features, split_masks


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_windows(
    frame: pd.DataFrame, context: int, mean: np.ndarray, std: np.ndarray, pca: PCA | None,
    features: list[str] = FEATURES,
) -> tuple[np.ndarray, pd.DataFrame]:
    windows, targets, identifiers = [], [], []
    for ticker, group in frame.groupby("ticker", sort=False):
        group = group.sort_values("date").reset_index(drop=True)
        values = ((group[features].to_numpy(dtype=np.float32) - mean) / std).astype(np.float32)
        if pca is not None:
            values = pca.transform(values).astype(np.float32)
        for row in range(context - 1, len(group)):
            windows.append(values[row - context + 1 : row + 1])
            targets.append(group.loc[row, ["target", "target_date"]].tolist())
            identifiers.append((group.loc[row, "date"], ticker))
    metadata = pd.DataFrame(identifiers, columns=["date", "ticker"])
    metadata[["target", "target_date"]] = pd.DataFrame(targets, index=metadata.index)
    return np.asarray(windows), metadata


def scaled_mse(model: nn.Module, x: np.ndarray, y: np.ndarray, compute: torch.device) -> float:
    """Validation MSE in the scaled (percentage-point) units used for training."""
    model.eval()
    with torch.no_grad():
        errors = [
            (model(batch_x.to(compute)) - batch_y.to(compute)).square().sum().item()
            for batch_x, batch_y in zip(torch.from_numpy(x).split(128), torch.from_numpy(y).split(128))
        ]
    return sum(errors) / len(y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("financial_transformer/data/ohlcv.csv"))
    parser.add_argument("--output", type=Path, default=Path("financial_transformer/results/patch_transformer_predictions.csv"))
    parser.add_argument("--context", type=int, default=60, choices=[60, 120])
    parser.add_argument("--patch", type=int, default=5, choices=[5, 10])
    parser.add_argument("--pca-variance", type=float, default=None)
    parser.add_argument("--feature-set", default="all", choices=sorted(FEATURE_SETS))
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--tag", default=None, help="Optional configuration label recorded in the run JSON")
    parser.add_argument("--validation-only", action="store_true",
                        help="Tune on validation only: skip test predictions and write just the run JSON")
    args = parser.parse_args()
    started = time.monotonic()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.pca_variance is not None and not 0 < args.pca_variance < 1:
        parser.error("--pca-variance must be strictly between 0 and 1")
    if args.pca_variance is not None and args.feature_set != "all":
        parser.error("--pca-variance is only defined for --feature-set all")
    if args.lr <= 0 or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        parser.error("--lr must be positive, --weight-decay non-negative and --dropout in [0, 1)")
    if args.embedding_dim % args.heads:
        parser.error("--embedding-dim must be divisible by --heads")
    if args.pca_variance is not None:
        model_name = "pca_transformer"
    elif args.feature_set == "returns":
        model_name = "returns_transformer"
    else:
        model_name = "patch_transformer"
    if args.context % args.patch:
        raise ValueError("Context must be divisible by patch length")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    compute = device()
    if args.require_gpu and compute.type == "cpu":
        raise RuntimeError("No CUDA or MPS accelerator is available")

    features = FEATURE_SETS[args.feature_set]
    raw = pd.read_csv(args.data, parse_dates=["date"])
    featured = make_features(raw)
    train_rows = featured[split_masks(featured)[0]]
    mean = train_rows[features].mean().to_numpy(dtype=np.float32)
    std = train_rows[features].std().replace(0, 1).to_numpy(dtype=np.float32)
    pca = None
    if args.pca_variance is not None:
        standardized = (train_rows[features].to_numpy(dtype=np.float32) - mean) / std
        pca = PCA(n_components=args.pca_variance, svd_solver="full").fit(standardized)
    windows, metadata = build_windows(featured, args.context, mean, std, pca, features)
    train_mask, valid_mask, test_mask = split_masks(metadata)
    train_x, valid_x, test_x = (windows[mask.to_numpy()] for mask in (train_mask, valid_mask, test_mask))
    train_y = metadata.loc[train_mask, "target"].to_numpy(dtype=np.float32)
    valid_y = metadata.loc[valid_mask, "target"].to_numpy(dtype=np.float32)
    if min(len(train_x), len(valid_x), len(test_x)) == 0:
        raise ValueError("Empty sequence partition; check date coverage and context length")

    model = PatchTransformer(
        train_x.shape[-1], context_length=args.context, patch_length=args.patch,
        embedding_dim=args.embedding_dim, attention_heads=args.heads,
        encoder_layers=args.layers, dropout=args.dropout,
    ).to(compute)
    # Express the same MSE objective in percentage points for numerical conditioning.
    train_y *= 100
    valid_y *= 100
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)), batch_size=128, shuffle=True)
    # The untrained model is a diagnostic reference only; checkpoints are selected from trained epochs.
    initial_valid = scaled_mse(model, valid_x, valid_y, compute)
    history = [{"epoch": 0, "train_mse": None, "validation_mse": initial_valid / 10000}]
    print(f"{model_name} seed={args.seed} epoch=0 validation_mse={initial_valid / 10000:.8f}", flush=True)
    best_state, best_valid, best_epoch, stale = None, float("inf"), 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_error = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x.to(compute)), batch_y.to(compute))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_error += loss.item() * len(batch_y)
        valid_loss = scaled_mse(model, valid_x, valid_y, compute)
        history.append({"epoch": epoch, "train_mse": train_error / len(train_y) / 10000, "validation_mse": valid_loss / 10000})
        print(f"{model_name} seed={args.seed} epoch={epoch} validation_mse={valid_loss / 10000:.8f}", flush=True)
        if valid_loss < best_valid:
            best_epoch = epoch
            best_valid, stale = valid_loss, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 5:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a finite validation loss")
    model.load_state_dict(best_state)
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions = 0
    if not args.validation_only:
        with torch.no_grad():
            predicted = np.concatenate([
                model(batch.to(compute)).cpu().numpy()
                for batch in torch.from_numpy(test_x).split(128)
            ]) / 100
        output = metadata.loc[test_mask, ["date", "ticker", "target"]].copy()
        output["model"] = model_name
        output["prediction"] = predicted
        output.to_csv(args.output, index=False)
        predictions = len(output)
    args.output.with_suffix(".json").write_text(json.dumps({
        "model": model_name, "tag": args.tag, "seed": args.seed, "device": compute.type,
        "validation_only": args.validation_only,
        "torch": str(torch.__version__), "pandas": pd.__version__, "numpy": np.__version__,
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "context": args.context, "patch": args.patch, "feature_set": args.feature_set,
        "features": features, "scaler_mean": mean.tolist(), "scaler_std": std.tolist(),
        "pca": None if pca is None else {
            "variance_threshold": args.pca_variance,
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "components": pca.components_.tolist(), "center": pca.mean_.tolist(),
        },
        "batch_size": 128, "learning_rate": args.lr, "weight_decay": args.weight_decay,
        "dropout": args.dropout, "embedding_dim": args.embedding_dim,
        "encoder_layers": args.layers, "attention_heads": args.heads,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_samples": len(train_y), "validation_samples": len(valid_y), "test_samples": len(test_x),
        "best_epoch": best_epoch, "epochs_run": epoch, "max_epochs": args.epochs,
        "validation_mse_epoch0": initial_valid / 10000,
        "validation_mse": best_valid / 10000, "history": history,
        "seconds": round(time.monotonic() - started, 2),
    }, indent=2) + "\n")
    if args.validation_only:
        print(f"device={compute.type}; validation-only run, best validation_mse={best_valid / 10000:.8f}")
    else:
        print(f"device={compute.type}; wrote {predictions} predictions")


if __name__ == "__main__":
    main()
