"""Summarize validation-only tuning runs and select one configuration shared by all Transformer variants.

Selection rule (fixed before tuning): among configurations run for every listed model, choose the one
with the lowest validation MSE averaged across those models. The test split is never read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from run_tabular_baselines import make_features, split_masks

HYPERPARAMETERS = {
    "learning_rate": "--lr", "weight_decay": "--weight-decay", "dropout": "--dropout",
    "embedding_dim": "--embedding-dim", "encoder_layers": "--layers", "attention_heads": "--heads",
}


def validation_baselines(data: Path) -> tuple[dict[str, float], int]:
    """Validation MSE of the feature-free forecasts, fitted on training labels only."""
    featured = make_features(pd.read_csv(data, parse_dates=["date"]))
    train_mask, valid_mask, _ = split_masks(featured)
    train, valid = featured[train_mask], featured[valid_mask]
    target = valid["target"]
    means = train.groupby("ticker")["target"].mean()
    return {
        "zero_return": float((target ** 2).mean()),
        "historical_mean": float(((target - valid["ticker"].map(means)) ** 2).mean()),
    }, len(valid)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("financial_transformer/results/tuning"))
    parser.add_argument("--data", type=Path, default=Path("financial_transformer/data/ohlcv.csv"))
    parser.add_argument("--models", nargs="+", default=["patch_transformer", "pca_transformer"])
    args = parser.parse_args()

    records = []
    for path in sorted(args.runs.glob("*.json")):
        run = json.loads(path.read_text())
        if "validation_mse" not in run or "history" not in run:
            continue  # Not a training-run record (e.g. this script's own output).
        if not run.get("tag"):
            raise ValueError(f"{path} has no --tag; tuning runs need a configuration label")
        if not run.get("validation_only"):
            raise ValueError(f"{path} was not a --validation-only run; tuning must not produce test predictions")
        records.append({
            "tag": run["tag"], "model": run["model"], "seed": run["seed"],
            **{name: run[name] for name in HYPERPARAMETERS},
            "parameters": run["parameters"], "validation_samples": run["validation_samples"],
            "validation_mse_epoch0": run["validation_mse_epoch0"], "validation_mse": run["validation_mse"],
            "best_epoch": run["best_epoch"], "epochs_run": run["epochs_run"], "seconds": run["seconds"],
            "data_sha256": run["data_sha256"],
        })
    if not records:
        raise ValueError(f"No tuning runs found in {args.runs}")
    runs = pd.DataFrame(records).sort_values(["tag", "model", "seed"]).reset_index(drop=True)
    if runs["data_sha256"].nunique() != 1:
        raise ValueError("Tuning runs used different data snapshots")
    if runs.duplicated(["tag", "model", "seed"]).any():
        raise ValueError("Duplicate tag/model/seed tuning runs")
    if (runs.groupby("tag")[list(HYPERPARAMETERS)].nunique() > 1).any().any():
        raise ValueError("A tag was reused for different hyperparameters")

    baselines, valid_rows = validation_baselines(args.data)
    if not runs["validation_samples"].eq(valid_rows).all():
        raise ValueError("Transformer validation samples differ from the baseline validation rows")
    runs["beats_zero"] = runs["validation_mse"] < baselines["zero_return"]
    runs["beats_historical_mean"] = runs["validation_mse"] < baselines["historical_mean"]

    per_model = runs.loc[runs["model"].isin(args.models)]
    complete = per_model.groupby("tag")["model"].nunique().eq(len(args.models))
    if not complete.any():
        raise ValueError(f"No configuration was run for all of {args.models}")
    skipped = complete.index[~complete].tolist()
    if skipped:
        print(f"WARNING: excluded incomplete configurations from selection: {skipped}")
    selection = (per_model.loc[per_model["tag"].isin(complete.index[complete])]
                 .groupby(["tag", *HYPERPARAMETERS], as_index=False)["validation_mse"].mean()
                 .rename(columns={"validation_mse": "mean_validation_mse"})
                 .sort_values("mean_validation_mse").reset_index(drop=True))
    best = selection.iloc[0]

    runs.drop(columns="data_sha256").to_csv(args.runs / "tuning_summary.csv", index=False)
    selection.to_csv(args.runs / "tuning_selection.csv", index=False)
    (args.runs / "validation_baselines.json").write_text(json.dumps(
        {**baselines, "validation_rows": valid_rows, "selected_tag": best["tag"]}, indent=2) + "\n")

    scale = 1e4
    view = runs[["tag", "model", *HYPERPARAMETERS, "validation_mse_epoch0", "validation_mse",
                 "best_epoch", "epochs_run", "beats_zero"]].copy()
    view[["validation_mse_epoch0", "validation_mse"]] *= scale
    print("Validation MSE x1e-4 (lower is better)")
    print(f"  zero_return      {baselines['zero_return'] * scale:.5f}")
    print(f"  historical_mean  {baselines['historical_mean'] * scale:.5f}\n")
    print(view.to_string(index=False, float_format=lambda value: f"{value:.5g}"))
    print("\nMean validation MSE x1e-4 across", ", ".join(args.models))
    print((selection.assign(mean_validation_mse=selection["mean_validation_mse"] * scale))
          .to_string(index=False, float_format=lambda value: f"{value:.5g}"))
    flags = " ".join(f"{flag} {best[name]:g}" for name, flag in HYPERPARAMETERS.items())
    print(f"\nSelected configuration: {best['tag']}")
    print(f"Stage-2 flags: {flags}")


if __name__ == "__main__":
    main()
