"""Permutation importance of the tabular baselines, measured on the 2022--2023 validation split."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance

from run_tabular_baselines import FEATURES, build_models, make_features, split_masks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("financial_transformer/data/ohlcv.csv"))
    parser.add_argument("--output", type=Path, default=Path("financial_transformer/results/analysis/feature_importance.csv"))
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    featured = make_features(pd.read_csv(args.data, parse_dates=["date"]))
    train_mask, valid_mask, _ = split_masks(featured)
    train, valid = featured[train_mask], featured[valid_mask]
    columns = FEATURES + ["ticker"]

    rows = []
    for name, model in build_models().items():
        # Same fit as run_tabular_baselines: training split only. Importance never touches the test split.
        model.fit(train[columns], train["target"])
        result = permutation_importance(
            model, valid[columns], valid["target"], scoring="neg_mean_absolute_error",
            n_repeats=args.repeats, random_state=7,
        )
        for column, mean, std in zip(columns, result.importances_mean, result.importances_std):
            # With a negated-MAE score, importance is the MAE increase caused by shuffling the column.
            rows.append({"model": name, "feature": column, "mae_increase_bps": mean * 1e4, "std_bps": std * 1e4})
    importance = pd.DataFrame(rows).sort_values(["model", "mae_increase_bps"], ascending=[True, False])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(args.output, index=False)
    print(importance.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
