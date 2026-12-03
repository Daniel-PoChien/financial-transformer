"""Build the final report's tables (CSV + LaTeX) and figures (PDF + PNG) from saved experiment outputs.

Nothing is trained or re-fitted here: saved holdout predictions are only re-scored, so the test split
is not used for any new modelling decision.

Outputs in <results>/report:
  table*.tex/csv    booktabs tables, caption above, [htbp] (matches the course report template)
  figure*.pdf/png   column-width figures (3.4 in)
  wide*.pdf/png     full-width figures (6.5 in) for the single-column report template
Usage (from the repository root): python financial_transformer/src/make_report_figures.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from evaluate_matched import paired_mae_intervals
from run_tabular_baselines import make_features, split_masks

# Validated reference palette (light mode): categorical slots in fixed order, then chart chrome.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RED, NEUTRAL = "#ec4647", "#efefef"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BPS = 1e4
WIDE = 6.5  # text width of the single-column template (letter paper, 1 in margins)

NAMES = {
    "patch_transformer": "Full-feature Transformer",
    "pca_transformer": "PCA Transformer",
    "returns_transformer": "Returns-only Transformer",
    "historical_mean": "Historical mean",
    "zero_return": "Zero return",
    "ridge": "Ridge",
    "ridge_returns": "Ridge (returns only)",
    "hist_gradient_boosting": "HGB",
    "hist_gradient_boosting_returns": "HGB (returns only)",
    "chronos_bolt_small": "Chronos-Bolt-small",
    "equal_weight_long_only": "Equal-weight long-only",
    "cash": "Cash",
}
# Compact names for the comparison table, whose caption defines TF = Transformer.
TABLE_NAMES = {
    **NAMES, "patch_transformer": "Full-feature TF", "pca_transformer": "PCA TF",
    "returns_transformer": "Returns-only TF", "ridge_returns": "Ridge (returns)",
    "hist_gradient_boosting_returns": "HGB (returns)",
}
SHORT = {
    "patch_transformer": "Full TF", "pca_transformer": "PCA TF", "returns_transformer": "Returns TF",
    "historical_mean": "Hist. mean", "zero_return": "Zero", "ridge": "Ridge", "ridge_returns": "Ridge (ret.)",
    "hist_gradient_boosting": "HGB", "hist_gradient_boosting_returns": "HGB (ret.)",
    "chronos_bolt_small": "Chronos-Bolt",
}
TRANSFORMERS = ["patch_transformer", "pca_transformer", "returns_transformer"]
TABULAR = ["ridge", "ridge_returns", "hist_gradient_boosting", "hist_gradient_boosting_returns"]
REFERENCES = ["zero_return", "historical_mean"]
RIDGE_PARAMS = "alpha 10, standardized features + one-hot ticker"
HGB_PARAMS = "200 iterations, lr 0.05, 15 leaves, L2 1.0, seed 7"


def style(base: float) -> None:
    """Annotations use relative sizes ("small", "x-small"), so one base size scales a whole figure."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "xtick.labelsize": base - 1, "ytick.labelsize": base - 1, "legend.fontsize": base - 1,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 1.4, "pdf.fonttype": 42, "savefig.bbox": "tight",
    })


def save(fig: plt.Figure, out: Path, name: str, written: list[Path]) -> None:
    for suffix, options in ((".pdf", {}), (".png", {"dpi": 200})):
        path = out / f"{name}{suffix}"
        fig.savefig(path, **options)
        written.append(path)
    plt.close(fig)


def escape(value: object) -> str:
    text = str(value)
    for char in ("&", "%", "_", "#"):
        text = text.replace(char, "\\" + char)
    # A leading hyphen before a digit is a minus sign: typeset it as one ("-0.03" -> "$-$0.03").
    # The lookbehind leaves dates such as 2015-02-02 untouched.
    return re.sub(r"(?<!\w)-(?=\d)", "$-$", text)


def write_table(frame: pd.DataFrame, out: Path, name: str, caption: str, written: list[Path],
                align: str | None = None, bold: set[tuple[int, str]] = frozenset(),
                rules_before: set[int] = frozenset()) -> None:
    """Write a CSV and a booktabs LaTeX table with the caption above, as in the report template."""
    frame.to_csv(out / f"{name}.csv", index=False)
    columns = list(frame.columns)
    align = align or "l" + "r" * (len(columns) - 1)
    lines = ["\\begin{table}[htbp]", "\\centering", "\\small", f"\\caption{{{escape(caption)}}}",
             f"\\label{{tab:{name}}}", f"\\begin{{tabular}}{{{align}}}", "\\toprule",
             " & ".join(escape(column) for column in columns) + " \\\\", "\\midrule"]
    for index, row in enumerate(frame.itertuples(index=False)):
        if index in rules_before:
            lines.append("\\midrule")
        cells = [f"\\textbf{{{escape(value)}}}" if (index, column) in bold else escape(value)
                 for column, value in zip(columns, row)]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (out / f"{name}.tex").write_text("\n".join(lines))
    written += [out / f"{name}.csv", out / f"{name}.tex"]


def interval(intervals: pd.DataFrame, subject: str, reference: str) -> tuple[float, float, float]:
    """MAE(subject) - MAE(reference) with its 95% interval, in bps, from either stored orientation."""
    row = intervals.loc[intervals["model"].eq(subject) & intervals["reference"].eq(reference)]
    if len(row):
        r = row.iloc[0]
        return r["mae_difference"] * BPS, r["ci_low"] * BPS, r["ci_high"] * BPS
    row = intervals.loc[intervals["model"].eq(reference) & intervals["reference"].eq(subject)]
    if not len(row):
        raise ValueError(f"No paired interval for {subject} vs {reference}")
    r = row.iloc[0]
    return -r["mae_difference"] * BPS, -r["ci_high"] * BPS, -r["ci_low"] * BPS


def ci_text(low: float, high: float) -> str:
    # Three decimals: a bound such as +0.005 must not print as +0.00 next to "significant".
    return f"[{low:+.3f}, {high:+.3f}]"


def significant(low: float, high: float) -> str:
    return "yes" if low > 0 or high < 0 else "no"


# ----------------------------------------------------------------------------- tables

def table_main(preds, metrics, by_asset, out, written):
    error = preds.assign(error=(preds["target"] - preds["prediction"]).abs())
    per_ticker = error.groupby(["model", "ticker"])["error"].mean().unstack(0)
    wins = per_ticker.lt(per_ticker["historical_mean"], axis=0).sum()
    spearman = by_asset.groupby("model")["spearman"].mean()
    rows = []
    for _, r in metrics.sort_values("mae").iterrows():
        model = r["model"]
        rows.append({
            "Model": NAMES[model], "MAE (bps)": f"{r['mae'] * BPS:.2f}", "RMSE (bps)": f"{r['rmse'] * BPS:.2f}",
            "Dir. acc. (%)": f"{r['directional_accuracy'] * 100:.1f}",
            "Spearman": "undef." if pd.isna(spearman.get(model)) else f"{spearman[model]:+.3f}",
            "Beats hist. mean": "--" if model == "historical_mean" else f"{wins[model]}/{len(per_ticker)}",
        })
    write_table(pd.DataFrame(rows), out, "table1_forecast_accuracy",
                "Holdout forecast accuracy (2024-2025 test split; 5,511 matched forecasts per model). "
                "Transformer rows average three seeds. Directional accuracy uses three sign classes, so the "
                "zero forecast is correct only on zero returns. Spearman is the mean per asset-year rank "
                "correlation (undefined for constant forecasts). Last column: assets (of 11) with lower MAE "
                "than the historical mean.", written, bold={(0, "MAE (bps)")})


def table_paired(intervals, out, written):
    pairs = [
        ("returns_transformer", "historical_mean"), ("returns_transformer", "zero_return"),
        ("pca_transformer", "historical_mean"), ("pca_transformer", "zero_return"),
        ("patch_transformer", "historical_mean"), ("pca_transformer", "chronos_bolt_small"),
    ]
    rows = []
    for subject, reference in pairs:
        diff, low, high = interval(intervals, subject, reference)
        rows.append({"Model": NAMES[subject], "Reference": NAMES[reference], "MAE diff. (bps)": f"{diff:+.3f}",
                     "95% CI": ci_text(low, high), "Significant": significant(low, high)})
    write_table(pd.DataFrame(rows), out, "table2_paired_comparisons",
                "Paired MAE differences (model minus reference; negative favours the model) with 95% "
                "moving-block bootstrap intervals (20-session blocks resampled jointly across assets, "
                "5,000 draws).", written, align="llrrr")


def table_comparisons(intervals, out, written):
    """Report table: simple-baseline, input-ablation and foundation-model comparisons in one place."""
    groups = [
        ("Simple baselines", [("returns_transformer", "historical_mean"), ("returns_transformer", "zero_return"),
                              ("pca_transformer", "historical_mean"), ("patch_transformer", "historical_mean")]),
        ("Input ablation", [("pca_transformer", "patch_transformer"), ("returns_transformer", "patch_transformer"),
                            ("ridge_returns", "ridge"), ("hist_gradient_boosting_returns", "hist_gradient_boosting")]),
        ("Foundation model", [("pca_transformer", "chronos_bolt_small"),
                              ("returns_transformer", "chronos_bolt_small")]),
    ]
    rows, rules = [], set()
    for question, pairs in groups:
        if rows:
            rules.add(len(rows))
        for index, (subject, reference) in enumerate(pairs):
            diff, low, high = interval(intervals, subject, reference)
            rows.append({"Comparison": question if index == 0 else "", "Model": TABLE_NAMES[subject],
                         "Reference": TABLE_NAMES[reference], "MAE diff. (bps)": f"{diff:+.3f}",
                         "95% CI": ci_text(low, high), "Sig.": significant(low, high)})
    write_table(pd.DataFrame(rows), out, "table2b_comparisons_and_ablation",
                "Paired holdout MAE differences (model minus reference; negative favours the model) with 95% "
                "moving-block bootstrap intervals (20-session blocks resampled jointly across assets, 5,000 "
                "draws). TF = Transformer; ablation references are the all-feature model of the same family.",
                written, align="lllrrc", rules_before=rules)


def table_ablation(intervals, metrics, seeds, out, written):
    mae = metrics.set_index("model")["mae"] * BPS
    seed_sd = seeds.groupby("model")["mae"].std(ddof=1) * BPS
    families = [
        ("Transformer", [("All 7", "patch_transformer"), ("PCA (4)", "pca_transformer"),
                         ("Returns (3)", "returns_transformer")]),
        ("Ridge", [("All 7", "ridge"), ("Returns (3)", "ridge_returns")]),
        ("HGB", [("All 7", "hist_gradient_boosting"), ("Returns (3)", "hist_gradient_boosting_returns")]),
    ]
    rows, rules = [], set()
    for family, variants in families:
        if rows:
            rules.add(len(rows))
        base = variants[0][1]
        for inputs, model in variants:
            if model == base:
                diff = ci = sig = "--"
            else:
                d, low, high = interval(intervals, model, base)
                diff, ci, sig = f"{d:+.3f}", ci_text(low, high), significant(low, high)
            rows.append({"Model": family, "Inputs": inputs, "MAE (bps)": f"{mae[model]:.3f}",
                         "Diff. vs all 7": diff, "95% CI": ci, "Significant": sig,
                         "Seed s.d.": f"{seed_sd[model]:.3f}" if model in seed_sd else "--"})
    write_table(pd.DataFrame(rows), out, "table3a_input_ablation",
                "Input ablation on the holdout. Differences are against the all-feature model of the same "
                "family with paired block-bootstrap 95% intervals. Seed s.d. is the standard deviation of "
                "single-seed MAE across seeds 7, 17 and 27 (tabular models are deterministic).",
                written, align="llrrrrr", rules_before=rules)

    rows = []
    for model in TRANSFORMERS:
        runs = seeds.loc[seeds["model"].eq(model)].set_index("seed")["mae"] * BPS
        rows.append({"Model": NAMES[model], **{f"Seed {seed}": f"{value:.3f}" for seed, value in runs.items()},
                     "Seed mean": f"{runs.mean():.3f}", "Ensemble": f"{mae[model]:.3f}",
                     "Ensemble - mean": f"{mae[model] - runs.mean():+.3f}"})
    write_table(pd.DataFrame(rows), out, "table3b_seed_ensemble",
                "Seed ensembling: single-seed holdout MAE (bps) against the three-seed average forecast.",
                written)


def table_backtest(backtest_metrics, returns, out, written):
    gross = returns.groupby("model")["gross_return"].mean() * BPS
    order = ["returns_transformer", "pca_transformer", "patch_transformer", "hist_gradient_boosting",
             "chronos_bolt_small", "equal_weight_long_only", "cash"]
    rows = []
    for model in order:
        r = backtest_metrics.loc[model]
        rows.append({
            "Strategy": NAMES[model], "Gross (bps/day)": f"{gross[model]:+.2f}",
            "Ann. return (%)": f"{r['annualized_return'] * 100:.1f}",
            "Ann. vol. (%)": f"{r['annualized_volatility'] * 100:.1f}",
            "Sharpe": "--" if pd.isna(r["sharpe"]) else f"{r['sharpe']:.2f}",
            "Max DD (%)": f"{r['max_drawdown'] * 100:.1f}", "Cum. net (%)": f"{r['cumulative_net_return'] * 100:.1f}",
        })
    write_table(pd.DataFrame(rows), out, "table4_backtest",
                "Research backtest over 501 sessions (2024-2025): long top-3 / short bottom-3 of ten stocks, "
                "next-open entry and same-day close exit, 10 bps per side (20 bps per day at 200% turnover). "
                "Gross is the mean daily return before costs. Excludes borrow fees and slippage.", written)


def table_tuning(tuning, out, written):
    summary = pd.read_csv(tuning / "tuning_summary.csv")
    selection = pd.read_csv(tuning / "tuning_selection.csv").set_index("tag")
    baselines = json.loads((tuning / "validation_baselines.json").read_text())
    rows = []
    for tag, group in summary.groupby("tag"):
        by_model = group.set_index("model")
        first = group.iloc[0]
        rows.append({
            "Config": tag + (" *" if tag == baselines["selected_tag"] else ""),
            "LR": f"{first['learning_rate']:g}", "WD": f"{first['weight_decay']:g}",
            "Dropout": f"{first['dropout']:g}", "Dim x layers": f"{first['embedding_dim']} x {first['encoder_layers']}",
            "Full": f"{by_model.loc['patch_transformer', 'validation_mse'] * BPS:.4f}",
            "PCA": f"{by_model.loc['pca_transformer', 'validation_mse'] * BPS:.4f}",
            "Mean": f"{selection.loc[tag, 'mean_validation_mse'] * BPS:.4f}" if tag in selection.index else "--",
            "Best epoch": f"{by_model.loc['patch_transformer', 'best_epoch']}/{by_model.loc['pca_transformer', 'best_epoch']}",
        })
    rule = len(rows)
    for name, key in (("Zero return", "zero_return"), ("Historical mean", "historical_mean")):
        rows.append({"Config": name, "LR": "", "WD": "", "Dropout": "", "Dim x layers": "", "Full": "", "PCA": "",
                     "Mean": f"{baselines[key] * BPS:.4f}", "Best epoch": ""})
    write_table(pd.DataFrame(rows), out, "table5_tuning",
                "Validation-only tuning (seed 7, 2022-2023 split): validation MSE x1e-4 for the full-feature "
                "and PCA Transformers. * marks the configuration selected by the pre-specified rule (lowest "
                "mean across both variants). Feature-free references are shown below the rule.",
                written, rules_before={rule})


def table_setup(data, tuned, out, written):
    featured = make_features(pd.read_csv(data, parse_dates=["date"]))
    run = json.loads((tuned / "pca_transformer_7.json").read_text())
    windows = {"Train": run["train_samples"], "Validation": run["validation_samples"], "Test": run["test_samples"]}
    rows = []
    for (name, mask), purpose in zip(zip(windows, split_masks(featured)),
                                     ("Fit models and preprocessing", "Early stopping, tuning", "Final evaluation")):
        dates = featured.loc[mask, "date"]
        rows.append({"Split": name, "Signal dates": f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}",
                     "Purpose": purpose, "Tabular rows": f"{int(mask.sum()):,}", "Transformer windows": f"{windows[name]:,}"})
    write_table(pd.DataFrame(rows), out, "table6_splits",
                "Chronological splits. Labels whose target date crosses a boundary are dropped; Transformer "
                "training windows need 59 prior sessions.", written, align="lllrr")

    runs = {model: json.loads((tuned / f"{model}_7.json").read_text()) for model in TRANSFORMERS}
    best = {model: [json.loads((tuned / f"{model}_{seed}.json").read_text())["best_epoch"] for seed in (7, 17, 27)]
            for model in TRANSFORMERS}
    r = runs["pca_transformer"]
    rows = [
        ("Context / patch length", f"{r['context']} sessions / {r['patch']} sessions"),
        ("Embedding dim / layers / heads", f"{r['embedding_dim']} / {r['encoder_layers']} / {r['attention_heads']}"),
        ("Dropout", f"{r['dropout']:g}"),
        ("Optimizer", f"AdamW, lr {r['learning_rate']:g}, weight decay {r['weight_decay']:g}"),
        ("Batch size", str(r["batch_size"])),
        ("Epochs", f"max {r['max_epochs']}, early stopping patience 5 on validation MSE"),
        ("Gradient clipping", "global norm 1.0"),
        ("Loss", "MSE on returns scaled to percentage points"),
        ("Seeds", "7, 17, 27 (forecasts averaged)"),
        *[(f"Parameters ({NAMES[m]})", f"{runs[m]['parameters']:,}") for m in TRANSFORMERS],
        *[(f"Best epoch by seed ({NAMES[m]})", ", ".join(map(str, best[m]))) for m in TRANSFORMERS],
        ("Hardware / software", f"{r['device'].upper()}, PyTorch {r['torch']}"),
        ("Ridge", RIDGE_PARAMS),
        ("HGB", HGB_PARAMS),
    ]
    write_table(pd.DataFrame(rows, columns=["Setting", "Value"]), out, "table7_settings",
                "Experimental settings of the selected Transformer configuration and tabular baselines.",
                written, align="ll")


# ----------------------------------------------------------------------------- drawing helpers

def draw_training(ax, tuning):
    baselines = json.loads((tuning / "validation_baselines.json").read_text())
    selected = baselines["selected_tag"]
    tags = ["C0"] + ([selected] if selected != "C0" else [])
    handles = []
    for prefix, model, color in (("patch", "Full", BLUE), ("pca", "PCA", ORANGE)):
        for tag in tags:
            run = json.loads((tuning / f"{prefix}_{tag}.json").read_text())
            history = [h for h in run["history"] if h["epoch"] >= 1]
            dashed = tag == "C0" and selected != "C0"
            ax.plot([h["epoch"] for h in history], [h["validation_mse"] * BPS for h in history], color=color,
                    linestyle="--" if dashed else "-", linewidth=1.2 if dashed else 1.6)
            ax.plot(run["best_epoch"], run["validation_mse"] * BPS, "o", color=color, markersize=4,
                    markeredgecolor="white", markeredgewidth=0.8)
            rate = f"{run['learning_rate']:.0e}".replace("e-0", "e-")  # 0.0001 -> 1e-4
            handles.append(Line2D([], [], color=color, linestyle="--" if dashed else "-",
                                  label=f"{model} {tag}, lr {rate}"))
    # The two feature-free references differ by <0.001 here, so they share one label.
    for key, line in (("zero_return", (0, (4, 2))), ("historical_mean", ":")):
        ax.axhline(baselines[key] * BPS, color=INK2, linewidth=0.9, linestyle=line)
    top = max(baselines["zero_return"], baselines["historical_mean"]) * BPS
    ax.annotate("Zero return / hist. mean", (0.02, top), xycoords=("axes fraction", "data"), xytext=(0, 2),
                textcoords="offset points", va="bottom", fontsize="small", color=INK2)
    ax.set_xlabel("Epoch")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Validation MSE (x1e-4)")
    # Short labels keep the legend narrow enough for the empty top-right corner (late epochs, high MSE).
    ax.legend(handles=handles, loc="upper right", fontsize="x-small")


def draw_shrinkage(ax, preds, metrics):
    spread = preds.groupby("model")["prediction"].std() * BPS
    mae = metrics.set_index("model")["mae"] * BPS
    offsets = {  # (dx, dy) in points and horizontal alignment, chosen to keep labels apart
        "zero_return": (5, 3, "left"), "historical_mean": (5, -8, "left"), "returns_transformer": (5, -8, "left"),
        "hist_gradient_boosting_returns": (-5, -8, "right"), "ridge": (5, -8, "left"),
        "ridge_returns": (5, 3, "left"), "hist_gradient_boosting": (5, 3, "left"),
        "patch_transformer": (-5, 3, "right"), "pca_transformer": (-5, 3, "right"),
    }
    for label, models, color in (("Transformers", TRANSFORMERS, BLUE), ("Tabular", TABULAR, ORANGE),
                                 ("Feature-free", REFERENCES, AQUA)):
        ax.scatter([spread[m] for m in models], [mae[m] for m in models], s=28, color=color,
                   edgecolor="white", linewidth=0.8, label=label, zorder=3)
        for m in models:
            dx, dy, ha = offsets[m]
            ax.annotate(SHORT[m], (spread[m], mae[m]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, fontsize="small", color=INK)
    handles, labels = ax.get_legend_handles_labels()
    chronos = "chronos_bolt_small"
    if chronos in mae:
        # A legend entry rather than free text, so the off-scale note cannot collide with point labels.
        handles.append(Line2D([], [], linestyle="none", marker=">", color=INK2, markersize=4))
        labels.append(f"Chronos-Bolt (off-scale):\nsd {spread[chronos]:.1f}, MAE {mae[chronos]:.2f}")
    ax.set_xlabel("Std. dev. of forecasts (bps)")
    ax.set_ylabel("Holdout MAE (bps)")
    ax.margins(x=0.12, y=0.2)
    ax.legend(handles, labels, loc="upper left", fontsize="x-small")


def draw_wealth(ax, returns):
    ax.axhline(1.0, color=AXIS, linewidth=0.8)
    for model, color in (("returns_transformer", BLUE), ("pca_transformer", ORANGE),
                         ("hist_gradient_boosting", AQUA), ("chronos_bolt_small", YELLOW)):
        series = returns.loc[returns["model"].eq(model)].sort_values("target_date")
        ax.plot(series["target_date"], (1 + series["net_return"]).cumprod(), color=color, label=NAMES[model])
    reference = returns.loc[returns["model"].eq("equal_weight_long_only")].sort_values("target_date")
    ax.plot(reference["target_date"], (1 + reference["net_return"]).cumprod(), color=INK2, linewidth=1.0,
            linestyle="--", label=NAMES["equal_weight_long_only"])
    ax.annotate("Cash", (reference["target_date"].iloc[0], 1.0), xytext=(2, 3), textcoords="offset points",
                fontsize="small", color=INK2)
    ax.set_ylabel("Net wealth (start = 1)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))


def draw_importance(ax, importance, model):
    data = importance.loc[importance["model"].eq(model)].sort_values("mae_increase_bps")
    ax.barh(data["feature"], data["mae_increase_bps"], xerr=data["std_bps"], color=BLUE, height=0.6,
            error_kw={"ecolor": INK2, "elinewidth": 0.7, "capsize": 1.5})
    ax.axvline(0, color=AXIS, linewidth=0.8)
    ax.set_title(NAMES[model], color=INK, loc="left")
    ax.grid(axis="y", visible=False)


def heatmap_data(by_asset):
    models = ["returns_transformer", "pca_transformer"]
    table = by_asset.pivot_table(index=["ticker", "year"], columns="model", values="mae")
    diffs = {m: ((table[m] - table["historical_mean"]) * BPS).unstack("year") for m in models}
    limit = max(np.nanmax(np.abs(d.to_numpy())) for d in diffs.values())
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = LinearSegmentedColormap.from_list("blue_gray_red", [BLUE, NEUTRAL, RED])
    return models, diffs, limit, norm, cmap


def annotate_cells(ax, values, limit):
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize="x-small",
                color="white" if abs(value) > 0.6 * limit else INK)


def clear_frame(ax):
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


# ----------------------------------------------------------------------------- column-width figures

def figure_training(tuning, out, written):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    draw_training(ax, tuning)
    save(fig, out, "figure1_training_curves", written)


def figure_shrinkage(preds, metrics, out, written):
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    draw_shrinkage(ax, preds, metrics)
    save(fig, out, "figure2_forecast_spread_vs_mae", written)


def figure_heatmap(by_asset, out, written):
    models, diffs, limit, norm, cmap = heatmap_data(by_asset)
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 3.3), sharey=True)
    for ax, model in zip(axes, models):
        data = diffs[model]
        image = ax.imshow(data.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
        ax.set_xticks(range(data.shape[1]), data.columns.astype(str))
        ax.set_yticks(range(data.shape[0]), data.index)
        ax.set_title(NAMES[model], color=INK)
        clear_frame(ax)
        annotate_cells(ax, data.to_numpy(), limit)
    bar = fig.colorbar(image, ax=axes, orientation="horizontal", fraction=0.05, pad=0.08)
    bar.set_label("MAE minus historical-mean MAE (bps)\nblue = model better, red = worse")
    bar.outline.set_visible(False)
    save(fig, out, "figure3_asset_year_heatmap", written)


def figure_cumulative(returns, out, written):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    draw_wealth(ax, returns)
    # Below the axes: the declining lines fill the plot diagonal, leaving no free corner for a legend.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize="x-small")
    save(fig, out, "figure4_backtest_wealth", written)


def figure_importance(importance_path, out, written):
    importance = pd.read_csv(importance_path)
    # Stacked panels: side by side at column width, feature names run into the neighbouring bars.
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True)
    for ax, model in zip(axes, ("ridge", "hist_gradient_boosting")):
        draw_importance(ax, importance, model)
    axes[-1].set_xlabel("Validation MAE increase when shuffled (bps)")
    fig.tight_layout(h_pad=1.0)
    save(fig, out, "figure5_feature_importance", written)


def figure_ensemble(seeds, metrics, out, written):
    mae = metrics.set_index("model")["mae"] * BPS
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    for row, model in enumerate(TRANSFORMERS):
        runs = seeds.loc[seeds["model"].eq(model), "mae"] * BPS
        ax.scatter(runs, [row] * len(runs), s=22, facecolor="white", edgecolor=INK2, linewidth=0.9, zorder=3,
                   label="Single seed" if row == 0 else None)
        ax.scatter([mae[model]], [row], s=34, color=BLUE, edgecolor="white", linewidth=0.8, zorder=4,
                   label="3-seed ensemble" if row == 0 else None)
    # The two reference lines sit close together: label the lower one on its left, the higher on its right.
    low, high = sorted(("historical_mean", "zero_return"), key=lambda key: mae[key])
    for key, line, dx, ha in ((low, ":", -2, "right"), (high, (0, (4, 2)), 2, "left")):
        ax.axvline(mae[key], color=INK2, linewidth=0.9, linestyle=line)
        ax.annotate(SHORT[key], (mae[key], 1), xycoords=("data", "axes fraction"), xytext=(dx, 2),
                    textcoords="offset points", ha=ha, va="bottom", fontsize="small", color=INK2)
    ax.set_yticks(range(len(TRANSFORMERS)), [NAMES[m] for m in TRANSFORMERS])
    ax.set_ylim(-0.6, len(TRANSFORMERS) - 0.4)
    ax.set_xlabel("Holdout MAE (bps)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", fontsize="small")
    save(fig, out, "figure6_seed_ensemble", written)


# ----------------------------------------------------------------------------- full-width figures

def wide_training_and_dispersion(tuning, preds, metrics, out, written):
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDE, 2.9), layout="constrained")
    draw_training(left, tuning)
    left.set_title("(a) Validation MSE during tuning", loc="left", color=INK)
    draw_shrinkage(right, preds, metrics)
    right.set_title("(b) Forecast dispersion vs. holdout MAE", loc="left", color=INK)
    save(fig, out, "wide1_training_and_dispersion", written)


def wide_heatmap(by_asset, out, written):
    """Tickers across, years down: at full width this keeps cells close to square."""
    models, diffs, limit, norm, cmap = heatmap_data(by_asset)
    fig, axes = plt.subplots(2, 1, figsize=(WIDE, 2.6), sharex=True, layout="constrained")
    for ax, model in zip(axes, models):
        data = diffs[model].T  # years x tickers
        image = ax.imshow(data.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
        ax.set_yticks(range(data.shape[0]), data.index.astype(str))
        ax.set_xticks(range(data.shape[1]), data.columns)
        ax.set_title(NAMES[model], loc="left", color=INK)
        clear_frame(ax)
        annotate_cells(ax, data.to_numpy(), limit)
    bar = fig.colorbar(image, ax=axes, orientation="vertical", fraction=0.03, pad=0.02)
    bar.set_label("MAE minus hist.-mean MAE (bps)\nblue = model better")
    bar.outline.set_visible(False)
    save(fig, out, "wide2_asset_year_heatmap", written)


def wide_wealth(returns, out, written):
    fig, ax = plt.subplots(figsize=(WIDE, 2.5), layout="constrained")
    draw_wealth(ax, returns)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize="small")
    save(fig, out, "wide3_backtest_wealth", written)


def wide_importance(importance_path, out, written):
    importance = pd.read_csv(importance_path)
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.4), sharex=True, layout="constrained")
    for ax, model in zip(axes, ("ridge", "hist_gradient_boosting")):
        draw_importance(ax, importance, model)
    fig.supxlabel("Validation MAE increase when the feature is shuffled (bps)",
                  fontsize=plt.rcParams["axes.labelsize"], color=INK2)
    save(fig, out, "wide4_feature_importance", written)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("financial_transformer/results"))
    parser.add_argument("--data", type=Path, default=Path("financial_transformer/data/ohlcv.csv"))
    parser.add_argument("--output", type=Path, default=None, help="Default: <results>/report")
    args = parser.parse_args()
    tuned, tuning = args.results / "matched_tuned", args.results / "tuning"
    out = args.output or args.results / "report"
    out.mkdir(parents=True, exist_ok=True)

    preds = pd.read_csv(tuned / "matched_predictions.csv", parse_dates=["date"])
    metrics = pd.read_csv(tuned / "forecast_metrics.csv")
    by_asset = pd.read_csv(tuned / "forecast_by_asset_year.csv")
    seeds = pd.read_csv(tuned / "seed_metrics.csv")
    backtest_metrics = pd.read_csv(tuned / "backtest_metrics.csv", index_col="model")
    returns = pd.read_csv(tuned / "backtest_returns.csv", parse_dates=["date", "target_date"])
    importance = args.results / "analysis" / "feature_importance.csv"
    # Same block bootstrap (seed 7) as evaluate_matched.py, for every pair the tables need.
    intervals = paired_mae_intervals(preds, TRANSFORMERS + ["ridge_returns", "hist_gradient_boosting_returns"])
    intervals.to_csv(out / "paired_mae_intervals_all.csv", index=False)

    written: list[Path] = [out / "paired_mae_intervals_all.csv"]
    table_main(preds, metrics, by_asset, out, written)
    table_paired(intervals, out, written)
    table_comparisons(intervals, out, written)
    table_ablation(intervals, metrics, seeds, out, written)
    table_backtest(backtest_metrics, returns, out, written)
    table_tuning(tuning, out, written)
    table_setup(args.data, tuned, out, written)

    style(8)  # column-width figures
    figure_training(tuning, out, written)
    figure_shrinkage(preds, metrics, out, written)
    figure_heatmap(by_asset, out, written)
    figure_cumulative(returns, out, written)
    figure_importance(importance, out, written)
    figure_ensemble(seeds, metrics, out, written)

    style(9)  # full-width figures, read at 11 pt body text
    wide_training_and_dispersion(tuning, preds, metrics, out, written)
    wide_heatmap(by_asset, out, written)
    wide_wealth(returns, out, written)
    wide_importance(importance, out, written)

    print(f"Wrote {len(written)} files to {out}:")
    for path in written:
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
