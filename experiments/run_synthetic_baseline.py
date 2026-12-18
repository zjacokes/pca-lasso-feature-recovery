#!/usr/bin/env python3
"""Baseline experiment: all four pipelines on the default synthetic scenario.

This is the flagship entry point for the repository. Run it with no
arguments and it will:

1. Load ``configs/default.yaml``.
2. Generate the baseline synthetic scenario (balanced, two modalities).
3. Run all four pipelines for ``n_repeats`` stratified train/test splits.
4. Compute classification metrics, feature recovery metrics, and feature
   stability across the repeats.
5. Save per-split results, a method-level summary, and a feature stability
   table to a timestamped subdirectory under ``results/``.
6. Print a headline summary table to stdout.

CLI flags
---------
``--tune``     Enable grid search over PCA criterion and classifier
               hyperparameters. Slower (~5×) but more rigorous.
``--scenario`` Override the scenario. Choices: ``baseline``,
               ``small_modality_signal``, ``low_snr``, ``class_imbalance``,
               ``label_noise``. Default: ``baseline``.
``--repeats``  Override the number of CV repeats from the config.
``--config``   Path to an alternative YAML config.

Example
-------
::

    python experiments/run_synthetic_baseline.py
    python experiments/run_synthetic_baseline.py --scenario small_modality_signal
    python experiments/run_synthetic_baseline.py --tune --repeats 10
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running this script directly without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # No display in headless environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.evaluation import (
    attach_recovery_metrics,
    compute_feature_stability,
    stability_index,
    summarize_by_method,
)
from src.io import (
    load_config,
    make_run_dir,
    save_config_snapshot,
    save_figure,
    save_results_csv,
)
from src.pipelines import PIPELINE_REGISTRY
from synthetic.scenarios import SCENARIO_REGISTRY


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--scenario", default="baseline",
        choices=sorted(SCENARIO_REGISTRY.keys()),
        help="Synthetic scenario to run (default: baseline)",
    )
    p.add_argument(
        "--tune", action="store_true",
        help="Enable grid search over PCA criterion and classifier hyperparameters (slower)",
    )
    p.add_argument(
        "--repeats", type=int, default=None,
        help="Number of CV repeats; overrides the config value",
    )
    p.add_argument(
        "--config", type=Path, default=None,
        help="Path to YAML config; defaults to configs/default.yaml",
    )
    return p.parse_args()


def run_all_methods(
    X: pd.DataFrame,
    y: np.ndarray,
    modality_cols: dict,
    n_repeats: int,
    test_size: float,
    tune: bool,
) -> list[dict]:
    """Run every pipeline in the registry across ``n_repeats`` stratified splits."""
    results: list[dict] = []
    for rep in range(n_repeats):
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=test_size, random_state=rep, stratify=y
        )
        for method_name, fn in PIPELINE_REGISTRY.items():
            r = fn(Xtr, ytr, Xte, yte, modality_cols, random_state=rep, tune=tune)
            r["repeat"] = rep
            results.append(r)
    return results


def make_boxplot(
    summary_results: list[dict],
    out_path: Path,
    dpi: int,
) -> None:
    """Two-panel boxplot: AUROC on the left, recovery F1 on the right."""
    df = pd.DataFrame(summary_results)
    methods = list(PIPELINE_REGISTRY.keys())  # preserves order

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # AUROC
    auroc_data = [df[df["method"] == m]["test_auroc"].values for m in methods]
    axes[0].boxplot(auroc_data)
    axes[0].set_xticks(range(1, len(methods) + 1), methods)
    axes[0].set_ylabel("Test AUROC")
    axes[0].set_title("Classification performance")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=0.3)

    # Recovery F1 (excludes Traditional PCA — no feature-level recovery)
    methods_with_recovery = [m for m in methods if m != "Traditional PCA"]
    recovery_data = [
        df[df["method"] == m]["recovery_f1"].dropna().values
        for m in methods_with_recovery
    ]
    axes[1].boxplot(recovery_data)
    axes[1].set_xticks(range(1, len(methods_with_recovery) + 1), methods_with_recovery)
    axes[1].set_ylabel("Feature recovery F1")
    axes[1].set_title("Feature recovery vs. ground truth")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def print_headline_table(
    summary: pd.DataFrame, results: list[dict], n_repeats: int, n_total_features: int
) -> None:
    """Pretty-print accuracy, recovery, and stability for each method."""
    def cell(row, col, with_sd=True, digits=2):
        if pd.isna(row.get(f"{col}_mean")):
            return "—"
        text = f"{row[f'{col}_mean']:.{digits}f}"
        return f"{text} ± {row[f'{col}_std']:.{digits}f}" if with_sd else text

    print()
    print("=" * 104)
    print(f"{'Method':<18s} {'AUROC':>14s} {'Features/split':>15s} {'Precision':>14s} "
          f"{'Recall':>14s} {'Stability':>10s} {'Unique total':>13s}")
    print("-" * 104)

    summary = summary.set_index("method").reindex(list(PIPELINE_REGISTRY)).reset_index()
    for _, row in summary.iterrows():
        method = row["method"]
        if method == "Traditional PCA":
            stability = unique = "—"
        else:
            stability = f"{stability_index(results, method, n_total_features):.2f}"
            unique = str(len(compute_feature_stability(results, method)))
        print(f"{method:<18s} {cell(row, 'test_auroc'):>14s} "
              f"{cell(row, 'n_features', with_sd=False, digits=0):>15s} "
              f"{cell(row, 'recovery_precision'):>14s} {cell(row, 'recovery_recall'):>14s} "
              f"{stability:>10s} {unique:>13s}")
    print("=" * 104)
    print(f"({n_repeats} stratified train/test splits per method, {n_total_features} features)")


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    # Apply overrides
    if args.repeats is not None:
        config["evaluation"]["n_repeats"] = args.repeats
    if args.tune:
        config["tuning"]["enabled"] = True

    n_repeats = config["evaluation"]["n_repeats"]
    test_size = config["evaluation"]["test_size"]
    tune = config["tuning"]["enabled"]
    dpi = config["output"]["plot_dpi"]

    # Output directory
    run_name = f"baseline_{args.scenario}" + ("_tuned" if tune else "")
    out_dir = make_run_dir(run_name)
    save_config_snapshot(config, out_dir / "config.yaml")

    print(f"[INFO] Scenario:    {args.scenario}")
    print(f"[INFO] Repeats:     {n_repeats}")
    print(f"[INFO] Tuning:      {'on (grid search)' if tune else 'off (fast defaults)'}")
    print(f"[INFO] Output dir:  {out_dir}")

    # Generate data
    scenario_fn = SCENARIO_REGISTRY[args.scenario]
    X, y, meta = scenario_fn(random_state=config["synthetic"]["random_state"])
    print(
        f"[INFO] Data:        {X.shape[0]} samples × {X.shape[1]} features "
        f"({len(meta.modality_cols)} modalities, {len(meta.true_informative)} "
        f"informative + {len(meta.true_redundant)} redundant)"
    )

    # Run experiments
    t0 = time.time()
    results = run_all_methods(X, y, meta.modality_cols, n_repeats, test_size, tune)
    elapsed = time.time() - t0
    print(f"[INFO] Run time:    {elapsed:.1f}s")

    # Attach recovery metrics now that we know ground truth
    attach_recovery_metrics(results, meta.true_informative, meta.true_redundant)

    # Save raw per-split results
    save_results_csv(results, out_dir / "per_split_results.csv")

    # Build and save the per-method summary
    summary = summarize_by_method(results)
    summary.to_csv(out_dir / "summary.csv", index=False)

    # Save feature stability tables
    for method in PIPELINE_REGISTRY:
        if method == "Traditional PCA":
            continue
        stab = compute_feature_stability(results, method)
        if len(stab) == 0:
            continue
        # Mark whether each feature is truly informative/redundant
        true_inf = set(meta.true_informative)
        true_red = set(meta.true_redundant)
        stab["is_informative"] = stab["feature"].isin(true_inf)
        stab["is_redundant"] = stab["feature"].isin(true_red)
        slug = method.replace(" ", "_").replace("/", "_").lower()
        stab.to_csv(out_dir / f"stability_{slug}.csv", index=False)

    # Make the headline plot
    if config["output"]["save_plots"]:
        make_boxplot(results, out_dir / "comparison_boxplot.png", dpi=dpi)

    # Print headline summary to stdout
    print_headline_table(summary, results, n_repeats, X.shape[1])
    print(f"\n[INFO] Wrote: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
