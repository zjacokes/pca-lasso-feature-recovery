#!/usr/bin/env python3
"""Ablation experiment: how does PCA → LASSO compare across multiple scenarios?

Runs all four pipelines on every scenario in the registry and produces a
combined summary table that lets you see at a glance where each method's
strengths lie. Saves per-split CSVs for each scenario plus a single combined
summary CSV.

Use this to answer questions like:

- Does PCA → LASSO's parsimony advantage hold under label noise?
- Where does Traditional PCA's accuracy advantage break down?
- On which scenarios is LASSO-only's churn worst?

CLI flags
---------
``--tune``        Enable grid search (slower).
``--repeats``     Override the number of CV repeats from the config.
``--scenarios``   Comma-separated list of scenarios to run (default: all).
``--config``      Path to an alternative YAML config.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow direct execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.model_selection import train_test_split

from src.evaluation import attach_recovery_metrics, compute_feature_stability, summarize_by_method
from src.io import load_config, make_run_dir, save_config_snapshot, save_results_csv
from src.pipelines import PIPELINE_REGISTRY
from synthetic.scenarios import SCENARIO_REGISTRY


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tune", action="store_true", help="Enable grid search (slower)")
    p.add_argument("--repeats", type=int, default=None, help="Override CV repeats from config")
    p.add_argument(
        "--scenarios", default=None,
        help="Comma-separated scenarios to run (default: all)",
    )
    p.add_argument("--config", type=Path, default=None, help="Path to YAML config")
    return p.parse_args()


def run_scenario(scenario_name: str, n_repeats: int, test_size: float, tune: bool, seed: int):
    """Run all four pipelines on one scenario, return (results, metadata)."""
    scenario_fn = SCENARIO_REGISTRY[scenario_name]
    X, y, meta = scenario_fn(random_state=seed)
    results = []
    for rep in range(n_repeats):
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=test_size, random_state=rep, stratify=y
        )
        for method_name, fn in PIPELINE_REGISTRY.items():
            r = fn(Xtr, ytr, Xte, yte, meta.modality_cols, random_state=rep, tune=tune)
            r["repeat"] = rep
            r["scenario"] = scenario_name
            results.append(r)
    attach_recovery_metrics(results, meta.true_informative, meta.true_redundant)
    return results, meta


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    if args.repeats is not None:
        config["evaluation"]["n_repeats"] = args.repeats
    if args.tune:
        config["tuning"]["enabled"] = True

    n_repeats = config["evaluation"]["n_repeats"]
    test_size = config["evaluation"]["test_size"]
    tune = config["tuning"]["enabled"]
    seed = config["synthetic"]["random_state"]

    if args.scenarios:
        scenario_names = [s.strip() for s in args.scenarios.split(",")]
        for s in scenario_names:
            if s not in SCENARIO_REGISTRY:
                print(f"[ERROR] Unknown scenario: {s}")
                return 2
    else:
        scenario_names = list(SCENARIO_REGISTRY.keys())

    out_dir = make_run_dir("ablation" + ("_tuned" if tune else ""))
    save_config_snapshot(config, out_dir / "config.yaml")

    print(f"[INFO] Scenarios:   {', '.join(scenario_names)}")
    print(f"[INFO] Repeats:     {n_repeats}")
    print(f"[INFO] Tuning:      {'on (grid search)' if tune else 'off (fast defaults)'}")
    print(f"[INFO] Output dir:  {out_dir}")

    all_summaries = []
    grand_total_time = time.time()

    for scenario_name in scenario_names:
        t0 = time.time()
        results, meta = run_scenario(scenario_name, n_repeats, test_size, tune, seed)
        elapsed = time.time() - t0

        # Per-scenario raw and summary
        save_results_csv(results, out_dir / f"per_split_{scenario_name}.csv")
        summary = summarize_by_method(results)
        summary["scenario"] = scenario_name

        # Add stability column to the summary
        unique_counts = []
        for method in summary["method"]:
            if method == "Traditional PCA":
                unique_counts.append(None)
            else:
                stab = compute_feature_stability(results, method)
                unique_counts.append(len(stab))
        summary["unique_features_total"] = unique_counts

        all_summaries.append(summary)

        print(f"\n--- {scenario_name} ({elapsed:.1f}s) ---")
        for _, row in summary.iterrows():
            auc = f"{row['test_auroc_mean']:.3f}±{row['test_auroc_std']:.3f}"
            f1 = f"{row['recovery_f1_mean']:.3f}±{row['recovery_f1_std']:.3f}" if pd.notna(row.get('recovery_f1_mean')) else "—"
            n = f"{row['n_features_mean']:.1f}" if pd.notna(row.get('n_features_mean')) else "—"
            uniq_val = row.get('unique_features_total')
            uniq = f"{int(uniq_val)}" if uniq_val is not None and pd.notna(uniq_val) else "—"
            print(f"  {row['method']:<18s}  AUROC={auc}  RecF1={f1}  n={n}  unique={uniq}")

    # Combined summary across all scenarios
    combined = pd.concat(all_summaries, ignore_index=True)
    combined.to_csv(out_dir / "combined_summary.csv", index=False)

    grand_elapsed = time.time() - grand_total_time
    print(f"\n[INFO] Total run time: {grand_elapsed:.1f}s")
    print(f"[INFO] Wrote: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
