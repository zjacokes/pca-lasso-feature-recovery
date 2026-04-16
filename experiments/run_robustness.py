#!/usr/bin/env python3
"""Robustness experiment: do results hold under non-Gaussian feature distributions?

Runs all four pipelines on the baseline scenario with each of four noise
distributions (Gaussian, log-normal, heavy-tail Student-t, zero-inflated)
and produces a combined summary table. The Gaussian condition serves as the
reference point.

The hypothesis being tested: methods that depend on PCA's variance-direction
assumption may degrade when features are non-Gaussian (e.g. heavy-tailed
features inflate the leading components without carrying signal). A robust
method should maintain similar performance across all four distributions.

CLI flags
---------
``--repeats``     Override the number of CV repeats from the config.
``--tune``        Enable grid search (slower).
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
from synthetic.generator import ModalitySpec
from synthetic.non_gaussian import NOISE_SAMPLERS, make_generator

# Default modality structure used for the robustness sweep — same as the
# baseline scenario in synthetic/scenarios.py.
_DEFAULT_MODALITIES = [
    ModalitySpec("gene", n_features=31, n_informative=3, n_redundant=5),
    ModalitySpec("cv", n_features=214, n_informative=7, n_redundant=20),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tune", action="store_true", help="Enable grid search (slower)")
    p.add_argument("--repeats", type=int, default=None, help="Override CV repeats from config")
    p.add_argument("--config", type=Path, default=None, help="Path to YAML config")
    return p.parse_args()


def run_distribution(distribution: str, n_repeats: int, test_size: float, tune: bool, seed: int):
    """Generate baseline data with the given noise distribution and run all pipelines."""
    gen = make_generator(distribution=distribution, random_state=seed)
    X, y, meta = gen.generate(
        n_samples=400,
        modalities=_DEFAULT_MODALITIES,
        class_sep=1.0,
        flip_y=0.1,
        class_imbalance=0.5,
    )
    results = []
    for rep in range(n_repeats):
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=test_size, random_state=rep, stratify=y
        )
        for method_name, fn in PIPELINE_REGISTRY.items():
            r = fn(Xtr, ytr, Xte, yte, meta.modality_cols, random_state=rep, tune=tune)
            r["repeat"] = rep
            r["distribution"] = distribution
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

    distributions = list(NOISE_SAMPLERS.keys())  # gaussian, lognormal, heavy_tail, zero_inflated

    out_dir = make_run_dir("robustness" + ("_tuned" if tune else ""))
    save_config_snapshot(config, out_dir / "config.yaml")

    print(f"[INFO] Distributions: {', '.join(distributions)}")
    print(f"[INFO] Repeats:       {n_repeats}")
    print(f"[INFO] Tuning:        {'on (grid search)' if tune else 'off (fast defaults)'}")
    print(f"[INFO] Output dir:    {out_dir}")

    all_summaries = []
    grand_total_time = time.time()

    for distribution in distributions:
        t0 = time.time()
        results, meta = run_distribution(distribution, n_repeats, test_size, tune, seed)
        elapsed = time.time() - t0

        save_results_csv(results, out_dir / f"per_split_{distribution}.csv")
        summary = summarize_by_method(results)
        summary["distribution"] = distribution

        unique_counts = []
        for method in summary["method"]:
            if method == "Traditional PCA":
                unique_counts.append(None)
            else:
                stab = compute_feature_stability(results, method)
                unique_counts.append(len(stab))
        summary["unique_features_total"] = unique_counts

        all_summaries.append(summary)

        print(f"\n--- {distribution} ({elapsed:.1f}s) ---")
        for _, row in summary.iterrows():
            auc = f"{row['test_auroc_mean']:.3f}±{row['test_auroc_std']:.3f}"
            f1 = f"{row['recovery_f1_mean']:.3f}±{row['recovery_f1_std']:.3f}" if pd.notna(row.get('recovery_f1_mean')) else "—"
            n = f"{row['n_features_mean']:.1f}" if pd.notna(row.get('n_features_mean')) else "—"
            print(f"  {row['method']:<18s}  AUROC={auc}  RecF1={f1}  n={n}")

    combined = pd.concat(all_summaries, ignore_index=True)
    combined.to_csv(out_dir / "combined_summary.csv", index=False)

    grand_elapsed = time.time() - grand_total_time
    print(f"\n[INFO] Total run time: {grand_elapsed:.1f}s")
    print(f"[INFO] Wrote: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
