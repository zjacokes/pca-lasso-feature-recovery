#!/usr/bin/env python3
"""Dataset check: does the headline result depend on one lucky dataset?

The other experiments repeat the train/test split but use a single simulated
dataset. This one generates several new datasets and repeats the whole
comparison on each, then counts how often PCA → LASSO comes out ahead.

Example
-------
::

    python experiments/run_dataset_check.py               # 10 datasets, about 6 minutes
    python experiments/run_dataset_check.py --datasets 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.run_ablation import run_scenario
from src.evaluation import stability_index, summarize_by_method
from src.io import load_config, make_run_dir
from synthetic.scenarios import SCENARIO_REGISTRY

OURS = "PCA-then-LASSO"
OTHERS = ["LASSO-only", "LASSO-then-PCA"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenario", default="baseline", choices=sorted(SCENARIO_REGISTRY))
    p.add_argument("--datasets", type=int, default=10, help="Number of datasets (seeds 1 to N)")
    args = p.parse_args()

    ev = load_config()["evaluation"]
    rows = []
    for seed in range(1, args.datasets + 1):
        results, _ = run_scenario(args.scenario, ev["n_repeats"], ev["test_size"], False, seed)
        n_total = SCENARIO_REGISTRY[args.scenario](random_state=seed)[0].shape[1]
        for _, r in summarize_by_method(results).iterrows():
            rows.append({
                "dataset": seed,
                "method": r["method"],
                "auroc": r["test_auroc_mean"],
                "n_features": r["n_features_mean"],
                "precision": r["recovery_precision_mean"],
                "recall": r["recovery_recall_mean"],
                "stability": float("nan") if r["method"] == "Traditional PCA"
                else stability_index(results, r["method"], n_total),
            })
        print(f"[INFO] Dataset {seed} of {args.datasets} done", flush=True)

    df = pd.DataFrame(rows)
    out_dir = make_run_dir(f"dataset_check_{args.scenario}")
    df.to_csv(out_dir / "per_dataset.csv", index=False)

    print(f"\nAverage over {args.datasets} datasets")
    print(df.groupby("method").mean(numeric_only=True).drop(columns="dataset").round(2).to_string(na_rep="—"))

    wide = df.pivot(index="dataset", columns="method")
    for other in OTHERS:
        print(f"\n{OURS} compared with {other}")
        for metric in ("stability", "precision", "recall", "auroc"):
            wins = int((wide[metric][OURS] > wide[metric][other]).sum())
            print(f"  higher {metric:<10s} in {wins} of {args.datasets} datasets")
        ratio = wide["n_features"][other] / wide["n_features"][OURS]
        print(f"  {other} selected {ratio.median():.1f} times as many features "
              f"(median; range {ratio.min():.1f} to {ratio.max():.1f})")
    print(f"\n[INFO] Wrote: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
