"""Evaluation metrics and multi-run aggregation.

Three sections in this file:

1. **Feature recovery metrics** — precision/recall/F1 of selected features
   against the ground truth known from the synthetic generator.
2. **Single-split classification metrics wrapper** — thin convenience
   over sklearn metrics, used by the pipelines themselves.
3. **Multi-run aggregation** — given a list of result dicts from repeated
   train/test splits, produce summary statistics and a feature stability
   table (how many repeats each feature was selected in).

This stays in one file deliberately. If any section grows past ~100 lines,
split it off then; do not split it pre-emptively.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Feature recovery metrics
# ---------------------------------------------------------------------------

def compute_feature_recovery(
    selected_features: Sequence[str],
    true_informative: Sequence[str],
    true_redundant: Sequence[str],
) -> Dict[str, float]:
    """Precision, recall, and F1 of feature selection against ground truth.

    Both ``true_informative`` and ``true_redundant`` count as true positives,
    on the view that recovering a redundant (correlated) feature is still a
    valid partial hit — it signals that the method found *something* in the
    relevant correlation structure. A method that only picks up redundant
    features without any informative ones is scored separately via
    ``recall_informative``.

    Parameters
    ----------
    selected_features : sequence of str
        Feature names returned by a pipeline.
    true_informative : sequence of str
        Ground-truth informative features from the synthetic generator.
    true_redundant : sequence of str
        Ground-truth redundant features.

    Returns
    -------
    dict with keys:
        precision, recall, f1, recall_informative,
        n_selected, n_true_positives
    """
    selected_set = set(selected_features)
    true_informative_set = set(true_informative)
    true_redundant_set = set(true_redundant)
    true_positive_set = true_informative_set | true_redundant_set

    tp = len(selected_set & true_positive_set)
    fp = len(selected_set - true_positive_set)
    fn = len(true_positive_set - selected_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    recall_informative = (
        len(selected_set & true_informative_set) / len(true_informative_set)
        if true_informative_set
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "recall_informative": recall_informative,
        "n_selected": len(selected_set),
        "n_true_positives": len(true_positive_set),
    }


# ---------------------------------------------------------------------------
# Multi-run aggregation
# ---------------------------------------------------------------------------

def summarize_by_method(results: List[dict]) -> pd.DataFrame:
    """Aggregate per-split results into a per-method summary table.

    ``results`` is a flat list of dicts — one per (method, repeat) — each
    containing the keys emitted by ``src.pipelines``. Recovery metrics, if
    present under ``recovery_*`` keys, are included in the summary.
    """
    df = pd.DataFrame(results)

    # Build an aggregation spec from whichever numeric metric columns exist.
    # This handles both "pipeline-only" results (no recovery metrics) and
    # "experiment-script results" (recovery metrics joined in).
    metric_cols = [
        c for c in [
            "test_auroc", "test_f1", "cv_auroc", "cv_f1",
            "recovery_precision", "recovery_recall", "recovery_f1",
            "recovery_recall_informative", "n_features",
        ]
        if c in df.columns
    ]

    # n_features may contain None for Traditional PCA — coerce and drop.
    if "n_features" in metric_cols:
        df["n_features"] = pd.to_numeric(df["n_features"], errors="coerce")

    agg_spec = {c: ["mean", "std"] for c in metric_cols}
    summary = df.groupby("method").agg(agg_spec)

    # Flatten the MultiIndex column names: ("test_auroc", "mean") -> "test_auroc_mean"
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    return summary.reset_index()


def compute_feature_stability(
    results: List[dict],
    method: str,
) -> pd.DataFrame:
    """Count how many repeats each feature was selected in, for a given method.

    Returns a DataFrame with columns ``feature``, ``count``, ``frequency`` sorted
    by count descending. ``frequency`` is count divided by the number of repeats
    for this method, so 1.0 means "selected in every repeat".
    """
    method_results = [r for r in results if r.get("method") == method]
    if not method_results:
        return pd.DataFrame(columns=["feature", "count", "frequency"])

    counter: Counter[str] = Counter()
    for r in method_results:
        counter.update(r.get("selected_features", []))

    n_repeats = len(method_results)
    rows = [
        {"feature": feat, "count": cnt, "frequency": cnt / n_repeats}
        for feat, cnt in counter.most_common()
    ]
    return pd.DataFrame(rows)


def stability_index(
    results: List[dict],
    method: str,
    n_total_features: int,
) -> float:
    """How similar the selected feature sets are across repeats, from 0 to 1.

    Uses the estimator of Nogueira, Sechidis & Brown (2018, JMLR 18:174). 1 means
    the same features every time, and about 0 means no more overlap than random
    picks of the same size. Unlike a count of unique features, it does not reward
    a method simply for selecting fewer features.

    Returns NaN with fewer than two repeats, or if every repeat selected all
    features or none.
    """
    sets = [r.get("selected_features") or [] for r in results if r.get("method") == method]
    m, d = len(sets), n_total_features
    k_bar = float(np.mean([len(set(s)) for s in sets])) if sets else 0.0
    if m < 2 or k_bar == 0 or k_bar == d:
        return float("nan")
    counts = Counter(f for s in sets for f in set(s))
    # Features that were never selected have zero variance, so they add nothing here.
    var_sum = sum((c / m) * (1 - c / m) for c in counts.values()) * m / (m - 1)
    return 1 - (var_sum / d) / ((k_bar / d) * (1 - k_bar / d))


def attach_recovery_metrics(
    results: List[dict],
    true_informative: Sequence[str],
    true_redundant: Sequence[str],
) -> List[dict]:
    """Compute feature recovery metrics for each result dict and attach in place.

    Adds ``recovery_precision``, ``recovery_recall``, ``recovery_f1``, and
    ``recovery_recall_informative`` keys. Traditional PCA results (which have
    no ``selected_features``) get NaN for all recovery metrics since the
    concept doesn't apply to component-level models.
    """
    for r in results:
        if not r.get("selected_features"):  # empty list or None
            if r.get("method") == "Traditional PCA":
                r["recovery_precision"] = float("nan")
                r["recovery_recall"] = float("nan")
                r["recovery_f1"] = float("nan")
                r["recovery_recall_informative"] = float("nan")
            else:
                r["recovery_precision"] = 0.0
                r["recovery_recall"] = 0.0
                r["recovery_f1"] = 0.0
                r["recovery_recall_informative"] = 0.0
            continue

        rec = compute_feature_recovery(
            r["selected_features"], true_informative, true_redundant
        )
        r["recovery_precision"] = rec["precision"]
        r["recovery_recall"] = rec["recall"]
        r["recovery_f1"] = rec["f1"]
        r["recovery_recall_informative"] = rec["recall_informative"]

    return results
