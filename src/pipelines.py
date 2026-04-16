"""The four feature selection pipelines compared by the framework.

All four use a **relaxed-LASSO logistic regression back-end**: feature
selection produces a subset of features, then an unpenalized logistic
regression classifies on that subset (with a small fallback to lightly
regularized LR when the selection is too large for unpenalized fitting).

Why LR and not SVM (the original choice):

1. The PCA → LASSO method is fundamentally about finding the right linear
   combination of features. An L1-penalized linear model selects the features;
   handing them to a nonlinear kernel classifier would be incoherent.
2. RBF SVM in low-SNR high-dim space is dominated by noise dimensions in the
   kernel calculation, so a few informative features get drowned out.
3. SVM with ``probability=True`` runs an extra Platt-scaling cross-validation
   to produce probabilities — wasted work when LR gives them natively.
4. Pilot experiments showed LR back-end is at least as good as SVM on every
   scenario tested and substantially better on the scenarios where the
   PCA → LASSO selection actually helps.

Each ``run_*`` function is a pure function of ``(X_train, y_train, X_test,
y_test, modality_cols, random_state, tune)`` and returns a dict of results:

    {
        "method":             str,
        "selected_features":  list[str],     # empty for Traditional PCA
        "n_features":         int | None,    # None for Traditional PCA
        "test_auroc":         float,
        "test_f1":            float,
        "cv_auroc":           float,
        "cv_f1":              float,
        "best_pca_criterion": str | None,
    }

Pipelines deliberately do **not** know about ground truth. Experiment scripts
that have ground-truth metadata compute feature recovery metrics separately in
``src/evaluation.py``.

Discipline rule: each ``run_*`` function should stay around 40 lines and do
only orchestration — feature nomination, pruning, fit, score, package. Helper
logic belongs in ``pca_selection.py``, ``feature_selection.py``, or this
module's private helpers below. Resist the urge to put method-specific
branching inside a pipeline function.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .feature_selection import extract_pca_candidates, lasso_feature_selection
from .pca_selection import PCA_CRITERIA, CustomPCATransformer

# ---------------------------------------------------------------------------
# Shared back-end: relaxed LASSO logistic regression
# ---------------------------------------------------------------------------

#: Threshold for the unpenalized-LR fallback. When the number of selected
#: features exceeds this fraction of the training set size, the classifier
#: falls back to lightly regularized LR (C=10) instead of unpenalized
#: (C=1e6) to avoid convergence and stability problems.
_FALLBACK_RATIO = 0.5


def _build_lr_classifier(
    n_features: int,
    n_train_samples: int,
    random_state: int,
) -> LogisticRegression:
    """Construct an unpenalized LR, falling back to lightly regularized LR
    when the selected feature set is too large for stable unpenalized fitting.
    """
    if n_features > n_train_samples * _FALLBACK_RATIO:
        # Lightly regularized fallback for large selections.
        return LogisticRegression(
            penalty="l2", C=10.0, solver="liblinear",
            random_state=random_state, max_iter=2000,
        )
    # Effectively unpenalized: very large C with liblinear.
    return LogisticRegression(
        penalty="l2", C=1e6, solver="liblinear",
        random_state=random_state, max_iter=2000,
    )


def _classify_and_score(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    random_state: int,
) -> dict:
    """Standardize, fit relaxed LR, return CV and test metrics."""
    n_train, n_feat = X_train.shape
    if n_feat == 0:
        return _nan_scores()

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", _build_lr_classifier(n_feat, n_train, random_state)),
    ])

    cv = cross_validate(pipe, X_train, y_train, cv=5, scoring=["roc_auc", "f1"])
    pipe.fit(X_train, y_train)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)

    return {
        "test_auroc": float(roc_auc_score(y_test, y_prob)),
        "test_f1": float(f1_score(y_test, y_pred)),
        "cv_auroc": float(cv["test_roc_auc"].mean()),
        "cv_f1": float(cv["test_f1"].mean()),
    }


def _classify_pca_components(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    random_state: int,
    tune: bool,
) -> tuple[dict, str]:
    """Traditional PCA back-end: PCA on all features, then LR on the components.

    Returns the score dict and the selected PCA criterion (for the result row).
    """
    pipe = Pipeline([
        ("pca", CustomPCATransformer(selection_criterion="midpoint")),
        ("clf", LogisticRegression(
            penalty="l2", C=10.0, solver="liblinear",
            random_state=random_state, max_iter=2000,
        )),
    ])

    if tune:
        grid = GridSearchCV(
            pipe,
            {"pca__selection_criterion": list(PCA_CRITERIA),
             "clf__C": [0.1, 1, 10, 100]},
            cv=5, scoring="roc_auc", n_jobs=1,
        ).fit(X_train, y_train)
        best = grid.best_estimator_
        criterion = grid.best_params_["pca__selection_criterion"]
    else:
        best = pipe.fit(X_train, y_train)
        criterion = "midpoint"

    cv = cross_validate(best, X_train, y_train, cv=5, scoring=["roc_auc", "f1"])
    y_prob = best.predict_proba(X_test)[:, 1]
    y_pred = best.predict(X_test)
    scores = {
        "test_auroc": float(roc_auc_score(y_test, y_prob)),
        "test_f1": float(f1_score(y_test, y_pred)),
        "cv_auroc": float(cv["test_roc_auc"].mean()),
        "cv_f1": float(cv["test_f1"].mean()),
    }
    return scores, criterion


def _nan_scores() -> dict:
    return {
        "test_auroc": float("nan"),
        "test_f1": float("nan"),
        "cv_auroc": float("nan"),
        "cv_f1": float("nan"),
    }


def _empty_result(method: str) -> dict:
    """Result dict for pipelines that produced no features (LASSO selected none)."""
    return {
        "method": method,
        "selected_features": [],
        "n_features": 0,
        **_nan_scores(),
        "best_pca_criterion": None,
    }


# ---------------------------------------------------------------------------
# Pipeline 1: Traditional PCA
# ---------------------------------------------------------------------------

def run_traditional_pca(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    modality_cols: Dict[str, List[str]],
    random_state: int = 0,
    tune: bool = False,
) -> dict:
    """PCA on all features, then logistic regression on the principal components.

    ``modality_cols`` is ignored; features are pooled. The parameter is kept
    for API symmetry with the other pipelines.
    """
    scores, criterion = _classify_pca_components(
        X_train, y_train, X_test, y_test, random_state, tune
    )
    return {
        "method": "Traditional PCA",
        "selected_features": [],
        "n_features": None,
        **scores,
        "best_pca_criterion": criterion,
    }


# ---------------------------------------------------------------------------
# Pipeline 2: LASSO only
# ---------------------------------------------------------------------------

def run_lasso_only(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    modality_cols: Dict[str, List[str]],
    random_state: int = 0,
    tune: bool = False,
) -> dict:
    """LASSO selects features directly, relaxed LR classifies on the selected subset."""
    selected = lasso_feature_selection(X_train, y_train, random_state=random_state)
    if not selected:
        return _empty_result("LASSO-only")

    scores = _classify_and_score(
        X_train[selected], y_train, X_test[selected], y_test, random_state
    )
    return {
        "method": "LASSO-only",
        "selected_features": selected,
        "n_features": len(selected),
        **scores,
        "best_pca_criterion": None,
    }


# ---------------------------------------------------------------------------
# Pipeline 3: LASSO → PCA
# ---------------------------------------------------------------------------

def run_lasso_then_pca(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    modality_cols: Dict[str, List[str]],
    random_state: int = 0,
    tune: bool = False,
) -> dict:
    """LASSO within each modality, then relaxed LR on the union of survivors.

    Note: in the original framework this pipeline ran a *second* PCA on the
    survivors before the SVM. With the LR back-end, that intermediate PCA is
    redundant — LR on standardized features handles the dimensionality
    directly. We keep the name for continuity with the comparison literature.
    """
    per_modality: list[str] = []
    for cols in modality_cols.values():
        per_modality.extend(
            lasso_feature_selection(X_train[cols], y_train, random_state)
        )
    selected = sorted(set(per_modality))
    if not selected:
        return _empty_result("LASSO-then-PCA")

    scores = _classify_and_score(
        X_train[selected], y_train, X_test[selected], y_test, random_state
    )
    return {
        "method": "LASSO-then-PCA",
        "selected_features": selected,
        "n_features": len(selected),
        **scores,
        "best_pca_criterion": None,
    }


# ---------------------------------------------------------------------------
# Pipeline 4: PCA → LASSO (the two-stage feature recovery pipeline)
# ---------------------------------------------------------------------------

def run_pca_then_lasso(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    modality_cols: Dict[str, List[str]],
    random_state: int = 0,
    tune: bool = False,
    pca_loading_percentile: float = 90.0,
    max_component_overlap: int = 2,
) -> dict:
    """PCA nominates candidates per modality, LASSO prunes the union, relaxed LR classifies."""
    candidates: list[str] = []
    for cols in modality_cols.values():
        candidates.extend(
            extract_pca_candidates(
                X_train[cols],
                percentile=pca_loading_percentile,
                max_component_overlap=max_component_overlap,
            )
        )
    candidates = sorted(set(candidates))
    if not candidates:
        return _empty_result("PCA-then-LASSO")

    selected = lasso_feature_selection(X_train[candidates], y_train, random_state)
    if not selected:
        return _empty_result("PCA-then-LASSO")

    scores = _classify_and_score(
        X_train[selected], y_train, X_test[selected], y_test, random_state
    )
    return {
        "method": "PCA-then-LASSO",
        "selected_features": selected,
        "n_features": len(selected),
        **scores,
        "best_pca_criterion": None,
    }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

#: Ordered mapping of method name → pipeline function. Experiment scripts
#: import this to iterate over all four methods uniformly.
PIPELINE_REGISTRY = {
    "Traditional PCA": run_traditional_pca,
    "LASSO-only": run_lasso_only,
    "LASSO-then-PCA": run_lasso_then_pca,
    "PCA-then-LASSO": run_pca_then_lasso,
}
