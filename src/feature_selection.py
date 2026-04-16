"""Feature selection: PCA-loading candidates and LASSO pruning.

Two building blocks used by the four pipelines in ``src/pipelines.py``:

1. ``extract_pca_candidates`` — given a fitted PCA and a DataFrame of features,
   returns the feature names whose absolute loadings on the retained components
   fall above a percentile threshold. This is the "PCA nominates candidates"
   stage of PCA → LASSO.

2. ``lasso_feature_selection`` — given features and labels, fits an L1-penalized
   logistic regression with internal cross-validated C selection and returns
   the names of features with nonzero coefficients.

Both functions operate on DataFrames so that feature names survive the pipeline
end-to-end, which is the whole point of feature recovery evaluation.
"""

from __future__ import annotations

import warnings
from typing import List

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

from .pca_selection import perform_pca_full

# LogisticRegressionCV with penalty='l1' triggers FutureWarnings in scikit-learn
# >=1.8 about an upcoming API change in 1.10. The requirements.txt pin keeps us
# below 1.10 so the current code is correct; silence the advance-warning noise.
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module=r"sklearn\.linear_model\._logistic",
)
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def extract_pca_candidates(
    X: pd.DataFrame,
    criterion: str = "midpoint",
    percentile: float = 90.0,
    max_component_overlap: int = 2,
) -> List[str]:
    """Nominate candidate features from PCA loadings.

    Fits PCA on ``X``, takes the top ``(100 - percentile)`` percent of absolute
    loadings on each retained component, and returns the set of feature names
    that appear as high-loading on **at most ``max_component_overlap``**
    components. Features that load heavily on many components are usually
    broad variance drivers (e.g. global scale effects) rather than
    discriminative signal, so they are filtered out.

    Default values (``percentile=90``, ``max_component_overlap=2``) were
    chosen by a percentile sweep on the synthetic small-modality-signal
    scenario, which showed monotonic improvement in feature recovery F1 as
    the percentile increased from 70 to 90 with no degradation on harder
    scenarios. The original framework used ``percentile=85`` and
    ``max_component_overlap=1``; both have been relaxed to admit more true
    positives without giving up parsimony.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix. Must have column names (they are the feature IDs).
    criterion : str
        PCA component-count criterion. See ``src.pca_selection.PCA_CRITERIA``.
    percentile : float
        Percentile threshold on absolute loadings. ``90`` means keep loadings
        in the top 10% by magnitude on each retained component.
    max_component_overlap : int
        Maximum number of components a feature may load high on and still
        survive the filter. ``1`` is the strictest (only features unique to
        one component); ``2`` is the default and is roughly twice as
        permissive without yet admitting broad variance drivers.

    Returns
    -------
    list[str]
        Candidate feature names.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("extract_pca_candidates requires a DataFrame to preserve feature names.")
    if X.shape[1] == 0:
        return []
    if max_component_overlap < 1:
        raise ValueError("max_component_overlap must be >= 1.")

    res = perform_pca_full(X, criterion=criterion)
    components = res["pca"].components_[: res["n"], :]
    cols = X.columns

    hits: list[str] = []
    for comp in components:
        threshold = np.percentile(np.abs(comp), percentile)
        hits.extend(cols[np.abs(comp) >= threshold].tolist())

    counts = pd.Series(hits).value_counts()
    return counts[counts <= max_component_overlap].index.tolist()


def lasso_feature_selection(
    X: pd.DataFrame,
    y: np.ndarray,
    random_state: int = 42,
    cv: int = 5,
) -> List[str]:
    """Select features via L1-penalized logistic regression with CV.

    Uses ``LogisticRegressionCV`` to pick the regularization strength by
    cross-validated ROC AUC, then returns the feature names with nonzero
    coefficients at the chosen C.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix. Empty dataframes return an empty list gracefully.
    y : array-like
        Binary labels.
    random_state : int
    cv : int
        Number of CV folds for the internal C search.

    Returns
    -------
    list[str]
        Selected feature names, possibly empty.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("lasso_feature_selection requires a DataFrame to preserve feature names.")
    if X.shape[1] == 0:
        return []

    Xs = StandardScaler().fit_transform(X)

    lr_cv = LogisticRegressionCV(
        Cs=np.logspace(-3, 2, 10),
        cv=cv,
        penalty="l1",
        solver="liblinear",
        scoring="roc_auc",
        random_state=random_state,
        max_iter=2000,
    ).fit(Xs, y)

    sfm = SelectFromModel(estimator=lr_cv, prefit=True, threshold=1e-5)
    sfm.fit(Xs, y)
    selected_idx = np.where(sfm.get_support())[0]

    return [X.columns[i] for i in selected_idx]
