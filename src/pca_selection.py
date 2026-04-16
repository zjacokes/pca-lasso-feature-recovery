"""PCA fitting and component-count selection.

This module wraps scikit-learn's PCA with a choice of seven component-count
selection criteria. Each criterion picks a different number of components from
the same fit, so the full PCA is computed once and the selection happens on
the resulting eigenvalues.

The criteria are:

- ``kaiser``               : Kaiser rule. Keep components with eigenvalue > 1.
- ``cumulative``           : Keep the smallest k such that cumulative variance
                             explained reaches 70%.
- ``elbow``                : Scree-plot elbow via maximum-distance-to-line.
- ``midpoint``             : Mean of the above three.
- ``mid_kaiser_elbow``     : Mean of Kaiser and elbow.
- ``mid_elbow_cumulative`` : Mean of elbow and cumulative.
- ``mid_kaiser_cumulative``: Mean of Kaiser and cumulative.

In the experiments, the criterion is treated as a hyperparameter — grid search
selects the best one per split when tuning is enabled. This removes an
often-hidden degree of freedom from method comparisons.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PCA_CRITERIA = (
    "kaiser",
    "cumulative",
    "elbow",
    "midpoint",
    "mid_kaiser_elbow",
    "mid_elbow_cumulative",
    "mid_kaiser_cumulative",
)


def find_elbow(eigenvalues: np.ndarray) -> int:
    """Locate the scree-plot elbow by maximum perpendicular distance to the
    line connecting the first and last eigenvalues.

    Returns the 0-indexed position of the elbow. The caller should add 1 to
    convert to a component count.
    """
    eigenvalues = np.asarray(eigenvalues)
    n = len(eigenvalues)
    if n < 2:
        return 0
    pts = np.vstack((np.arange(n), eigenvalues)).T
    p1, p2 = pts[0], pts[-1]
    line = p2 - p1
    vecs = pts - p1
    # Cross product magnitude divided by line length = perpendicular distance.
    # We promote to 3D so np.cross returns a scalar z-component per row.
    line3d = np.append(line, 0)
    vecs3d = np.hstack([vecs, np.zeros((n, 1))])
    cross_z = np.cross(vecs3d, line3d)[:, 2]
    return int(np.argmax(np.abs(cross_z) / np.linalg.norm(line)))


def compute_component_counts(eigenvalues: np.ndarray) -> Dict[str, int]:
    """Return the component count selected by each of the seven criteria.

    Computing all seven at once is cheap (it's just arithmetic on the
    eigenvalue vector) and lets grid search iterate without refitting PCA.
    """
    eigenvalues = np.asarray(eigenvalues)
    total_var = eigenvalues.sum()
    cumvar = np.cumsum(eigenvalues / total_var) if total_var > 0 else np.zeros_like(eigenvalues)

    kaiser = int(np.sum(eigenvalues > 1.0))
    cumulative = (
        int(np.argmax(cumvar >= 0.70) + 1) if np.any(cumvar >= 0.70) else len(eigenvalues)
    )
    elbow = find_elbow(eigenvalues) + 1

    # Guard against zero — a degenerate PCA with no positive eigenvalues would
    # otherwise select 0 components and crash downstream.
    kaiser = max(kaiser, 1)
    cumulative = max(cumulative, 1)
    elbow = max(elbow, 1)

    return {
        "kaiser": kaiser,
        "cumulative": cumulative,
        "elbow": elbow,
        "midpoint": int(round((kaiser + cumulative + elbow) / 3)),
        "mid_kaiser_elbow": int(round((kaiser + elbow) / 2)),
        "mid_elbow_cumulative": int(round((elbow + cumulative) / 2)),
        "mid_kaiser_cumulative": int(round((kaiser + cumulative) / 2)),
    }


def perform_pca_full(X, criterion: str = "midpoint") -> dict:
    """Fit a standardized PCA and select a component count.

    Parameters
    ----------
    X : array-like or DataFrame
        Input features.
    criterion : str
        One of ``PCA_CRITERIA``.

    Returns
    -------
    dict with keys:
        ``scaler``   : the fitted StandardScaler
        ``pca``      : the fitted PCA (all components retained)
        ``n``        : the selected number of components
        ``counts``   : dict of all seven criteria → component counts
    """
    if criterion not in PCA_CRITERIA:
        raise ValueError(
            f"Unknown PCA criterion {criterion!r}. Must be one of {PCA_CRITERIA}."
        )

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pca = PCA().fit(Xs)

    counts = compute_component_counts(pca.explained_variance_)
    n_selected = counts[criterion]

    return {
        "scaler": scaler,
        "pca": pca,
        "n": n_selected,
        "counts": counts,
    }


class CustomPCATransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer wrapping ``perform_pca_full``.

    Exposes the PCA selection criterion as a hyperparameter so it can be
    grid-searched inside an sklearn ``Pipeline``. The transformer scales inputs
    internally; do not chain a separate StandardScaler in front of it.

    Attributes set after ``fit``:
        ``scaler_``        : fitted StandardScaler
        ``pca_``           : fitted PCA (all components retained)
        ``n_components_``  : number of components selected by the criterion
    """

    def __init__(self, selection_criterion: str = "midpoint"):
        self.selection_criterion = selection_criterion

    def fit(self, X, y=None):
        X_df = X if hasattr(X, "columns") else pd.DataFrame(X)
        res = perform_pca_full(X_df, self.selection_criterion)
        self.scaler_ = res["scaler"]
        self.pca_ = res["pca"]
        self.n_components_ = res["n"]
        return self

    def transform(self, X):
        X_df = X if hasattr(X, "columns") else pd.DataFrame(X)
        Xs = self.scaler_.transform(X_df)
        pcs = self.pca_.transform(Xs)
        return pcs[:, : self.n_components_]
