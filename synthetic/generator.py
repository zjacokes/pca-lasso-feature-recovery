"""Synthetic multimodal data generation with known ground-truth features.

The generator constructs binary-labeled datasets with two (or more) feature
modalities. Each modality has:

- **Informative features** — carry a weak linear signal about the label. The
  signal-to-noise ratio is deliberately low (default effective SNR ~0.15) to
  mirror the realistic low-signal regime of biomedical data, where many
  features nominally correlate with outcome but none dominate.
- **Redundant features** — noisy copies of informative features, correlated
  but decorrelated enough that naive methods can mistake them for independent
  signals.
- **Pure noise features** — independent ``N(0, 1)`` draws, unrelated to the
  label. These make up the majority of each modality, matching the
  high-dimensional low-signal case.

A metadata dict returned alongside ``(X, y)`` records the exact feature names
of the informative and redundant features so downstream code can compute
feature recovery metrics without re-deriving ground truth.

The construction is deliberately manual, not via ``sklearn.make_classification``.
``make_classification`` couples the label to all features through its
transformation matrix, so its "noise" features are not independent of the
label. That breaks feature recovery evaluation — a method that picks up a
"noise" feature may not be wrong; the feature may actually carry signal. Manual
construction guarantees the independence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Per-modality specification
# ---------------------------------------------------------------------------

@dataclass
class ModalitySpec:
    """Configuration for a single modality.

    Attributes
    ----------
    name : str
        Modality name used as a prefix for feature column names (e.g. ``"gene"``
        yields columns ``"gene_000"``, ``"gene_001"``, ...).
    n_features : int
        Total number of features in this modality.
    n_informative : int
        Number of features carrying signal about the label.
    n_redundant : int
        Number of features that are noisy copies of informative features.
    signal_strength : float
        Multiplier on the label-derived signal. Lower = harder.
    noise_level : float
        Standard deviation of the Gaussian noise added to informative features.
    redundant_noise : float
        Standard deviation of the noise added when copying an informative
        feature to create a redundant feature.

    Notes
    -----
    The pure-noise features (there are ``n_features - n_informative -
    n_redundant`` of them) are initialized as independent ``N(0, 1)`` draws
    before informative/redundant features are overwritten.
    """

    name: str
    n_features: int
    n_informative: int
    n_redundant: int
    signal_strength: float = 0.3
    noise_level: float = 2.0
    redundant_noise: float = 1.5

    def __post_init__(self):
        if self.n_informative + self.n_redundant > self.n_features:
            raise ValueError(
                f"Modality {self.name!r}: n_informative ({self.n_informative}) + "
                f"n_redundant ({self.n_redundant}) exceeds n_features ({self.n_features})."
            )


# ---------------------------------------------------------------------------
# Metadata returned alongside (X, y)
# ---------------------------------------------------------------------------

@dataclass
class SyntheticMetadata:
    """Ground-truth metadata for a generated dataset.

    Attributes
    ----------
    modality_cols : dict[str, list[str]]
        Mapping from modality name to the list of column names belonging to
        that modality. Passed directly to the pipeline ``run_*`` functions.
    true_informative : list[str]
        Feature names (across all modalities) that carry signal.
    true_redundant : list[str]
        Feature names (across all modalities) that are noisy copies of
        informative features.
    true_informative_by_modality : dict[str, list[str]]
        Per-modality breakdown of informative features.
    true_redundant_by_modality : dict[str, list[str]]
        Per-modality breakdown of redundant features.
    n_samples : int
    class_balance : float
        Actual realized fraction of positive labels (may differ slightly from
        the requested rate due to integer rounding).
    """

    modality_cols: Dict[str, List[str]]
    true_informative: List[str]
    true_redundant: List[str]
    true_informative_by_modality: Dict[str, List[str]]
    true_redundant_by_modality: Dict[str, List[str]]
    n_samples: int
    class_balance: float


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class SyntheticDataGenerator:
    """Generate multimodal synthetic datasets with controlled ground truth.

    Parameters
    ----------
    random_state : int
        Seed for the internal NumPy generator.
    noise_sampler : callable, optional
        A function with signature ``(loc, scale, size, rng) -> ndarray`` that
        draws noise samples. Defaults to standard Gaussian. Override to test
        non-Gaussian noise distributions while keeping the rest of the
        generation logic identical — see ``synthetic.non_gaussian``.

    Examples
    --------
    >>> from synthetic.generator import SyntheticDataGenerator, ModalitySpec
    >>> gen = SyntheticDataGenerator(random_state=0)
    >>> X, y, meta = gen.generate(
    ...     n_samples=200,
    ...     modalities=[
    ...         ModalitySpec("gene", n_features=31, n_informative=3, n_redundant=5),
    ...         ModalitySpec("cv",   n_features=214, n_informative=7, n_redundant=20),
    ...     ],
    ... )
    >>> X.shape
    (200, 245)
    >>> len(meta.true_informative)
    10
    """

    def __init__(self, random_state: int = 42, noise_sampler=None):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        # Default: Gaussian. The signature must accept (loc, scale, size, rng).
        if noise_sampler is None:
            noise_sampler = lambda loc, scale, size, rng: rng.normal(loc, scale, size)
        self._sample_noise = noise_sampler

    def generate(
        self,
        n_samples: int = 200,
        modalities: Optional[List[ModalitySpec]] = None,
        class_sep: float = 1.0,
        flip_y: float = 0.1,
        class_imbalance: float = 0.5,
    ) -> Tuple[pd.DataFrame, np.ndarray, SyntheticMetadata]:
        """Generate a synthetic multimodal dataset.

        Parameters
        ----------
        n_samples : int
        modalities : list[ModalitySpec], optional
            If ``None``, defaults to a two-modality setup matching the
            framework's reference scenario (31 features / 3 informative / 5
            redundant in modality 1, 214 / 7 / 20 in modality 2).
        class_sep : float
            Global multiplier applied on top of each modality's own
            ``signal_strength``. Lower = harder task.
        flip_y : float
            Fraction of labels to flip at random (label noise).
        class_imbalance : float
            Probability of the positive class. ``0.5`` gives a balanced split.

        Returns
        -------
        X : pd.DataFrame
            Feature matrix with shape ``(n_samples, sum(n_features))``.
        y : np.ndarray
            Binary labels, shape ``(n_samples,)``.
        metadata : SyntheticMetadata
            Ground-truth bookkeeping for feature recovery evaluation.
        """
        if modalities is None:
            modalities = self._default_modalities()

        y = self._generate_labels(n_samples, class_imbalance, flip_y)
        y_signed = 2 * y.astype(float) - 1  # map {0, 1} -> {-1, +1}

        modality_cols: Dict[str, List[str]] = {}
        informative_by_mod: Dict[str, List[str]] = {}
        redundant_by_mod: Dict[str, List[str]] = {}
        blocks: List[pd.DataFrame] = []

        for spec in modalities:
            block, informative_names, redundant_names = self._generate_modality_block(
                spec, y_signed, class_sep
            )
            blocks.append(block)
            modality_cols[spec.name] = list(block.columns)
            informative_by_mod[spec.name] = informative_names
            redundant_by_mod[spec.name] = redundant_names

        X = pd.concat(blocks, axis=1)

        metadata = SyntheticMetadata(
            modality_cols=modality_cols,
            true_informative=[f for lst in informative_by_mod.values() for f in lst],
            true_redundant=[f for lst in redundant_by_mod.values() for f in lst],
            true_informative_by_modality=informative_by_mod,
            true_redundant_by_modality=redundant_by_mod,
            n_samples=n_samples,
            class_balance=float(y.mean()),
        )
        return X, y, metadata

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _default_modalities(self) -> List[ModalitySpec]:
        """The two-modality reference scenario used throughout the repo."""
        return [
            ModalitySpec("gene", n_features=31, n_informative=3, n_redundant=5),
            ModalitySpec("cv", n_features=214, n_informative=7, n_redundant=20),
        ]

    def _generate_labels(
        self, n_samples: int, class_imbalance: float, flip_y: float
    ) -> np.ndarray:
        y = self.rng.choice(
            [0, 1], size=n_samples, p=[1 - class_imbalance, class_imbalance]
        )
        if flip_y > 0:
            n_flip = int(round(n_samples * flip_y))
            if n_flip > 0:
                flip_idx = self.rng.choice(n_samples, size=n_flip, replace=False)
                y[flip_idx] = 1 - y[flip_idx]
        return y

    def _generate_modality_block(
        self,
        spec: ModalitySpec,
        y_signed: np.ndarray,
        class_sep: float,
    ) -> Tuple[pd.DataFrame, List[str], List[str]]:
        """Build one modality's feature block and return it with ground-truth names."""
        n_samples = len(y_signed)
        col_names = [f"{spec.name}_{i:03d}" for i in range(spec.n_features)]

        # Start with pure noise for every feature.
        block = self._sample_noise(0, 1, (n_samples, spec.n_features), self.rng)

        # Overwrite informative features: weak signal + heavy noise.
        for i in range(spec.n_informative):
            signal = class_sep * spec.signal_strength
            block[:, i] = (
                y_signed * signal
                + self._sample_noise(0, spec.noise_level, n_samples, self.rng)
            )

        # Overwrite redundant features: noisy copies of informative features,
        # cycling through the informative indices if there are more redundant
        # slots than informative sources.
        redundant_start = spec.n_informative
        redundant_end = spec.n_informative + spec.n_redundant
        for i in range(redundant_start, redundant_end):
            source_idx = (i - redundant_start) % spec.n_informative
            block[:, i] = (
                block[:, source_idx]
                + self._sample_noise(0, spec.redundant_noise, n_samples, self.rng)
            )

        df = pd.DataFrame(block, columns=col_names)
        informative_names = col_names[: spec.n_informative]
        redundant_names = col_names[redundant_start:redundant_end]
        return df, informative_names, redundant_names
