"""Named preset scenarios for synthetic experiments.

This module is a thin parameterization layer over ``SyntheticDataGenerator``.
Each function returns the same ``(X, y, metadata)`` tuple as
``generator.generate``, but with parameters chosen to highlight a specific
property of the methods being compared.

Discipline rule: nothing in this file should reimplement generation logic.
If a scenario needs new generation behavior (e.g. nonlinear interactions, a
new noise structure), the new behavior goes in ``generator.py`` and this file
just calls it. Resist building "scenario-specific generators" here.

Scenarios available:

- ``baseline``                — balanced, two modalities with signal in both.
                                The headline scenario for the README.
- ``small_modality_signal``   — all signal in the smaller modality.
                                Showcases the multimodal advantage.
- ``low_snr``                 — weaker signal, more noise. Stress test.
- ``class_imbalance``         — 30/70 class split.
- ``label_noise``             — higher label flip rate.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from .generator import ModalitySpec, SyntheticDataGenerator, SyntheticMetadata


def baseline(
    n_samples: int = 400,
    random_state: int = 0,
) -> Tuple[pd.DataFrame, np.ndarray, SyntheticMetadata]:
    """Default balanced scenario: two modalities with signal in both.

    Modality 1: 31 features, 3 informative, 5 redundant (gene-like).
    Modality 2: 214 features, 7 informative, 20 redundant (cv-like).
    Class balance 50/50, 10% label noise, signal strength 1.0.
    """
    gen = SyntheticDataGenerator(random_state=random_state)
    return gen.generate(
        n_samples=n_samples,
        modalities=[
            ModalitySpec("gene", n_features=31, n_informative=3, n_redundant=5),
            ModalitySpec("cv",   n_features=214, n_informative=7, n_redundant=20),
        ],
        class_sep=1.0,
        flip_y=0.1,
        class_imbalance=0.5,
    )


def small_modality_signal(
    n_samples: int = 400,
    random_state: int = 0,
) -> Tuple[pd.DataFrame, np.ndarray, SyntheticMetadata]:
    """All signal lives in the smaller modality; the large modality is pure noise.

    This is the realistic biomedical case where one data type (e.g. genetics)
    carries most of the discriminative information and the other (e.g.
    neuroimaging) is comparatively uninformative. Pooled methods drown the
    small-modality signal in the large-modality noise; modality-aware methods
    do not.
    """
    gen = SyntheticDataGenerator(random_state=random_state)
    return gen.generate(
        n_samples=n_samples,
        modalities=[
            ModalitySpec("gene", n_features=31, n_informative=8, n_redundant=10),
            ModalitySpec("cv",   n_features=214, n_informative=0, n_redundant=0),
        ],
        class_sep=1.0,
        flip_y=0.1,
        class_imbalance=0.5,
    )


def low_snr(
    n_samples: int = 400,
    random_state: int = 0,
) -> Tuple[pd.DataFrame, np.ndarray, SyntheticMetadata]:
    """Stress test: weaker signal, more label noise.

    Same modality structure as ``baseline`` but ``class_sep=0.6`` and
    ``flip_y=0.2``. Used to characterize how methods degrade as the underlying
    task becomes harder.
    """
    gen = SyntheticDataGenerator(random_state=random_state)
    return gen.generate(
        n_samples=n_samples,
        modalities=[
            ModalitySpec("gene", n_features=31, n_informative=3, n_redundant=5),
            ModalitySpec("cv",   n_features=214, n_informative=7, n_redundant=20),
        ],
        class_sep=0.6,
        flip_y=0.2,
        class_imbalance=0.5,
    )


def class_imbalance(
    n_samples: int = 400,
    random_state: int = 0,
) -> Tuple[pd.DataFrame, np.ndarray, SyntheticMetadata]:
    """30/70 class split. Otherwise identical to baseline."""
    gen = SyntheticDataGenerator(random_state=random_state)
    return gen.generate(
        n_samples=n_samples,
        modalities=[
            ModalitySpec("gene", n_features=31, n_informative=3, n_redundant=5),
            ModalitySpec("cv",   n_features=214, n_informative=7, n_redundant=20),
        ],
        class_sep=1.0,
        flip_y=0.1,
        class_imbalance=0.3,
    )


def label_noise(
    n_samples: int = 400,
    random_state: int = 0,
) -> Tuple[pd.DataFrame, np.ndarray, SyntheticMetadata]:
    """High label noise (25% flip rate). Otherwise identical to baseline."""
    gen = SyntheticDataGenerator(random_state=random_state)
    return gen.generate(
        n_samples=n_samples,
        modalities=[
            ModalitySpec("gene", n_features=31, n_informative=3, n_redundant=5),
            ModalitySpec("cv",   n_features=214, n_informative=7, n_redundant=20),
        ],
        class_sep=1.0,
        flip_y=0.25,
        class_imbalance=0.5,
    )


#: Lookup table so experiment scripts can iterate over all scenarios uniformly.
SCENARIO_REGISTRY = {
    "baseline": baseline,
    "small_modality_signal": small_modality_signal,
    "low_snr": low_snr,
    "class_imbalance": class_imbalance,
    "label_noise": label_noise,
}
