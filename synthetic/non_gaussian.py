"""Non-Gaussian noise samplers for distributional stress testing.

The synthetic generator accepts a ``noise_sampler`` callable in its
constructor. This module provides alternative samplers that produce
distributions matching common biomedical-data shapes:

- ``gaussian_sampler``       : the default for reference. ``N(0, 1)``-like.
- ``lognormal_sampler``      : right-skewed, like gene expression count data.
- ``heavy_tail_sampler``     : Student-t with df=3, like outlier-prone
                                neuroimaging connectivity metrics.
- ``zero_inflated_sampler``  : 50% point mass at 0 plus ``N(0, 1)``, like
                                sparse CNV / rare-variant data.

All samplers are **standardized** to mean ≈ 0 and standard deviation ≈ 1
before being scaled by the caller's ``loc`` and ``scale`` arguments. This is
important for fair comparison: it keeps the signal-to-noise ratio comparable
across distributions, so any difference in pipeline performance reflects the
*shape* of the noise rather than its variance.

All samplers have the signature ``(loc, scale, size, rng) -> ndarray``,
matching the protocol expected by ``SyntheticDataGenerator``.

Convenience function ``make_generator(distribution, random_state)`` returns a
generator preconfigured with the chosen sampler.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .generator import SyntheticDataGenerator


# ---------------------------------------------------------------------------
# Sampler implementations
# ---------------------------------------------------------------------------

def gaussian_sampler(loc: float, scale: float, size, rng: np.random.Generator) -> np.ndarray:
    """Standard Gaussian sampler. The default; included for symmetry."""
    return rng.normal(loc, scale, size)


def lognormal_sampler(loc: float, scale: float, size, rng: np.random.Generator) -> np.ndarray:
    """Right-skewed log-normal noise, standardized to mean 0 and std 1.

    Models gene-expression count data, RNA-seq normalized values, and other
    right-skewed biological measurements. Underlying log-normal has
    ``sigma=0.5`` (a moderate skew); the analytical mean and std are computed
    from the parameters and used to standardize before scaling.
    """
    sigma = 0.5
    raw = rng.lognormal(mean=0.0, sigma=sigma, size=size)
    mu_ln = np.exp(sigma ** 2 / 2)
    sd_ln = np.sqrt((np.exp(sigma ** 2) - 1) * np.exp(sigma ** 2))
    standardized = (raw - mu_ln) / sd_ln
    return loc + scale * standardized


def heavy_tail_sampler(loc: float, scale: float, size, rng: np.random.Generator) -> np.ndarray:
    """Student-t with df=3, standardized to unit variance.

    Models outlier-prone neuroimaging metrics (e.g. functional connectivity
    z-scores with extreme tails) and other measurements where occasional very
    large deviations are expected. df=3 is the smallest df that has finite
    variance; lower would be even heavier-tailed but with infinite variance
    the standardization wouldn't work.
    """
    raw = rng.standard_t(df=3, size=size)
    # Variance of t(df=3) is df/(df-2) = 3.
    standardized = raw / np.sqrt(3.0)
    return loc + scale * standardized


def zero_inflated_sampler(loc: float, scale: float, size, rng: np.random.Generator) -> np.ndarray:
    """Mixture of point mass at 0 (p=0.5) and ``N(0, 1)``, standardized.

    Models sparse genetic-variant data where most samples have value 0 (no
    variant) and some carry a non-zero quantity. Variance of the unstandardized
    mixture is ``p_nonzero * Var(N) = 0.5``, so we divide by ``sqrt(0.5)`` to
    bring it to unit variance. The mean is 0 by symmetry.
    """
    keep_mask = rng.uniform(0, 1, size) > 0.5
    values = rng.normal(0, 1, size)
    zi = np.where(keep_mask, values, 0.0)
    standardized = zi / np.sqrt(0.5)
    return loc + scale * standardized


# ---------------------------------------------------------------------------
# Registry and convenience constructor
# ---------------------------------------------------------------------------

NOISE_SAMPLERS: dict[str, Callable] = {
    "gaussian": gaussian_sampler,
    "lognormal": lognormal_sampler,
    "heavy_tail": heavy_tail_sampler,
    "zero_inflated": zero_inflated_sampler,
}


def make_generator(
    distribution: str = "gaussian",
    random_state: int = 0,
) -> SyntheticDataGenerator:
    """Build a ``SyntheticDataGenerator`` with the named noise sampler."""
    if distribution not in NOISE_SAMPLERS:
        raise ValueError(
            f"Unknown distribution {distribution!r}. "
            f"Available: {sorted(NOISE_SAMPLERS)}"
        )
    return SyntheticDataGenerator(
        random_state=random_state,
        noise_sampler=NOISE_SAMPLERS[distribution],
    )
