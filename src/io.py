"""IO helpers shared by all experiment scripts.

Three responsibilities:

1. **Config loading** — load ``configs/default.yaml`` (or a user-specified
   path), support CLI overrides via a flat dict merge.
2. **Output directories** — create timestamped subdirectories under
   ``results/`` so repeated runs don't overwrite each other.
3. **Result serialization** — save per-split dicts as CSV, save summary
   tables as CSV, save matplotlib figures with consistent DPI.

Kept intentionally small. If an experiment needs something specific, the
experiment script should do that itself; this module is for the repeated
boilerplate, not for capturing every IO pattern in the codebase.
"""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# Repo paths
# ---------------------------------------------------------------------------

#: Absolute path to the repository root, inferred from this file's location.
REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load a YAML config file, defaulting to ``configs/default.yaml``."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def apply_overrides(config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep-copied config with flat dotted-key overrides applied.

    Example::

        apply_overrides(cfg, {"tuning.enabled": True, "evaluation.n_repeats": 5})

    Unknown keys raise ``KeyError`` so typos fail loudly.
    """
    out = copy.deepcopy(config)
    for dotted_key, value in overrides.items():
        parts = dotted_key.split(".")
        cursor = out
        for p in parts[:-1]:
            if p not in cursor or not isinstance(cursor[p], dict):
                raise KeyError(f"Unknown config path: {dotted_key}")
            cursor = cursor[p]
        if parts[-1] not in cursor:
            raise KeyError(f"Unknown config key: {dotted_key}")
        cursor[parts[-1]] = value
    return out


# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------

def make_run_dir(
    experiment_name: str,
    base_dir: Optional[Path] = None,
) -> Path:
    """Create and return a timestamped subdirectory for one experiment run.

    Layout: ``<base_dir>/<experiment_name>/<YYYYMMDD_HHMMSS>/``.
    """
    base = Path(base_dir) if base_dir else DEFAULT_RESULTS_DIR
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = base / experiment_name / timestamp
    out.mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def save_results_csv(
    results: List[dict],
    path: Path,
    drop_feature_lists: bool = True,
) -> None:
    """Save a list of result dicts to CSV.

    The ``selected_features`` column is a list; by default it's dropped from
    the main CSV (it's saved separately as a stability table by the caller).
    Pass ``drop_feature_lists=False`` to keep the raw lists as stringified
    columns — useful for debugging but noisy for analysis.
    """
    df = pd.DataFrame(results)
    if drop_feature_lists and "selected_features" in df.columns:
        df = df.drop(columns=["selected_features"])
    df.to_csv(path, index=False)


def save_config_snapshot(config: Dict[str, Any], path: Path) -> None:
    """Write the full config used for a run as a sidecar YAML file."""
    with open(path, "w") as f:
        yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)


def save_figure(fig, path: Path, dpi: int = 150) -> None:
    """Save a matplotlib figure at a consistent DPI and close it."""
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
