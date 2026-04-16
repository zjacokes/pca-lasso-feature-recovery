# pca-lasso-feature-recovery

**Most feature selection pipelines optimize for prediction, not for finding features you can trust.**

This repository introduces a framework for evaluating whether a model selects a *small, stable, reproducible* feature set — not just whether it achieves high AUROC — using controlled multimodal synthetic data with known ground truth under realistic noise conditions. At the center of the comparison is a **two-stage feature recovery pipeline (PCA → LASSO)**, evaluated against three natural baselines on classification performance, feature recovery precision/recall, and *feature-set stability across repeated splits*.

## Why this matters

In high-dimensional, low-signal domains such as biomedical data, models routinely achieve strong predictive performance while identifying spurious or unstable features. The consequence is poor reproducibility, misleading scientific conclusions, and failed downstream translation — biomarkers that don't replicate, drug targets that don't pan out, models that generalize to held-out splits but not to the next cohort. Predictive accuracy alone cannot distinguish a pipeline that found the signal from one that memorized the noise. And a method that selects 90 *different* features every time you run it isn't usable for biomarker discovery even if its average accuracy is good — you can't act on a feature set that won't sit still.

This framework addresses both gaps by evaluating feature selection methods under controlled conditions where the true signal is known, and by reporting feature-set stability as a first-class metric alongside accuracy and recovery.

## The pipeline

![Two-stage feature recovery pipeline (PCA → LASSO)](assets/pipeline_diagram.png)

PCA is run independently on each modality to extract candidate features from the highest-magnitude loadings on retained components. The non-overlapping candidate pools are unioned and pruned by L1-regularized regression (LASSO). A relaxed-LASSO logistic regression classifies on the surviving features. The within-modality PCA stage is what makes the pipeline robust to dimensionality and effect-size mismatches between modalities — a small high-signal modality is not drowned out by a large low-signal one.

## What makes this different

Three things, together, are unusual in a feature-selection repo:

1. **Stability is a first-class metric.** Every experiment reports how many *unique* features each method explores across repeated splits and how many features are selected in *every* split. A method that selects 90 different features per run is reported differently from one that selects the same 15 features every time, even if their AUROCs are identical.
2. **Feature recovery, not just prediction.** Every experiment also reports precision, recall, and F1 against the ground-truth feature set — metrics that are impossible to compute on real data and therefore usually skipped.
3. **Multimodal structure by design.** Synthetic datasets have two modalities with different dimensionalities, different effect sizes, and within-modality correlation structure — a setup that mirrors real biomedical data and breaks naive pipelines that assume homogeneous features. Distributional stress tests (log-normal, heavy-tailed Student-t, zero-inflated) check that the methods don't depend on Gaussian feature distributions.

## Quick start

```bash
git clone https://github.com/zjacokes/pca-lasso-feature-recovery
cd pca-lasso-feature-recovery
pip install -r requirements.txt
python experiments/run_synthetic_baseline.py
```

No data download, config editing, or private files. The script generates a synthetic multimodal dataset, runs all four pipelines across repeated train/test splits, and writes metrics, stability tables, and plots to `results/`. Runtime is roughly one minute on a laptop.

## Headline result (example)

> **All four methods achieve broadly similar AUROC. PCA → LASSO selects 5–10× fewer features than the alternatives and explores 8× fewer unique features across repeated splits — the property that matters when you want to *act* on the selected features.**

Default balanced scenario (`n=400`, two modalities of 31 and 214 features, signal in both):

| Method          | AUROC           | Recovery F1     | Features per split | Unique across 5 splits |
| --------------- | --------------- | --------------- | ------------------ | ---------------------- |
| Traditional PCA | 0.70 ± 0.04     | *N/A*           | *components*       | —                      |
| LASSO only      | 0.63 ± 0.04     | 0.22 ± 0.04     | 94                 | 217                    |
| LASSO → PCA     | 0.64 ± 0.06     | 0.22 ± 0.04     | 131                | 230                    |
| **PCA → LASSO** | 0.65 ± 0.03     | 0.20 ± 0.04     | **14**             | **27**                 |

LASSO-only and LASSO-then-PCA churn — they explore 200+ different features across just 5 repeated splits, never settling on a stable subset. PCA → LASSO touches only 27 features total across the same 5 splits. Same average accuracy, dramatically more reproducible feature set.

When signal is concentrated in the smaller modality — the realistic biomedical case where one data type carries most of the discriminative information — PCA → LASSO's modality-aware structure produces the cleanest result on every metric:

| Method          | AUROC           | Recovery F1     | Features per split | Unique across 5 splits |
| --------------- | --------------- | --------------- | ------------------ | ---------------------- |
| Traditional PCA | 0.57 ± 0.03     | *N/A*           | *components*       | —                      |
| LASSO only      | 0.54 ± 0.06     | 0.23 ± 0.14     | 90                 | 212                    |
| LASSO → PCA     | 0.62 ± 0.09     | 0.54 ± 0.26     | 54                 | 200                    |
| **PCA → LASSO** | **0.64 ± 0.02** | **0.59 ± 0.08** | **19**             | **31**                 |

Note also the standard deviations — PCA → LASSO's recovery F1 standard deviation (0.08) is **3× tighter** than LASSO → PCA's (0.26) on this scenario. Lower variance means more reliable results across resamples.

*(example numbers; reproducible with `python experiments/run_synthetic_baseline.py`. Exact values depend on seed.)*

## How it works

### The four pipelines compared

- **Traditional PCA** — PCA on all features, logistic regression on the principal components. No feature-level interpretation possible.
- **LASSO only** — L1-regularized logistic regression selects features directly, then logistic regression classifies on the selected subset.
- **LASSO → PCA** — LASSO within each modality, then logistic regression on the union of survivors.
- **PCA → LASSO** — PCA loadings nominate candidates within each modality, LASSO prunes the union, logistic regression classifies. This is the two-stage feature recovery pipeline the framework is built around.

All four use the same back-end classifier (relaxed-LASSO logistic regression: unpenalized LR on the selected features, with a fallback to lightly regularized LR when the selection is too large for stable unpenalized fitting). Differences in performance come from the feature selection stage, not from classifier tuning. The choice of LR over kernel SVM is deliberate: in low-SNR high-dimensional space, RBF kernel similarity is dominated by noise dimensions, and LR back-ends provide a more honest readout of feature selection quality than SVMs do.

### PCA component selection

Choosing how many components to retain is itself a decision with multiple reasonable answers. The framework implements seven selection criteria — Kaiser (eigenvalue > 1), cumulative variance (70%), scree elbow, and four midpoint rules — and treats the choice as a hyperparameter that grid search selects per split when tuning is enabled. This removes an often-hidden degree of freedom from the comparison.

### Candidate filtering

Within each modality, PCA → LASSO keeps features whose absolute loadings fall in the top 10% on each retained component (the 90th percentile threshold) and which appear high-loading on at most 2 components. Features that load heavily on many components are usually broad variance drivers — global scale effects, batch effects — rather than discriminative signal. The thresholds were selected by sweep on the synthetic small-modality-signal scenario; both are exposed as parameters and can be tightened or relaxed via config.

### Evaluation and statistical comparison

Every experiment runs `N_REPEATS` stratified train/test splits. For each split: fit on train, evaluate on test, record classification metrics (AUROC, F1), feature recovery metrics (precision/recall/F1 against the known ground truth), and the selected feature set. Results are aggregated with:

- **Bootstrap confidence intervals** on the difference between methods, computed pairwise across splits. These give a direct, distribution-free estimate of effect size and uncertainty.
- **Harrell-Davis shift functions** to compare entire distributions of scores rather than just means — useful for spotting cases where two methods have similar averages but different tail behavior.
- **Feature stability tables** counting how many unique features each method explored across repeats and how many were selected in *every* repeat. This is the metric where the differences between methods are largest.
- **Paired Wilcoxon signed-rank tests** for conventional p-value reporting. *Note:* repeated cross-validation produces correlated samples, so these p-values are uncorrected and should be read as informal effect indicators rather than rigorous hypothesis tests. The bootstrap CIs and shift functions above are the more defensible comparisons; Wilcoxon is included because reviewers expect it.

## Repository layout

```
src/               Core library — pipelines, PCA selection, LASSO, evaluation, stats, IO
synthetic/         Synthetic data generators (Gaussian, non-Gaussian, preset scenarios)
experiments/       Runnable entry points — baseline, ablation, robustness
configs/           YAML configs for experiment parameters
assets/            Diagrams and figures used in documentation
results/           Output directory (populated by experiment runs)
```

## Three experiments, one command each

```bash
# 1. Baseline: all four pipelines on the default balanced scenario
python experiments/run_synthetic_baseline.py

# 2. Ablation: how does PCA → LASSO compare on the harder small-modality scenario?
python experiments/run_ablation.py

# 3. Robustness: do results hold under non-Gaussian feature distributions?
python experiments/run_robustness.py
```

Each script writes a timestamped subdirectory under `results/` containing CSVs of per-split metrics, summary statistics, stability tables, and diagnostic plots. Add `--tune` to any script to enable grid search over PCA criterion and classifier hyperparameters (slower but more rigorous).

## Requirements

Python 3.9+, standard scientific stack (NumPy, pandas, scikit-learn, SciPy, matplotlib, seaborn, PyYAML). Full list in `requirements.txt`. No GPU needed.

## Origin

This framework was developed to validate a feature selection method applied to a multimodal biomedical classification problem. The real-data application is not included in this repository; the synthetic validation framework stands on its own as a reusable tool for anyone evaluating feature selection methods where ground-truth recovery and feature-set stability matter.
