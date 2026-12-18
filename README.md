# Feature selection with PCA and LASSO

I built this simulation to check a feature selection method I was using on biomedical data. With the real data, I could measure how well a classifier performed on held-out participants. I had no way to count how many of the variables it selected actually contributed to the outcome. With simulated data, I can count them.

The experiment combines two sets of measurements, or modalities, on the same participants. I run PCA separately on each modality, keep variables with large absolute loadings, then fit a LASSO model to the pooled candidates. The final classifier is logistic regression.

## Example results

In this run, 400 simulated participants had 31 measurements in one modality and 214 in the other. Both modalities contained signal. The table summarizes five train/test splits.

| Method | Test AUROC | Recovery F1 | Features per split | Distinct features across splits |
| --- | ---: | ---: | ---: | ---: |
| PCA | 0.70 | — | — | — |
| LASSO | 0.63 | 0.22 | 94 | 217 |
| LASSO → PCA | 0.64 | 0.22 | 131 | 230 |
| PCA → LASSO | 0.65 | 0.20 | 14 | 27 |

Recovery F1 measures how closely the selected variables match the ones used to generate the outcome. The PCA baseline uses components, so it has no corresponding list of original variables.

PCA → LASSO cut the average list from 94 variables to 14 compared with LASSO alone. I would still be cautious about interpreting those 14 variables. Recovery F1 was low for all three selection methods, and the PCA baseline had the highest AUROC.

The last column counts every variable selected at least once. Shorter lists naturally reduce that count. To see how often the same variables recur, inspect the per-split selections in the results.

### When most of the signal is in the smaller modality

| Method | Test AUROC | Recovery F1 | Features per split | Distinct features across five splits |
| --- | ---: | ---: | ---: | ---: |
| PCA | 0.57 | — | — | — |
| LASSO | 0.54 | 0.23 | 90 | 212 |
| LASSO → PCA | 0.62 | 0.54 | 54 | 200 |
| PCA → LASSO | 0.64 | 0.59 | 19 | 31 |

PCA → LASSO had the highest recovery F1 in this run (0.59). I also used this scenario to choose the loading thresholds, so these numbers are exploratory. A useful follow-up would be to freeze those choices and evaluate them on independently generated datasets.

## Run the experiments

From the repository root, using Python 3.9 or later:

```bash
python -m pip install -r requirements.txt
python experiments/run_synthetic_baseline.py
```

The scripts generate their own data. Look in `results/` for the metrics, selection tables, and plots. The numbers above are examples and can vary with the seed and configuration.

| Experiment | Command |
| --- | --- |
| Signal concentrated in the smaller modality | `python experiments/run_ablation.py` |
| Non-Gaussian feature distributions | `python experiments/run_robustness.py` |

The candidate filter uses the top 10% of absolute loadings on each retained component and drops variables that meet that cutoff on more than two components. See [configs](configs/) for experiment settings, [synthetic](synthetic/) for the data generators, and [src](src/) for the selection and evaluation code.

[MIT license](LICENSE)