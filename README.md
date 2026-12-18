# Feature selection with PCA and LASSO

I built this simulation to check a feature selection method I was using on biomedical data. With the real data, I could measure how well a classifier performed on held-out participants. I had no way to count how many of the variables it selected actually contributed to the outcome. With simulated data, I can count them.

The experiment combines two sets of measurements, or modalities, on the same participants. I run PCA separately on each modality, keep variables with large absolute loadings, then fit a LASSO model to the pooled candidates. The final classifier is logistic regression.

## Example results

`python experiments/run_synthetic_baseline.py` prints this table. In this run, 400 simulated participants had 31 measurements in one modality and 214 in the other. Both modalities contained signal. The table averages 20 train/test splits.

| Method | Test AUROC | Precision | Recall | Stability | Features per split | Distinct features across splits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA | 0.68 | — | — | — | — | — |
| LASSO | 0.62 | 0.23 | 0.39 | 0.28 | 80 | 236 |
| LASSO → PCA | 0.62 | 0.22 | 0.41 | 0.21 | 85 | 241 |
| PCA → LASSO | 0.63 | 0.51 | 0.15 | 0.52 | 11 | 41 |

Precision is the share of selected variables that were used to generate the outcome. Recall is the share of those variables that were selected. Stability runs from 0 to 1 and measures how much the selected lists overlap across splits, beyond what chance would give. The PCA baseline uses components, so it has no corresponding list of original variables.

PCA → LASSO cut the average list from 80 variables to 11 compared with LASSO alone, and it picked more of the same variables from split to split. I would still be cautious about interpreting those 11 variables. They miss most of the true variables, and the PCA baseline had the highest AUROC.

### When most of the signal is in the smaller modality

Run with `--scenario small_modality_signal`:

| Method | Test AUROC | Precision | Recall | Stability | Features per split | Distinct features across splits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA | 0.63 | — | — | — | — | — |
| LASSO | 0.60 | 0.21 | 0.66 | 0.25 | 88 | 244 |
| LASSO → PCA | 0.61 | 0.27 | 0.77 | 0.12 | 103 | 245 |
| PCA → LASSO | 0.68 | 0.70 | 0.68 | 0.63 | 18 | 32 |

PCA → LASSO had the highest AUROC, precision and stability in this run. I also used this scenario to choose the loading thresholds, so these numbers are exploratory.

### On new datasets

Each table above comes from one simulated dataset. `python experiments/run_dataset_check.py` repeats the balanced design on 10 newly generated datasets. PCA → LASSO was the most stable method on all 10, and AUROC was similar across the three selection methods. LASSO alone selected a median of 4.5 times as many variables, and LASSO → PCA 5.2 times as many.

## Run the experiments

From the repository root, using Python 3.9 or later:

```bash
python -m pip install -r requirements.txt
python experiments/run_synthetic_baseline.py
```

The scripts generate their own data. Look in `results/` for the metrics, selection tables, and plots. The default command reproduces the first table. Values can shift slightly with the scikit-learn version; these used 1.9.1.

| Experiment | Command |
| --- | --- |
| Every scenario, including signal concentrated in the smaller modality | `python experiments/run_ablation.py` |
| The balanced design on 10 new datasets (several minutes) | `python experiments/run_dataset_check.py` |
| Non-Gaussian feature distributions | `python experiments/run_robustness.py` |

The candidate filter uses the top 10% of absolute loadings on each retained component and drops variables that meet that cutoff on more than two components. See [configs](configs/) for experiment settings, [synthetic](synthetic/) for the data generators, and [src](src/) for the selection and evaluation code.

[MIT license](LICENSE)