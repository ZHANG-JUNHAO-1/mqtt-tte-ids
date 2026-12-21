# Threshold encoding and model size controls

This directory contains the experiments in Section 5.7 and [Table 9](results/table_9.csv).
The original study remains in [src](../src) and [results/main](../results/main).

## Rebuild Table 9 from the saved results

From the repository root, using Python 3.13 and the packages in
[requirements.txt](../requirements.txt), run

```sh
python supplementary_experiments/reproduce.py --plots
```

Omit `--plots` to use just NumPy and SciPy. Neither path requires the source
datasets or a new training run. The script verifies the frozen training files,
checks all records, recalculates the statistics and compares the four CSV files
with the archived values. It writes the new files under `outputs/reproduced/`.
The reference files in `results/` stay unchanged.

## How to read the comparisons

The study uses the official and deduplicated splits of MQTTset and the random
and deduplicated splits of MQTT-IoT-IDS2020. The random split is called
`naive` in the records. Each setting has ten seeds (0–9). Within each seed
we trained one MLP on the original inputs and six models at each of two
per-feature threshold limits (8 and 32). This gives 4 × 10 × 13 = 520 student fits.
All students use hard-label cross-entropy. Initialization order differs from
the main study, so pair each student only with other models from this run.

| Table column | Inputs |
| --- | --- |
| MLP | Transformed and standardized original features, shared across both limits |
| TTE | Original inputs plus binary indicators at the most frequent teacher split thresholds |
| Random | Same threshold count per feature as TTE, with cuts sampled uniformly over the training range |
| Uniform | Same count, with evenly spaced interior cuts |
| Quant. | Same count, with empirical quantile cuts |
| Indep. | Teacher-independent quantiles on each feature, dropping repeated and constant partitions within that feature |
| Matched | Original inputs with two wider hidden layers chosen to match the TTE parameter count |

The three same-width encoders inherit the teacher's allocation across features.
Equal widths do not guarantee equal numbers of distinct training partitions.
The matched MLPs differ from their TTE targets by at most 0.196% in trainable
parameters. Inference costs can still differ.

In Table 9, MQTT and IDS identify the datasets. D, O and R denote deduplicated,
official and random splits. An asterisk means TTE scored higher than the
marked control with Holm-adjusted p < 0.05. The analysis uses exact two-sided
paired Wilcoxon signed-rank tests, drops zero differences, assigns average
ranks to ties and adjusts the five controls in each row separately.
The raw MLP is descriptive. The eight rows share data and do not represent
eight independent datasets.

Across eight rows, TTE significantly outperformed Random and Uniform in all
eight, Matched in seven and each quantile method in six. The exception for
Matched was IDS-D at k = 32 (adjusted p = 0.1055). Neither quantile comparison
was significant on MQTTset at k = 8. These controls cannot establish why
logit distillation yielded little improvement in the main study.

## Archived results

| File in `results/` | Contents |
| --- | --- |
| [table_9.csv](results/table_9.csv) | Eight manuscript rows, rounded to four decimals with significance markers |
| [students.jsonl](results/students.jsonl) | 520 per-model records with macro-F1, class scores, widths and encoder statistics |
| [teachers.jsonl](results/teachers.jsonl) | 40 teacher records with feature names, classes, split sizes, configuration and thresholds |
| [manifest.json](results/manifest.json) | Run ID, source and input hashes, training settings and package versions |
| [summary.csv](results/summary.csv) | Means and sample standard deviations for 52 model and split combinations |
| [paired_tests.csv](results/paired_tests.csv) | 40 TTE-minus-control contrasts in macro-F1 units, wins and p-values |
| [capacity.csv](results/capacity.csv) | 80 matched-MLP parameter comparisons |
| [k = 8](results/delta_k8.png) and [k = 32](results/delta_k32.png) | Differences from the raw MLP in percentage points, also supplied as PDFs |

## Retrain on Windows

The archived training launcher uses Windows file locking. The training
modules in `original_src/` are snapshots of the five main-study modules
used for this run. Their exact bytes are recorded in the manifest.

The archived manifest uses the English folder name
`MQTT-IoT-IDS2020 (IEEE DataPort, CSV Features)` for the five IDS2020 files.
Their file hashes are unchanged. The `run` field retains the ID recorded
during training, which used the original local paths. Recomputing it from
the translated paths will give a different ID.

The loader accepts a single `MQTT-IoT-IDS2020*` folder with the expected
`biflow` files.

Follow [the dataset instructions](../data/README.md). From the repository
root, test the installation with a short run and a resume check first.

```sh
python supplementary_experiments/run_supplementary.py --root data --smoke --workers 2
python supplementary_experiments/check_experiment.py
```

The short run uses subsamples and at most two epochs. To train the full
study and build a separate set of reports, run

```sh
python supplementary_experiments/run_supplementary.py --root data --full --workers 2
python supplementary_experiments/reproduce.py --fresh --plots
```

Smoke and full runs write under `outputs/smoke/` and `outputs/full/`.
Repeat the training command to resume a compatible run. A change in inputs,
training files or key software versions requires a separate run directory.
The fresh reports appear under `outputs/full/analysis/`. The saved
reference records are excluded from the fresh analysis.
