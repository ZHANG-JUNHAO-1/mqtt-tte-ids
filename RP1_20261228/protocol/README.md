# MQTTset and MQTT-IoT-IDS2020 protocol audit

Run from the repository root, replacing the example paths with local directories.

```
python -I -B path/to/protocol_audit.py --src src --mqtt path/to/MQTTset --ids path/to/IDS2020 --out path/to/audit
```

Use the original project loaders `src/data.py` and `src/data_ids2020.py`. The input directories must contain `Data/FINAL_CSV/{train70_reduced,test30_reduced}.csv` and the five files in `biflow/biflow_*.csv`, respectively. The reference run used NumPy 2.5.3, pandas 3.0.5 and scikit-learn 1.9.1. The audit script fits no classifiers. Its only outputs are aggregate counts and percentages. The separate tree sensitivity experiment below fits the depth-10 tree only.

## Interpreting the files

- `stage_counts.csv` counts pooled feature vectors x, distinct labeled rows (x, y), and the remaining rows after excluding every x associated with multiple labels. A single x may occur in multiple class summaries. Use the ALL row for the number of unique x across labels. MQTT-raw uses CSV values as read. MQTT-encoded uses the original code's numeric mapping, including its payload length proxy. Both precede float32 conversion. IDS-biflow excludes IP addresses, ports and the attack flag, using that flag and the capture name to assign labels.
- `official_split.csv` describes the released MQTTset partitions before internal validation sampling. Repetition counts occurrences after the first identical (x, y) within each partition. Test overlap counts rows whose x occurs in the released training set, irrespective of label. Conflicts are identified across the pooled data. Constant-field counts describe each whole partition.
- `patterns.csv` removes timing fields from the already cleaned records for counting only. MQTTset omits tcp.time_delta and IDS2020 omits eight interarrival statistics. In contrast, the MQTT-drop-time-first rows of `stage_counts.csv` remove time before applying both cleaning steps. These are different populations.
- `test_overlap.csv` reproduces the original splits for seeds 0 through 4, including the 10% validation holdout within training. A hit means that all supplied feature values of one test observation match a fitting observation, irrespective of label. The second measure includes validation rows among possible matches. X denotes post-cast, unscaled float32 inputs. Z denotes neural inputs after signed log1p and standardization. These are inputs before any additional threshold features. The audit compares exact numerical equality in the original preprocessing pipeline. New time transforms require a separate Z audit.
- `mean_overlap.csv` averages the all-class percentages equally across the five seeds. The 20-field and 19-field views use the same record assignments. The 19-field view removes tcp.time_delta after forming the original splits.

## Checks and limits

Pooled encoded MQTTset contains 330,936 rows and 110,352 distinct labeled rows. The 1,130 conflicting vectors cover 111,188 original rows but account for only 2,579 distinct labeled rows. Eliminating these leaves 107,773 records. This label-dependent exclusion changes the target population. Score changes under the two published protocols cannot be attributed solely to removing repeated observations.

Of 42,341 IDS2020 scan rows, 89 remain after within-label deduplication, then 88 after conflict filtering. One conflicting feature vector accounts for 20 original scan rows and 241 original normal rows.

For cleaned MQTTset, dropping time at fixed assignments produces a mean test-to-fit overlap of 25.60%. With all fields, finite-precision conversion and scaling can still merge distinct observations. The original X and Z overlap estimates are 0.064% and 0.336%, respectively. Repeated inputs alone do not establish the size or direction of error in performance estimates. Removing time before cleaning leaves 82,138 DoS records among 82,360 observations, including only 21 legitimate, 20 brute-force and 14 SlowITe examples. A classifier evaluated on that restricted distribution would address a materially different question.

## Depth-10 tree sensitivity analysis

```
python -I -B path/to/tree_stages.py --src src --mqtt path/to/MQTTset --ids path/to/IDS2020 --main results/main --out path/to/audit
```

The depth limit is fixed at 10. Each run uses scikit-learn's DecisionTreeClassifier with its random state set to the split seed, no tuning and no class weights. It receives the original loader's unscaled float32 inputs. There are 10 runs per setting, using seeds 0 through 9. No neural networks or time rescaling are involved.

The official MQTTset check preserves the released test set. For the three sensitivity conditions, pool MQTTset train then test in file order or use the original concatenated IDS2020 bidirectional flows. Use all rows (unfiltered), retain each distinct labeled row once (unique_xy), or additionally remove every feature vector associated with multiple labels (clean). Each condition uses an independent stratified 70/30 split evaluated on its own population. For all settings, select nonconstant columns on the training pool and hold out a stratified 10% of this pool for validation, exactly as in the main pipeline. The validation portion remains unused by the tree.

- `tree_summary.csv` reports the mean and sample standard deviation of test Macro-F1 across 10 seeds per setting. The sample deviation describes sensitivity to seeds.
- `tree_runs.csv` gives test metrics and sample counts for all 70 fits. For 40 runs present in the original logs, the script checks node count, Macro-F1, accuracy and every class F1 against the original depth-10 entries. An empty reference field indicates a new condition.
- `tree_by_class.csv` gives each class's test support and F1 per run.

The filtering steps change train and test populations, class frequencies and available examples. Using the same seeds does not align individual records across conditions. This comparison describes sensitivity to preprocessing and cannot estimate the causal effect of duplicated inputs or establish generalization to new sessions.

In the reference run, the absolute difference from the original log was zero for all checked metrics. Mean Macro-F1 for the unfiltered, unique_xy and clean populations was 0.8224, 0.9153 and 0.9555 on MQTTset. Its official split yielded 0.8154. The corresponding three IDS2020 scores were 0.9985, 0.9791 and 0.9797. The direction of the score change differed across datasets.
