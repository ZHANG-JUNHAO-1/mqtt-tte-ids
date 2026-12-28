# Follow-up experiments for RP1

This archive documents additional runs after the manuscript revision. No manuscript is included. All scores are benchmark sensitivity analyses. Each count below denotes a completed model evaluation on one test partition. Tuning candidates and out-of-fold fits are not counted as additional endpoints.

| Directory | Design | New endpoints |
|---|---|---:|
| RP1_followup/controls | Two encoders, two input pipelines, two six-class MQTTset splits, ten seeds | 80 |
| RP1_followup/mqtt | Matched row and TCP-stream arms, five classes, ten models, ten seeds | 200 |
| RP1_followup/ablation | Drop the time field before cleaning, two arms, four models, five seeds | 40 |
| RP1_followup/ablation/grouped | Keep all cleaned rows but hold out complete non-time patterns, same paired comparisons | 40 |
| RP1_followup/ids2020 | All and cleaned flows, matched random and non-IAT holdout, one tree, ten seeds | 40 |
| RP1_followup/ids2020/neural | Original flows, matched random and non-IAT holdout, five models, ten seeds | 100 |
| **Total** | **Excludes the 200 archived reference records** | **500** |

## How to read these experiments

### Six-class teacher-free controls

Use controls/summary.csv and controls/tests.csv. Each new model uses the same scaled base input, 64/32 hidden widths, split, seed and training schedule as its archived TTE reference. Each method can add up to 32 features per column. Actual widths and parameter counts differ and are reported. PLE uses clipped piecewise-linear ramps at empirical quantiles. Supervised binning uses one decision tree with at most 33 leaves per variable, fitted on training labels only. Both are implemented in encoding/encoders.py. The scaling branch uses the historical parser and seconds. The normalized branch uses normalized payloads and microseconds. Compare methods within the same branch and split. Differences between these branches combine multiple changes.

### Five-class TCP-stream test

Use mqtt/summary.csv and mqtt/tests.csv. prepare.py rebuilds the earlier 329,700-packet capture sample and checks the ten test stream lists. Flood has only one TCP stream and is excluded. File-scoped stream IDs are used only for partitioning. Training, validation and test counts match by class across arms. Test identities generally differ across arms.

Unlike the earlier fixed-tree experiment, ALL ten models here use a validation reserve. Do not compare the new tree score directly to the earlier score. The stream reserve uses whole streams and selects the prefix closest to 10 percent of each class among eight seeded permutations, while keeping at least four streams per class in fitting. Row validation uses matched counts. In stream-based KD, out-of-fold soft labels also use held-out streams. Each fitting fold has all five classes. Some held-out folds lack a class. The row comparison uses stratified out-of-fold labels. Each model uses only fitting-set nonconstant variables. The inter-packet interval is converted to microseconds before the signed logarithm for neural inputs. Threshold selection uses the original numerical columns. Small and large LightGBM configurations are selected by validation Macro-F1.

A new TCP stream may repeat an input seen during training. See mqtt/overlap_means.csv for per-class and pooled row fractions, with and without the time column. Both fitting-only and fitting-plus-validation overlap are provided. mqtt/subsets.csv reports support and F1 for previously unseen unscaled inputs. Missing class support is left blank. Subset counts describe only the test rows meeting the mask. Excluding inputs does not retrain the model. No new network, capture, or physical edge device was tested.

### Ablations and the second dataset

Follow ablation/README.md and ids2020/README.md. The paired time ablations use the original parser and time in seconds. The first design loses almost all minority examples. The second preserves rows but class counts may be concentrated in very few patterns. The two designs and their scores must remain separate.

The second dataset uses a feature-pattern stress test, not a chronological or session split. Non-IAT patterns omit inter-arrival-time variables only for partitioning. Models still see time features. Capture identity, network addresses, port identifiers and labels do not enter model inputs. For scan, thousands of identical test records can depend on a single prediction. Read per-class and per-seed records with the means.

### Statistics

Inspect the paired mean changes, seed spread, class counts and directions before interpreting a p-value. Tests are exploratory, two-sided signed-rank enumerations over paired seeds with zero differences removed and tied ranks averaged. For the new MQTT controls and stream comparisons the differences are rounded to twelve decimal places before ranking. Holm correction is within each stated family in the manifests and test tables. Pairing accounts for matched seeds and protocol, but shared training and test observations prevent independent generalization claims. Non-significance is not evidence of equivalence.

## Running the code

Unpack with both top-level directories together. Use the Python environment recorded in the manifests. The original project and datasets stay outside the archive. Set the RP1_DATA_ROOT environment variable to the parent of MQTTset, the original mqtt-tte-ids repository, and the directory containing the IDS2020 biflow files. Its default is the current user's Desktop/RP1 sci. Dataset checksums and hashes of all six required project training modules are in the manifests. Use Python with -I -B. Enter RP1_followup for the commands below.

    python -I -B prepare.py
    python -I -B stream.py --preflight
    python -I -B stream.py --workers 6
    python -I -B controls.py --workers 5
    python -I -B analyze.py all
    python -I -B audit_splits.py

For verification of supplied scores only, analyze.py all does not require raw datasets or model training. The full split audit needs the derived panel recreated by prepare.py. A compressed panel file hash can depend on the local software stack. Compare the array, index and partition fingerprints when checking substantive equivalence. Main training commands skip finished results and require a matching manifest. A fresh run should use an empty output location with the scripts and the original RP1_20261228 reference directory. See each subfolder README for its separate instructions.

The archive excludes raw captures, packet-level arrays, transient caches, model checkpoints, personal correspondence and the paper. RP1_20261228 contains the minimal prior methods, seed references and split checks needed for the comparison. CHECKSUMS.sha256 covers the packaged files other than itself.
