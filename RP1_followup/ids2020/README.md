# MQTT-IoT-IDS2020 | Non-timing pattern holdout

## Scope

These exploratory checks use the four classes from the bidirectional-flow study. The original model inputs and labels are kept. A second partition rule tests whether performance changes when entire patterns of non-timing features are absent during fitting. It estimates sensitivity to this particular definition of a pattern. Other kinds of near-duplicates may remain. A pattern group is neither a capture nor a session.

The source consists of 259,379 bidirectional flows from five CSVs. Every input omits addresses, ports, capture identity, row position and the attack indicator. Only the training labels are used to fit supervised encoders and weights. Validation labels select the LightGBM configuration and the early-stopping checkpoint. Labels and capture membership determine strata for splitting. The within-file traffic flagged as benign is always in the normal class. Both scan scenarios share one attack class. No raw packets or flows are distributed with the results.

## Why a temporal or capture-disjoint comparison is limited

- Both MQTT brute force and Sparta have just one attack capture each. Whole-file train and test partitions cannot each contain all four classes. Within each file every bidirectional endpoint pair, including ports, occurs only once. Such a key cannot group related flows within a file.
- The bidirectional files contain timing summaries and no absolute timestamps. We checked the packet archive independently. For each capture, we matched packets by the pair of endpoints in both directions, then required exact forward and reverse packet counts **and** IP byte totals. Protocol strings in the packet files include application-level names. No inference about protocol was needed to distinguish endpoint pairs within a file. Files with embedded repeated header lines were handled explicitly.
- Only 2 of 22,434 attack records from scan_sU passed these tests. The two complete directions could not be recovered for most of that scenario under this rule. For the matched subset of MQTT brute force, even the best chronological threshold leaves at most 107 attack flows on the smaller side after purging crossing flows.
- All 14,116 Sparta attack flows passed the count and byte checks. Every possible chronological cutoff leaves one side with **zero** complete Sparta attack flows after purging all crossing intervals. At a cutoff equal to the higher 70th percentile of verified flow start times within that capture, all 14,116 span the cutoff. These statements apply to the stored aggregate flows. Reconstructing shorter sessions from raw packets would define a different unit of analysis.
- For a cutoff t, fitting requires last packet time < t and testing requires first packet time >= t. The maximum of the smaller count is attained at some observed first-packet time. Moving forward to the next start keeps the test count unchanged and can only increase training support. The per-class maximum in time_support.csv is a feasibility bound, computed separately for each capture and label. We did not train on these time windows.

## Split construction

1. Use the recorded 27 numeric fields in their original units. Cast to float32 and replace non-finite values by zero in line with the archived loader. Form groups using exact joint tuples of the 19 fields remaining after omitting all eight inter-arrival-time fields. Keep the timing fields as model inputs. This gives 28,112 distinct grouping keys in the full population. No ID or target is included in a key.
2. Assign each group to its largest class by row count, breaking ties by the stored class order. Keep all rows in a mixed-label group together. For each dominant class and seed, shuffle whole groups and choose the prefix closest to 30% of its rows, while keeping fit and test groups. This construction can yield a fraction far from 30% where one key dominates.
3. For the row-level comparator, draw exactly the same number of test rows from each capture and class cell. This is a matched control specific to each seed. The archived paper's random split used different sampling. Seeds 0 through 9 are reused for all methods. The fitting and test samples differ between arms.
4. A fixed depth-10 decision tree uses every non-test row and no validation. We ran both the full set and a secondary, historically cleaned sample with 206,642 rows. The latter first retains one copy of each distinct feature-and-label tuple at source precision, then discards tuples carrying conflicting labels. This population selection uses labels before splitting, so the cleaned sample is solely a sensitivity check. Its scan class contains only 88 rows.
5. Neural models and their teacher use the full population only. The outer test indices equal those of the full-set tree. Among remaining rows we select disjoint validation groups using the closest prefix to 10% by row count among 16 permutations per dominant class, reserving at least two groups per stratum for fitting. For the random comparator we again match every capture and class cell. Every partition has all four classes.
6. Only fields varying in the fitting subset enter its model. The neural protocol uses the original signed log1p transform in native time units and fits the scaler on fitting data only. The four students share hidden widths 64 and 32 and cross-entropy training. Raw uses scaled inputs. TTE appends binary features from the validation-selected LightGBM teacher. Supervised appends one-feature tree indicators. PLE appends clipped linear ramps derived from training quantiles. k = 32 caps the added width per input. The expanded widths and trainable parameter counts differ, as recorded. Teacher selection uses the three archived candidates. No distillation loss was used here.
7. Non-timing pattern overlap is zero in the grouped arm for every fitting, validation and test pair, including after training-only field selection and scaling. The matched row arm intentionally permits overlap. Source hashes, row-index fingerprints, group counts, class support and confusion matrices are included. The original project loader reproduces all numeric inputs and labels exactly.

## Interpretation

| Depth-10 decision tree | Random rows, mean ± SD | Group holdout, mean ± SD | Group minus row |
| --- | ---: | ---: | ---: |
| All flows | 0.99791 ± 0.00061 | 0.98423 ± 0.02522 | −0.01368 |
| Historically cleaned | 0.98075 ± 0.01592 | 0.90102 ± 0.07363 | −0.07973 |

The full-sample tree performed worse on six of ten grouped splits. After historical cleaning the grouped score fell on all ten, with mean scan F1 changing from 0.92917 to 0.62383. Each cleaned test set contained only 13 to 41 scan examples. Fitting on every non-test row gives this tree a different training budget from the early-stopped networks.

The two largest non-timing scan patterns contain 21,873 and 19,841 of the 42,341 scan flows. In every grouped test set, a single **full** scan vector accounts for at least 98.44% of that class. For seed 0 all 19,841 held-out scan flows share one identical input. The raw MLP and teacher assigned that input to normal and Sparta, respectively. All three encoded networks classified it correctly and each missed just two MQTT brute-force rows, yielding the same Macro-F1 to the reported precision. The three input dimensions were 484 (TTE), 422 (supervised) and 360 (PLE). Initial-weight digests and validation histories differ. A very high or low aggregate score can therefore depend on a single repeated pattern. Do not interpret the row count as the number of independently observed behaviors.

The scope is held-out feature patterns in these captures. Different networks, independent attacks, chronological deployment and traffic from new devices are outside this test. The neural contrasts use exact signed-rank reference calculations, dropping zeros after rounding paired differences to 12 decimals and using midranks for tied magnitudes. Holm adjustment applies separately to five group-minus-row comparisons and three within-group TTE comparisons. Runs share observations and a small collection of dominant patterns. Emphasize differences and variability. Similar point estimates do not establish equivalence.

## Reproduction and files

Keep the follow-up directory structure and the original project sources. The data root is the local RP1 sci folder with its project repository and original data. Override the default with RP1_DATA_ROOT. The BIFLOW_ROOT argument points to the IDS2020 directory containing biflow/ and packet_features.zip. The shared run guard also validates the prior project version and the MQTTset hashes using RP1_20261228/normalized/manifest.json, even though no MQTTset records are passed into this study. Run in a fresh working directory if regenerating outputs. Do not mix old and new manifests.

Use the versions in packet_audit.json and manifest.json for source auditing and the fixed-depth tree (Python 3.13.7). In this folder, run the following with the dataset path substituted.

~~~sh
python -I -B packet_audit.py "$BIFLOW_ROOT"
python -I -B time_support.py "$BIFLOW_ROOT"
python -I -B pattern_study.py "$BIFLOW_ROOT"
~~~

The packet audit streams the archive. Intermediate scratch_*.npz files contain ordinal-aligned time intervals only, are required for time_support.py and are omitted from the archive. The packet check is separate from model inputs.

The neural study uses the original project environment listed in neural/manifest.json (Python 3.13.18). The original loader check, split fingerprints and matched class counts are verified across environments. From this folder run the following.

~~~sh
python -I -B neural_split.py
python -I -B audit_splits.py
python -I -B run_neural.py --workers 2
python -I -B summarize.py
~~~

- capture_support.csv and time_support.csv give the feasibility checks. packet_audit.json includes the packet ZIP fingerprint and per-file verification counts.
- pattern_counts.csv, scores.csv, pairs.csv and summary.csv describe only the fixed-depth tree. Labels in all confusion matrices follow normal, mqtt_bruteforce, sparta, scan.
- neural_support.json and neural/split_support.csv describe the neural split. Group-overlap arrays follow fit–validation, fit–test and validation–test order. Scaled hits count rows from the second partition observed in the first. Class and capture matching can be checked in neural/class_capture_support.csv. Full and non-timing pattern multiplicities are in neural/pattern_support.csv.
- neural/runs records one JSON per method and split. Neural scores, summary and exploratory paired contrasts are reported in neural/scores.csv, neural/summary.csv and neural/contrasts.csv upon verification. The teacher row represents the selected classifier, with all candidate validation scores stored in its run record.


## Verified student and teacher results

The following values are test Macro-F1 means and sample standard deviations across ten paired splits. Each row uses the original full population of 259,379 flows.

| Model | Matched rows | Pattern holdout |
| --- | ---: | ---: |
| Raw MLP | 0.99488 ± 0.00116 | 0.93864 ± 0.12039 |
| LightGBM teacher | 0.99614 ± 0.00102 | 0.82637 ± 0.21874 |
| TTE | 0.99704 ± 0.00102 | 0.99168 ± 0.00819 |
| Supervised binning | 0.99769 ± 0.00084 | 0.99362 ± 0.00826 |
| Piecewise linear encoding | 0.99487 ± 0.00107 | 0.99137 ± 0.00929 |

On the grouped arm, supervised binning exceeded TTE on eight runs and tied twice. Its mean advantage was 0.001947 (Holm-adjusted p = 0.02344). TTE and PLE had four wins each and two ties (mean TTE minus PLE = 0.000302, adjusted p = 1). TTE exceeded the raw student on only four runs. The positive mean gap of 0.05303 is driven by the poor raw model scores on seeds 0 and 1. The median difference was −0.000024 (adjusted p = 1). None of the five grouped-versus-row contrasts survived adjustment. These findings do not demonstrate a specific advantage of using teacher-selected splits on this panel. They are exploratory and conditional on this definition of a pattern and the class concentration described above.
