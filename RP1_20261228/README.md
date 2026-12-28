# MQTTset and MQTT-IoT-IDS2020 | Sensitivity experiments

This package contains **new results and code only**. It contains no manuscript, credentials, original packet captures, training sets or model checkpoints. The existing project and public data remain separate. See the individual manifests for data fingerprints, versions, model names and planned within-protocol contrast families.

## Main findings

The following are mean test Macro-F1 scores over seeds 0–9. These new fits use matched initializations. The cross-entropy controls with the historical representation reproduce the corresponding supplementary runs. They are not a replacement for the separate, earlier main experiment. A single test set is reused under the official protocol.

| Payload | Protocol | Time input | MLP | KD | Matched | TTE | Quantiles | TTE minus MLP |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical | official | sec | 0.778501 | 0.778039 | 0.778823 | 0.830160 | 0.826324 | 0.051659 |
| Historical | official | us | 0.827610 | 0.827435 | 0.829802 | 0.833359 | 0.830933 | 0.005749 |
| Historical | dedup | sec | 0.939292 | 0.938755 | 0.939943 | 0.957591 | 0.951781 | 0.018299 |
| Historical | dedup | us | 0.945292 | 0.944497 | 0.948538 | 0.957557 | 0.953546 | 0.012265 |
| Normalized | official | sec | 0.683170 | 0.682168 | 0.678593 | 0.749045 | 0.772606 | 0.065876 |
| Normalized | official | us | 0.775953 | 0.774673 | 0.776071 | 0.781848 | 0.777719 | 0.005895 |
| Normalized | dedup | sec | 0.898981 | 0.898287 | 0.903473 | 0.941567 | 0.932223 | 0.042587 |
| Normalized | dedup | us | 0.929851 | 0.926176 | 0.937057 | 0.946454 | 0.936882 | 0.016603 |

## Design

- For each payload rule, two MQTTset protocols, ten seeds, five student models and two time scales give 200 fits. The normalized branch was added after a payload formatting issue was found. Both branches are exploratory. Labels, validation rows and test rows remain aligned across time units within a payload rule. Each model starts both time conditions with identical parameters. The raw MLP and KD student also share their initial parameters.
- The baseline maps tcp.time_delta in seconds to sign(t) log(1 + |t|). The alternative uses sign(t) log(1 + 1,000,000 |t|). Standardization statistics are fitted on training rows. Other input columns, unscaled values used for splits, teacher thresholds and quantile bits are unchanged across the timing pair. Changing the unit before the nonlinear transformation alters the spacing of small values.
- The historical parser treats only the string 0 as a zero-length payload. The normalized parser first removes a trailing .0 from strings consisting entirely of decimal digits followed by .0, without consulting the class. This changes 9,202 zero sentinels and 1,287 additional serialized values. These are corrections to string formatting, not a reconstruction of unknown packet contents. The group study also measures the isolated zero-sentinel change.
- Historical cuts and validation-selected LightGBM settings come from the archived supplementary teachers. The normalized branch reselects and refits teachers. KD uses five stratified out-of-fold predictions, alpha 0.5 and temperature 2. Students use 64 and 32 hidden units except the matched control. AdamW, batch size 512, 60 epochs maximum, patience 12, cosine learning-rate schedule and training-only encoders follow the earlier project.
- The reduced six-class official split holds rows fixed. Normalizing payloads and then cleaning changes the retained population from 107,773 to 106,672. The two cleaned results cannot be interpreted as an isolated causal effect of payload normalization.
- Models with suffix 32 use a per-feature limit of 32. Independent quantiles remove constant and redundant partitions. Matched controls approximate the TTE parameter count within the corresponding configuration.
- No graph or model was timed on an embedded device in this study. The separate stream analysis uses a fixed tree and five classes. It is not evidence about neural models on unseen streams.

## Statistics and audit files

The files scale_tests.csv use two-sided paired signed-rank tests. Zero differences are excluded and tied magnitudes get midranks. All possible sign configurations are enumerated. Holm correction is applied to six contrasts within each payload rule and protocol. The change in the TTE advantage is (TTE minus MLP in microseconds) minus (TTE minus MLP in seconds). The four direct contrasts use microseconds. The 20 archived Table 5 tests form a separate Holm family. The four comparisons against the small LightGBM form another family. These groupings are not a registration of the original study.

The sampling units for these summaries are paired runs. Reusing observations and overlapping splits limits inference to this benchmark. Symmetry and independence are reference assumptions, not guaranteed properties of the runs. A non-significant contrast does not establish equivalence. Use the descriptive deltas and dispersion along with the p-values.

- scaling/main_tests.csv and main_scores.csv reanalyze the archived 400 main records. scaling/reproduction.csv checks 80 archived supplementary controls.
- scaling/ and normalized/ each include the run manifest, execution and analysis logs, individual confusion matrices, fitting histories, split and initialization fingerprints, 200 run summaries, aggregation tables and all six contrasts for each protocol. normalized/teachers/ contains the new teacher thresholds and scores. The original threshold archive is not copied.
- group/ contains the separate five-class stream check and the six-class payload serialization tests. protocol/ contains stage counts, feature overlap diagnostics and the fixed-depth tree study. Each has its own README.

## Reproduce

Use the mqtt-tte-ids project with its supplementary_experiments directory, original_src, archived results and the dataset folders. The runner expects a parent folder containing MQTTset and mqtt-tte-ids. Repository URL intended by the author: https://github.com/ZHANG-JUNHAO-1/mqtt-tte-ids (access may require permission). The package does not change repository visibility. Confirm file digests before reproducing. Use a fresh result directory for independent runs. An existing complete run will be validated and skipped by its runner.

Run from the extracted package root with paths adjusted to the dataset installation. A clean rerun needs just the scripts in the same directory structure and the external project inputs. The supplied runs also support reanalysis without retraining.

```text
python -I -B scaling/run_scale.py --root /path/to/parent --workers 4
python -I -B scaling/analyze.py --repo /path/to/parent/mqtt-tte-ids
python -I -B normalized/run_normalized.py --root /path/to/parent --workers 4
python -I -B normalized/analyze.py --repo /path/to/parent/mqtt-tte-ids
python -I -B verify.py
```

The bundled verify.py checks all 400 student records, confusion matrices, initialization and split matching, 24 contrasts, and the independent official-tree scores. It runs without training or external data. See the two supporting READMEs for the protocol and group commands. Keep original raw data unchanged. File hashes for all package members except the checksum list itself are in SHA256SUMS.txt.
