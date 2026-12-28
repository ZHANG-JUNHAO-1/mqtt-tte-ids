# MQTTset stream and payload sensitivity checks

Run from this folder with Python, NumPy, pandas and scikit-learn. Exact versions appear in `results/environment.json`. Supply the unmodified MQTTset release, including its original per-capture CSVs, and the benchmark repository. There is no network access or packet export. The script writes only aggregate results, split metadata and package versions under `results/` by default. It reads the legitimate capture in blocks of 65,536 rows.

```sh
python -I -B stream_and_payload.py --root "/path/to/MQTTset" --repo "/path/to/mqtt-tte-ids" --out "rerun"
```

Use `--which stream` or `--which payload` for either experiment alone. The script imports the repository's `src/data.py` for feature conversion. The release-specific checks halt if the expected input counts or feature mappings disagree. All scores use the depth-10 decision tree from the manuscript, with random state set to each seed from 0 through 9. Macro-F1 is the unweighted mean of class F1 scores. All summary standard deviations use a denominator of nine. These are descriptive checks. Repeated partitions share many observations and the seed runs do not constitute independent captures.

## Stream holdout on a separate five-class sample

The reduced CSVs lack a stream key. We built a new sample directly from `Data/CSV`. We did not infer stream IDs for the original reduced rows. The label mapping follows MQTTset's `code/parser/rawparsing_normal.py`, including `malaria.csv` as DoS. The original feature list comes from the reduced CSV header. The capture filename and `tcp.stream` pair is the grouping key. Neither field enters the predictor. Blank payloads have zero length throughout. We retained repeated packets and label conflicts. This isolates a change of sampling unit on a single capture-derived population, without applying a label-aware filter.

Flood has only one stream and therefore cannot be represented on both sides of a stream-disjoint split. We excluded this class. We retained all 164,850 rows of the four other attacks and uniformly sampled 164,850 of 11,915,716 legitimate packets without replacement using NumPy's default generator with seed 20261228. The same 329,700 packets are used for all ten comparisons. The release has 10 legitimate streams and 15 DoS streams, so results may depend on which streams are held out.

For each class and seed, we shuffled that capture's stream IDs and chose the nonempty proper prefix with the closest packet count to 30% of the class. We sampled exactly the same number of test packets from each class in the row-random comparator. Each tree uses all remaining packets for fitting, with constants removed based on the training rows. The tree has fixed depth and requires no validation or tuning. The two arms have matched per-class counts and generally differ in test packet identities. The overlap fraction of exact inputs compares all retained float32 features, irrespective of label. Identical feature vectors can occur in distinct streams.

The experiment measures sensitivity to the split unit within these captures. It cannot establish cross-capture, cross-network or prospective generalization. The fixed tree provides no direct evidence of how TTE or neural distillation would perform on unseen streams. Its scores should not be compared as a direct difference from the six-class main experiment.

## Payload serialization check on the original six-class split

The original feature transform assigns zero bytes to the literal string `0` and computes the integer half-length of every other payload string. We compared this historical transform with two label-blind alternatives on the exact same official rows. The first treats `0.0` as an additional zero sentinel. The second also removes the decimal suffix from strings consisting only of digits followed by `.0`, such as `30.0`. String cleanup occurs before applying the original byte-length rule. Payloads retaining a valid hexadecimal representation are unchanged. These are sensitivity rules for this dataset and do not establish the original bytes of every message.

Unlike the five-class sample, the official comparison uses the original training/test files and the same stratified validation reserve of 10% of the training file as the manuscript. We fit each tree to the remaining 90% of that file. When the archived main JSONL is present, the script checks all ten historical Macro-F1 scores against it to within 1e-12. The normalized deduplication counts are descriptive only. No re-split performance is inferred from counts.

## Observed results

On the original six-class official test set, all 9,202 SlowITe records across train and test have the decimal zero string, and only this class has it. All 9,202 payloads are blank in the SlowITe capture. In the reduced data, 1,287 legitimate records also contain a digit-pair string with a decimal suffix. The original tree reproduces the ten archived scores. Correcting the zero sentinel alone lowers mean SlowITe F1 from 0.9996 to 0.5787. The sensitivity varies by model and dataset. The tree result should not be used to estimate the impact on neural networks.

| Six-class official payload treatment | Mean Macro-F1 | Sample SD | Surviving rows if subsequently deduplicated and filtered |
| --- | ---: | ---: | ---: |
| Historical | 0.815406 | 0.001706 | 107,773 |
| Zero sentinel only | 0.736172 | 0.009512 | 107,172 |
| All digit-only decimal suffixes | 0.736176 | 0.009513 | 106,672 |

After normalization, all attack capture feature rows match the corresponding reduced files by multiplicity, with ten additional DoS occurrences in the reduced files. No capture contained a literal decimal point in the payload field. The five-class comparison uses the raw captures and their counts.

| Five-class split | Mean Macro-F1 | Sample SD | Mean test fraction with a stream in training | Mean test fraction with exact inputs in training |
| --- | ---: | ---: | ---: | ---: |
| Row-random | 0.752683 | 0.006511 | 99.996% | 70.28% |
| Stream-disjoint | 0.723783 | 0.038317 | 0% | 59.30% |

All twenty fits used 20 features. Test sizes varied from 94,513 to 123,111 packets because complete streams were held together. The stream-disjoint score was lower in nine of ten pairs. The mean difference was -0.0289 and the median paired difference was -0.0184. The mean is influenced by seed 7, where the grouped score was 0.6211. No seed was excluded.

## Outputs

- `capture_inventory.csv` reports raw sample counts, blank payloads, sampled stream counts and the number of attack rows that fail multiset matching after normalizing decimal suffixes. The comparison uses all 33 encoded numerical features. Legitimate rows have no matching claim because they are separately sampled.
- `stream_partitions.csv` records the held-out stream IDs for each capture and seed, plus test and training sizes. The matching row-random draw is reproducible from the seed and source row order.
- `stream_scores.csv` and `stream_summary.csv` contain per-seed and aggregate stream-disjoint and matched row results.
- `payload_strings.csv` counts each payload representation by class and official partition.
- `payload_dedup_counts.csv` counts unique inputs, conflicting inputs, the rows they affect and surviving inputs by class after dropping conflicts.
- `payload_scores.csv` and `payload_summary.csv` contain the paired official-split results.
