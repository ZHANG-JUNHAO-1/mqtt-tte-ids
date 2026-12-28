# Experiment results | RP1 supplemental checks

500 new model evaluations. Main entries are test Macro-F1 means with sample standard deviations across ten seeds, except for the two five-seed ablations. See README.md for protocol limits and file locations. Scores from distinct populations cannot be directly pooled.

## 1. Stronger teacher-free controls on the six-class data

Each trained network uses 64 and 32 hidden units. Input width and trainable parameter counts differ. The two p-values in each row compare TTE to the named alternative. Positive signed differences favor TTE. Holm correction spans eight comparisons.

| Pipeline | TTE | PLE | Supervised bins | TTE minus PLE | Holm p | TTE minus supervised | Holm p |
|---|---|---|---|---|---|---|---|
| Original, s, official | 0.830160 (0.001620) | 0.832953 (0.002317) | 0.830816 (0.000644) | -0.002793 | 0.015625 | -0.000656 | 0.984375 |
| Original, s, cleaned | 0.957591 (0.002236) | 0.950461 (0.004079) | 0.956518 (0.002543) | 0.007130 | 0.015625 | 0.001073 | 0.251953 |
| Normalized, microseconds, official | 0.781848 (0.004708) | 0.779153 (0.005748) | 0.777508 (0.005815) | 0.002694 | 0.078125 | 0.004339 | 0.015625 |
| Normalized, microseconds, cleaned | 0.946454 (0.004028) | 0.938987 (0.004301) | 0.946317 (0.003177) | 0.007467 | 0.015625 | 0.000137 | 1.000000 |

The ordering depends on the input pipeline and split. In the historical official setting, PLE scored higher than TTE on all ten seeds. In the normalized cleaned setting, TTE and supervised binning each won five runs. Those results limit claims of a universal advantage specific to teacher thresholds.

## 2. Timing ablations with exact-overlap controls

The effect of time is examined using the same test rows in each pair with and without the time column. A drop in the TTE advantage is counted when the TTE-minus-MLP gap is larger with time.

| Population | Model or gap | With time | Without time | With minus without | Paired SD | Positive |
|---|---|---|---|---|---|---|
| Drop first, 82,360 representatives | edge_dt_depth10 | 0.901021 | 0.905576 | -0.004554 | 0.057908 | 2/5 |
| Drop first, 82,360 representatives | teacher_lgbm | 0.858811 | 0.868382 | -0.009571 | 0.034005 | 2/5 |
| Drop first, 82,360 representatives | mlp_ce | 0.816470 | 0.835003 | -0.018533 | 0.034111 | 2/5 |
| Drop first, 82,360 representatives | mlp_tte32_ce | 0.845231 | 0.839090 | 0.006142 | 0.047687 | 4/5 |
| Drop first, 82,360 representatives | tte_minus_mlp | 0.028761 | 0.004087 | 0.024674 | 0.057994 | 4/5 |
| Isolate non-time patterns, 107,773 rows | edge_dt_depth10 | 0.856812 | 0.872500 | -0.015687 | 0.042826 | 1/5 |
| Isolate non-time patterns, 107,773 rows | teacher_lgbm | 0.801658 | 0.789909 | 0.011749 | 0.049685 | 2/5 |
| Isolate non-time patterns, 107,773 rows | mlp_ce | 0.700063 | 0.689751 | 0.010312 | 0.051073 | 2/5 |
| Isolate non-time patterns, 107,773 rows | mlp_tte32_ce | 0.753271 | 0.752382 | 0.000889 | 0.043870 | 4/5 |
| Isolate non-time patterns, 107,773 rows | tte_minus_mlp | 0.053208 | 0.062631 | -0.009423 | 0.041957 | 2/5 |

The strict sample has 21 legitimate, 20 brute-force and 14 SlowITe examples in total. In the grouped arm some test classes contain hundreds of rows from very few patterns. The two gap changes point in different directions.

## 3. Five-class stream sensitivity

Same class counts per split, different packet identities. All models reserve validation rows. The reference is the matched row arm in this table.

| Model | Row | Stream | Stream minus row | Wins | Holm p |
|---|---|---|---|---|---|
| tree | 0.741696 (0.007901) | 0.707705 (0.053578) | -0.033991 | 1/10 | 0.039062 |
| small | 0.816546 (0.003368) | 0.786972 (0.049850) | -0.029573 | 0/10 | 0.019531 |
| teacher | 0.813692 (0.005135) | 0.787090 (0.051388) | -0.026602 | 1/10 | 0.054688 |
| raw | 0.804860 (0.003102) | 0.777639 (0.042694) | -0.027221 | 2/10 | 0.054688 |
| matched | 0.809707 (0.004975) | 0.779170 (0.039434) | -0.030537 | 1/10 | 0.023438 |
| tte | 0.814700 (0.004628) | 0.796139 (0.023174) | -0.018561 | 0/10 | 0.019531 |
| independent | 0.811195 (0.005665) | 0.781227 (0.040964) | -0.029967 | 0/10 | 0.019531 |
| supervised | 0.811750 (0.003080) | 0.790321 (0.043117) | -0.021429 | 1/10 | 0.039062 |
| ple | 0.812994 (0.004783) | 0.798911 (0.005645) | -0.014083 | 0/10 | 0.019531 |
| kd | 0.806553 (0.004355) | 0.767970 (0.043842) | -0.038582 | 1/10 | 0.023438 |


| Stream comparison | Mean difference | Paired SD | Wins | Holm p |
|---|---|---|---|---|
| tte minus raw | 0.018500 | 0.036680 | 8/10 | 0.292969 |
| tte minus matched | 0.016968 | 0.032423 | 8/10 | 0.136719 |
| tte minus independent | 0.014912 | 0.022869 | 8/10 | 0.335938 |
| tte minus supervised | 0.005817 | 0.051367 | 5/10 | 1.000000 |
| tte minus ple | -0.002773 | 0.025894 | 7/10 | 0.480469 |
| tte minus small | 0.009166 | 0.057748 | 3/10 | 1.000000 |
| tte minus tree | 0.088434 | 0.060529 | 9/10 | 0.031250 |
| kd minus raw | -0.009668 | 0.015154 | 2/10 | 0.322266 |


| Protocol | Representation | Columns | Test rows also in fit | Test rows also in fit or validation |
|---|---|---|---|---|
| stream | unscaled | all | 0.575125 | 0.592993 |
| stream | unscaled | no_time | 0.642358 | 0.705208 |
| stream | scaled | all | 0.576735 | 0.595023 |
| stream | scaled | no_time | 0.642358 | 0.705208 |
| row | unscaled | all | 0.700634 | 0.702829 |
| row | unscaled | no_time | 0.769316 | 0.772349 |
| row | scaled | all | 0.703502 | 0.705674 |
| row | scaled | no_time | 0.769316 | 0.772349 |

There were zero shared TCP streams between any of the three stream partitions or the KD out-of-fold train and held-out folds. Exact feature matches across distinct streams are still possible. The fractions above average ten per-seed proportions.

## 4. IDS2020 sensitivity to non-time feature grouping

The four-class data cannot support full four-class train and test splits by capture. The pattern-based test examines a different question. The scan class is extremely concentrated in a few feature patterns.

| Fixed tree, no validation reserve | Row | Pattern holdout |
|---|---|---|
| all | 0.997914 (0.000607) | 0.984231 (0.025222) |
| clean | 0.980747 (0.015916) | 0.901020 (0.073631) |


| All flows, validation reserve | Row | Pattern holdout | Group scan F1 |
|---|---|---|---|
| raw | 0.994876 (0.001157) | 0.938641 (0.120394) | 0.797759 |
| teacher | 0.996144 (0.001017) | 0.826374 (0.218736) | 0.599381 |
| tte | 0.997041 (0.001019) | 0.991675 (0.008186) | 0.985602 |
| supervised | 0.997691 (0.000835) | 0.993622 (0.008260) | 0.990011 |
| ple | 0.994871 (0.001073) | 0.991374 (0.009295) | 0.985229 |


| Family | Contrast | Mean difference | Paired SD | Group or TTE wins | Holm p |
|---|---|---|---|---|---|
| group_minus_row | raw | -0.056235 | 0.120677 | 4/10 | 1.000000 |
| group_minus_row | teacher | -0.169770 | 0.219127 | 3/10 | 0.527344 |
| group_minus_row | tte | -0.005366 | 0.008414 | 4/10 | 0.527344 |
| group_minus_row | supervised | -0.004069 | 0.008535 | 5/10 | 0.966797 |
| group_minus_row | ple | -0.003498 | 0.009656 | 5/10 | 1.000000 |
| group_tte_minus | raw | 0.053034 | 0.122883 | 4/10 | 1.000000 |
| group_tte_minus | supervised | -0.001947 | 0.004471 | 0/10 | 0.023438 |
| group_tte_minus | ple | 0.000302 | 0.006726 | 4/10 | 1.000000 |

## Interpretation of the primary checks

In the stream-held-out comparison, TTE scored higher than the plain MLP on eight of ten runs. The mean paired gap was 0.01850 and the Holm-adjusted p-value was 0.2930. TTE did not show a consistent advantage over PLE or supervised bins. Relative to the matched random-row split, its Macro-F1 fell on all ten splits. Stream separation removes shared streams, but 57.51% of test vectors on average were also found in fitting data before scaling. Including validation in the reference set raises the mean to 59.30%.

On the IDS2020 grouped panel, supervised bins led TTE by 0.00195 on average (eight wins, two ties, Holm p = 0.02344). A single vector accounted for at least 98% of scan test rows in each grouped run. The repeated records provide limited evidence about the range of scanning patterns.

These are benchmark stress tests. They do not provide chronological, cross-network or edge-device evidence. No prior scores have been replaced.
