
## Protocol: dedup

| model           |   n_seeds |   macro_f1_mean |   macro_f1_std |   legitimate |    dos |   bruteforce |   malformed |   slowite |   flood |   params |
|:----------------|----------:|----------------:|---------------:|-------------:|-------:|-------------:|------------:|----------:|--------:|---------:|
| edge_dt_depth10 |         5 |          0.9424 |         0.0025 |       0.9929 | 0.9983 |       0.833  |      0.856  |    1      |  0.9745 |      nan |
| mlp_tte32_ce    |         5 |          0.9418 |         0.0027 |       0.9928 | 0.9981 |       0.8329 |      0.8507 |    1      |  0.9759 |    14118 |
| teacher_lgbm    |         5 |          0.9417 |         0.0018 |       0.9928 | 0.9981 |       0.8326 |      0.851  |    1      |  0.9758 |      nan |
| mlp_ce          |         5 |          0.9384 |         0.0031 |       0.9891 | 0.9978 |       0.8323 |      0.8402 |    0.9991 |  0.9716 |     3558 |

Paired differences vs `mlp_ce` (same seeds; mean diff, paired t p-value, Wilcoxon p):

| model | mean diff | t-test p | Wilcoxon p | wins/n |
|---|---|---|---|---|
| edge_dt_depth10 | +0.0041 | 0.0339 | 0.125 | 4/5 |
| mlp_tte32_ce | +0.0034 | 0.041 | 0.125 | 4/5 |
| teacher_lgbm | +0.0034 | 0.0155 | 0.0625 | 5/5 |

## Protocol: official

| model           |   n_seeds |   macro_f1_mean |   macro_f1_std |   legitimate |    dos |   bruteforce |   malformed |   slowite |   flood |   params |
|:----------------|----------:|----------------:|---------------:|-------------:|-------:|-------------:|------------:|----------:|--------:|---------:|
| edge_dt_depth10 |         5 |          0.7799 |         0      |       0.8781 | 0.8327 |       0.6709 |      0.6456 |    1      |  0.652  |      nan |
| teacher_lgbm    |         5 |          0.7795 |         0.0003 |       0.8781 | 0.8326 |       0.6709 |      0.6433 |    1      |  0.652  |      nan |
| mlp_tte32_ce    |         5 |          0.7795 |         0.0004 |       0.878  | 0.8327 |       0.6709 |      0.6453 |    1      |  0.65   |    14118 |
| mlp_ce          |         5 |          0.7788 |         0.0004 |       0.8779 | 0.8325 |       0.6709 |      0.6454 |    0.9999 |  0.6461 |     3558 |

Paired differences vs `mlp_ce` (same seeds; mean diff, paired t p-value, Wilcoxon p):

| model | mean diff | t-test p | Wilcoxon p | wins/n |
|---|---|---|---|---|
| edge_dt_depth10 | +0.0011 | 0.00272 | 0.0625 | 5/5 |
| mlp_tte32_ce | +0.0007 | 0.0127 | 0.0625 | 5/5 |
| teacher_lgbm | +0.0007 | 0.0682 | 0.0625 | 5/5 |
