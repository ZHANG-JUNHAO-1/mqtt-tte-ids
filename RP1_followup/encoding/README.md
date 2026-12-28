# Two teacher-independent input encodings

Both controls address whether the TTE gain requires thresholds from the fitted
LightGBM teacher. Both append columns to the same scaled original inputs as TTE.
The common budget is up to 32 appended columns per original feature at k = 32.
The realized input widths and network parameter counts can differ. Report both.

## Use

Run the self-test from this directory with `python -I -B test_encoders.py`.
For training, add this directory to the import path and call:

    from encoders import fit_transform
    import numpy as np

    blocks = fit_transform(Xtr, Xva, Xte, ytr, k=32, seed=seed)
    for name in ("ple", "supervised"):
        tr, va, te, meta = blocks.pop(name)
        inputs = [np.concatenate((z, extra), axis=1)
                  for z, extra in zip((Ztr, Zva, Zte), (tr, va, te))]
        # Train the same student using these inputs. Save meta in the run record.
        del inputs, tr, va, te

X contains the same finite raw numerical features used for teacher thresholds,
including time in seconds when present. Z contains the corresponding scaled
columns after the chosen time transformation. Use the same row order in each
part. Neither encoding sees validation or test labels. Only the training rows
determine breakpoints and appended widths. Seeds, training settings and original
feature scaling should stay paired across controls. Computation uses float32
input features, float64 cuts and ramp arithmetic, and float32 output matrices.

## Quantile piecewise-linear encoding (ple)

For each nonconstant feature, take the training quantiles at 0, 1/k, ..., 1
with the nearest observed order statistic. The two endpoints are the training
minimum and maximum. Collapse repeated edges to avoid zero-width intervals.
For each adjacent pair of unique edges a and b, append the ramp
`clip((x - a) / (b - a), 0, 1)`. Values below the training minimum map to all
zeros, and values above the training maximum map to all ones. The original
scaled columns remain available. Each retained interval gives one nonconstant
output with distinct endpoints on the training data. This is a clipped,
empirical-quantile variant of PLE, with no learned feature embeddings.

## Label-aware univariate tree binning (supervised)

Fit a separate scikit-learn DecisionTreeClassifier to each individual feature
and the multiclass training labels. Use Gini impurity, best splits, no class
weights, min_samples_leaf = 1, max_leaf_nodes = k + 1 and the run seed. Sort
the retained internal split thresholds, checking that each has a distinct
nonconstant training partition. Append one binary indicator per threshold
using a strict greater-than comparison. A value equal to the threshold maps
to zero for that indicator. A feature with no accepted split contributes no
columns. The student sees indicators only, with no tree prediction or class
probability. Labels enter the fitting of split points on the training set,
as in supervised feature selection.

## Reading the comparison

PLE tests continuous within-bin resolution without label-dependent boundaries.
The univariate trees test supervised thresholds without the ensemble. A gain
against either baseline applies to the observed benchmark, preprocessing and
model budgets. A nonsignificant paired difference does not establish that the
two methods are equivalent. The metadata arrays follow the original feature
order. Empty lists mark unused features. Within a feature, columns are ordered
by increasing interval or split point.
