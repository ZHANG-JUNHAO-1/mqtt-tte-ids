"""Small deterministic checks; no real data and no neural training required."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoders import fit_transform


def main():
    x = np.column_stack((
        [0, 1, 2, 3, 4], [1, 1, 1, 1, 1], [0, 0, 0, 0, 1],
    )).astype(np.float32)
    y = np.array([0, 0, 1, 1, 1])
    probes = np.column_stack(([-2, 1, 1.5, 2, 3, 9], [2] * 6, [0] * 6))
    z = fit_transform(x, probes, probes[::-1], y, 2, 4)
    assert set(z) == {"ple", "supervised"}
    a, b, c, meta = z["ple"]
    assert meta["widths"] == [2, 0, 1]
    assert meta["edges"] == [[0., 2., 4.], [], [0., 1.]]
    np.testing.assert_array_equal(b[:, :2], [
        [0, 0], [0.5, 0], [0.75, 0], [1, 0], [1, 0.5], [1, 1],
    ])
    a, b, c, meta = z["supervised"]
    assert meta["cuts"][0] == [1.5] and meta["widths"][1] == 0
    np.testing.assert_array_equal(b[:, 0], [0, 0, 0, 1, 1, 1])
    # Arbitrarily changing both evaluation matrices leaves the fitted mappings intact.
    w = fit_transform(x, probes * 777, probes * -55, y, 2, 4)
    for key, (a, b, c, meta) in z.items():
        assert w[key][3] == meta == json.loads(json.dumps(meta, allow_nan=False))
        np.testing.assert_array_equal(a, w[key][0])
        np.testing.assert_array_equal(b, c[::-1])
        for part in (a, b, c):
            assert part.dtype == np.float32 and part.flags.c_contiguous
            assert 0 <= part.min() <= part.max() <= 1
            assert part.shape[1] == sum(meta["widths"])
    same = fit_transform(x, probes, probes, y * 0, 2, 4)
    assert same["supervised"][0].shape == (5, 0)
    np.testing.assert_array_equal(same["ple"][0], z["ple"][0])
    rng = np.random.default_rng(247)
    u = rng.choice([0, 0, 0, 1, 5, 90, 5000], size=(400, 6)).astype(np.float32)
    u[:, 0] = rng.normal(size=len(u)) * 1e-6
    u[:, 1] = rng.normal(size=len(u))
    labels = rng.integers(0, 5, len(u))
    for k in (1, 8, 32):
        for key, (a, b, c, meta) in fit_transform(u, u, u[:0], labels, k, np.int64(0)).items():
            assert c.shape == (0, a.shape[1]) and max(meta["widths"]) <= k
            np.testing.assert_array_equal(a, b)
            pos = 0
            for i, width in enumerate(meta["widths"]):
                vals = a[np.argsort(u[:, i]), pos:pos + width]
                assert np.all(np.diff(vals, axis=0) >= 0)
                assert np.all(vals[0] == 0) and np.all(vals[-1] == 1)
                assert len(np.unique(vals.T, axis=0)) == width
                pos += width
    print("PASS: PLE, CART, ties, clipping, constant features, train-only fitting, "
          "JSON serialization, float32 and per-feature budgets.")


if __name__ == "__main__":
    main()
