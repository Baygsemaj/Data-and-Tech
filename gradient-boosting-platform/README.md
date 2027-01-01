# Gradient Boosting Platform

GBDT classifier built from scratch (NumPy only) plus the platform pieces
around a model: validation, calibration, drift monitoring, registry.

**Model:** logistic-loss gradient boosting; exact split search over all
thresholds using prefix sums (O(n log n) per feature), row/column subsampling,
shrinkage, early stopping on validation logloss (355 of 400 trees kept).
**Calibration:** Platt scaling fit by Newton iterations on held-out data.
**Drift:** Population Stability Index per feature.
**Registry:** JSON serialisation of all trees with a SHA-256 content hash;
loading a tampered file raises.

**Verified (synthetic credit data, 12,000 rows, interaction in the DGP):**
test AUC **0.731**, logloss **0.606** vs 0.692 base-rate; Platt calibration
0.605. PSI on utilisation: **0.008** same-distribution (stable) vs **0.956**
under a shifted population (drift alarm, threshold 0.25).

**Limitations:** exact greedy splits (no histogram binning like LightGBM),
no categorical handling, no missing-value routing, leaf values are gradient
means with shrinkage rather than full Newton leaf weights. Synthetic DGP —
metrics validate the implementation, not real credit performance.

Run: `python3 gbdt.py` · Tests: `python3 -m unittest -q`
