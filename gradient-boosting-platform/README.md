# Gradient boosting platform

I wrote gradient boosting myself in NumPy, and then I wrote the faster
version too, because the exact split search was the part that hurt. There
are two split finders now. Exact checks every threshold of every feature.
Histogram mode bins numeric features once into at most 64 quantile bins
and scores splits from per-bin histograms, so a node's cost depends on
the bin count instead of the row count. Both handle categorical features,
ordering categories by mean residual and splitting them contiguously,
which is the optimal binary partition for squared error. Both route
missing values properly: for every candidate split the NaN rows are tried
on each side, the better side wins, and that direction is stored on the
node for predict time. If missingness itself is the signal, the model can
learn that; there is a test where it has to.

The benchmark I cared about: 30,000 generated credit rows with two
categorical features (channel, region) and missing values punched into
four columns, 150 trees, same seed both ways. Exact took 11.91 seconds,
histogram took 4.69, and they landed on the same test AUC of 0.741 and
logloss of 0.599. About 2.5 times faster for no measurable quality loss
at this size. On the plainer 12,000-row dataset with early stopping, the
model kept 355 of 400 trees and scored test AUC 0.731, logloss 0.606
against a 0.692 base rate. I generated that data with an interaction in
it, so the numbers say the implementation works, not anything about real
borrowers.

Around the model: Platt calibration on held-out data, a PSI drift check
per feature (0.008 same distribution, 0.956 shifted, against a usual
alarm level of 0.25), and JSON save/load with a content hash that now
also carries the splitter, bin edges and category codes, so a changed
file fails to load instead of predicting quietly wrong.

Run: `python3 gbdt.py`. Tests: `python3 -m unittest -q` (7 tests).
