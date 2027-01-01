# Gradient boosting platform

I wrote gradient boosting myself in NumPy: exact split search over every
threshold, row and column subsampling, shrinkage, and early stopping when
the validation loss stops improving. It kept 355 of 400 trees.

Then the parts around the model, because a model file on its own is not
much use:

- Calibration with Platt scaling on held-out data, so the probabilities
  mean something.
- A drift check using Population Stability Index per feature. Same
  distribution scored 0.008, a shifted population scored 0.956. The usual
  alarm level is 0.25, so the gap is not subtle.
- Saving the model as JSON with a hash, so a changed file fails to load
  instead of predicting quietly wrong.

On 12,000 generated credit rows, test AUC was 0.731 and logloss 0.606
against a 0.692 base rate. I generated the data with an interaction in it,
so those numbers say the implementation works. They say nothing about real
borrowers.

What is missing compared to LightGBM: histogram binning, categorical
features, missing-value routing. Exact splits are slower and I know it.

Run: `python3 gbdt.py`. Tests: `python3 -m unittest -q`.
