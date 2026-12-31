# Validate a run and review uncertainty

[All guides](README.md) · [Classification](classification.md) · [Regression](regression.md)

The demo verifies that the code runs. Its tiny models, short excerpts and small splits cannot establish a scientific result. Evaluate a trained model on independent, representative examples with known ground truth before interpreting experimental predictions.

## The four splits

| Split | Default fraction | Role |
| --- | --- | --- |
| Training | 80% | Learn weights and form the reference set for similarity checks |
| Validation | 5% | Select a checkpoint and fit temperature scaling or local error scales |
| Calibration | 10% | Calibrate class sets or regression intervals and distance thresholds |
| Test | 5% | Evaluate the selected model and its diagnostics on held-out data |

Splits are assigned by simulation group, separately within each class for classification. Fractions refer to groups. Graph counts can differ when parents have different numbers of crops. Use `SourceID` or a [mapping file](data.md#existing-graphs) to keep sibling crops together. For calibration, prefer one observation per independent simulation. Keeping groups apart prevents leakage but does not make sibling crops statistically independent.

For diagnostics, `--k` (default 10) cannot exceed the training reference size. Regression also needs `--local-k` (default 30) validation examples. Standard settings need enough independent groups to fill all splits. For instance, with one movie per simulation a 5% validation split needs 600 simulations to provide 30 validation examples. For a tiny software check, use `deepfisik demo`.

## What the reported uncertainty means

- **Classification** reports temperature-scaled class probabilities and a class-conditional conformal prediction set. Inspect the set and the highest-probability class together. The set can be empty or include several states.
- **Regression** estimates local error scales from validation neighbors and calibrates prediction intervals. With `--alpha 0.1` the nominal coverage is 90%. The default `--coverage marginal` applies separately to each target. Use `--coverage joint` during regression training for simultaneous coverage of the target vector.
- The coverage interpretation assumes that the calibration and future examples are exchangeable, within class for classification. Simulated and experimental measurements may differ. Coverage on simulations cannot guarantee coverage on experiments.

## Review flags

`ood_distance` measures distance to the kth nearest training representation. `ood_p` ranks that distance against calibration distances. A small value means relatively few calibration observations were that far from training. It cannot give the probability that the sample belongs to another population.

| `latent_support` | Default rule | Interpretation |
| --- | --- | --- |
| `supported` | `ood_p` above 0.05 | The distance alone gives no warning |
| `poorly_supported` | Above 0.01 through 0.05 | Inspect the input and acquisition settings |
| `unsupported` | At most 0.01 | Treat the result as extrapolation |

The smallest possible `ood_p` is 1 divided by the calibration size plus one, i.e. `1 / (n + 1)`. At least 99 calibration examples are needed to resolve the 1% threshold. Very small calibration sets can produce infinite interval bounds or uninformative class sets.

`review_required` is true for a support warning in either task. It is also true for a class set of size other than one, a physically invalid regression point estimate, or an estimate beyond recorded training ranges when those ranges are available. Always compare `predicted_label` with `prediction_set`. A singleton set can differ from the highest-probability class.

## Files to inspect

- `training_history.csv` and `training_settings.json` record optimization and run configuration.
- `splits.json` records membership. Keep it with the training data for recalibration and fine-tuning.
- `test_predictions.csv` and `test_metrics.csv` report held-out results. For classification inspect accuracy, class confusion, reliability, set coverage and mean set size. For regression inspect mean absolute error (MAE), root mean squared error (RMSE), interval width and coverage by parameter.
- `diagnostic_settings.json` records calibration choices. Keep each `*_diagnostics.npz` with the exact `best_checkpoint.pt` used to create it.

## Compare a known shift

After prediction on a separate dataset with a known change, compare out-of-distribution (OOD) scores with the held-out in-distribution (ID) scores from the same run. Use distinct samples and the same saved diagnostics for both.

```bash
deepfisik evaluate-ood --id runs/dimer/test_predictions.csv --ood lowLF=runs/shifted/input_predictions.csv --out runs/ood-comparison.csv
```

The output reports ranking metrics and warning rates for each supplied shift. A good result for one shift cannot establish detection of every possible shift.

## Rebuild diagnostics

Training runs calibration automatically. To rebuild it, keep the training roots and split file unchanged and use the same calibration settings.

```bash
deepfisik regression calibrate --data-root data-local/dimer --checkpoint runs/dimer/best_checkpoint.pt --splits runs/dimer/splits.json --out runs/dimer-recalibrated
deepfisik classification calibrate --data-root data-local/classes --checkpoint runs/classifier/best_checkpoint.pt --splits runs/classifier/splits.json --out runs/class-recalibrated
```

Pair the original checkpoint with the new diagnostics using `--checkpoint` and `--diagnostics` when predicting.
