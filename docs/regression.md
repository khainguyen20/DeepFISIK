# Estimate dimer interaction parameters

[All guides](README.md) · [Higher-order training](higher-order.md) · [Fine-tuning](fine-tuning.md)

Use dimer regression when a dimer interaction model is appropriate. The four outputs are **AP2**, **DR2**, **RD** and **LF**. The model excludes diffusion coefficient (DC) from its inputs and targets.

## Train on labeled dimers

Supply a [detection table](data.md#labeled-simulations) with ground truth for every movie. Repeat each movie's target values on every detection row. Keep related crops together with `SourceID`.

```bash
deepfisik prepare --input dimers.csv --state dimer --out data-local/dimer
deepfisik regression train --data-root data-local/dimer --time-step 0.1 --out runs/dimer
```

Set `--time-step` to the interval **between recorded frames in seconds**. For a simulation computed every 0.01 s with every tenth step retained, that interval is 0.1 s. A movie already sampled at 0.1 s needs no further subsampling. The training default is 0.1 s.

Training uses a validation-loss plateau schedule. When validation loss stops improving the scheduler reduces the learning rate. The run saves the best checkpoint, its calibration diagnostics, the training history and [held-out results](validation.md). Use `deepfisik regression train --help` for optimizer, split and coverage options. For small examples use `deepfisik demo`.

## Read a prediction

Use the [CPU or GPU prediction guide](prediction.md) and open `input_predictions.csv`. See [the regression notebook](../notebooks/03_regression.ipynb) for a worked example.

| Column | Interpretation |
| --- | --- |
| `AP2_prediction` | Dimer association probability, valid range 0–1 |
| `DR2_prediction` | Dimer dissociation rate in inverse seconds |
| `RD_prediction` | Receptor density in the area units of training |
| `LF_prediction` | Labeled fraction, valid range 0–1 |
| `*_lower` and `*_upper` | Lower and upper prediction bounds for each parameter |

The values are already in physical units. Check `invalid_physical_prediction`, `prediction_outside_training_targets`, `latent_support` and `review_required`. Unconstrained estimates and bounds can extend beyond physical limits. Investigate these rows before interpretation. See [validation](validation.md) for assumptions and limits.

## Target scaling

For training only, association probabilities are multiplied by 50, dissociation rates by 20 times the observed interval, and LF by 20 for dimers. RD is unchanged. Predictions reverse these factors. The [higher-order regressors](higher-order.md) use an LF factor of 10. New checkpoints record target order and scaling. A checkpoint with conflicting tags or extra output heads is rejected.

For earlier **four-output dimer checkpoints without encoding tags**, confirm the LF factor was 20 before use. The loader cannot distinguish a factor of 10 from 20 by shape alone. Earlier single-step dimer graph fields `AP1` and `DR1` or `AP` and `DR` can be read under the canonical names `AP2` and `DR2`. Use the canonical names in new CSVs. A graph carrying both numbered steps 1 and 2 is ambiguous.

## Inspect a prediction

Integrated gradients compare input features with mean features from the training data. For the first graph in an independently prepared folder, run

```bash
deepfisik regression explain --checkpoint runs/dimer/best_checkpoint.pt --data-root data-local/unknown --graph-index 0 --out runs/explanation
```

Use `feature_attributions.csv` to inspect contributions and `attribution_completeness.csv` to check the numerical residual. Increase `--steps` if the residual is large compared to the change from baseline. These values describe model sensitivity. They cannot demonstrate a causal mechanism.
