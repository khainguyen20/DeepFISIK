# Train a trimer or tetramer regressor

[All guides](README.md) · [Dimer regression](regression.md) · [Data format](data.md)

Start here if your simulation contains more than one association and dissociation step. **Train one regressor per oligomer order.** The four-class classifier can already predict these classes. It does not learn the additional kinetic targets.

## Choose the state

| `--state` | Required targets in output order | Outputs |
| --- | --- | --- |
| `dimer` (default) | AP2, DR2, RD, LF | 4 |
| `trimer` | AP2, AP3, DR2, DR3, RD, LF | 6 |
| `tetramer` | AP2, AP3, AP4, DR2, DR3, DR4, RD, LF | 8 |

Each number identifies the oligomer size for that interaction step. Use all listed columns in the labeled CSV together with `Movie,Frame,X,Y,Intensity` and optionally `SourceID` for crops. See the [trimer](../src/deepfisik/examples/trimer.csv) and [tetramer](../src/deepfisik/examples/tetramer.csv) examples. Keep the physical values in the CSV. The software applies an LF factor of 10 for these two orders and reverses it for reporting.

## Try one epoch

These commands use the small example datasets and include the classifier demo. They require no external files.

```bash
deepfisik demo --state trimer --out runs/demo-trimer
deepfisik demo --state tetramer --out runs/demo-tetramer
```

Check `regression/example/input_predictions.csv` under the selected demo directory. A trimer run should have six parameter estimates and bounds. A tetramer run should have eight.

## Train with your simulations

The following examples assume an observed frame interval of 0.1 seconds and sufficiently large labeled datasets. Adjust the interval to your recordings. Train from scratch, or fine-tune a compatible checkpoint for the same state.

### Trimer

```bash
deepfisik prepare --input trimers.csv --state trimer --out data-local/trimer
deepfisik regression train --state trimer --time-step 0.1 --data-root data-local/trimer --out runs/trimer
```

### Tetramer

```bash
deepfisik prepare --input tetramers.csv --state tetramer --out data-local/tetramer
deepfisik regression train --state tetramer --time-step 0.1 --data-root data-local/tetramer --out runs/tetramer
```

## Evaluate and predict

For each run, inspect `test_metrics.csv` for error and interval coverage **per target**, including the extra interaction steps. Keep each model's `best_checkpoint.pt` and `regression_diagnostics.npz` together. [Prepare independent detections](data.md#small-unlabeled-example) without a state or target columns. Choose the relevant command for your biological assumption.

```bash
deepfisik regression predict --state trimer --data-root data-local/unknown --run runs/trimer --device cpu --out runs/trimer-results
deepfisik regression predict --state tetramer --data-root data-local/unknown --run runs/tetramer --device cpu --out runs/tetramer-results
```

Specify the same `--state` for `finetune`, `calibrate` and `explain`. Checkpoints from a different state have incompatible heads. Training-only replay is currently available for dimer regression.
