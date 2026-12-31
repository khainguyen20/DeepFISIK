# Predict on independent movies

[All guides](README.md) · [Prepare detections](data.md) · [Read the results](validation.md)

**A model trained on a GPU can run on a CPU.** Install the [CPU environment](installation.md#cpu-with-conda) on the prediction machine. You need two files from the same trained run, the detections you want to analyze and the graph settings used in training. The original training machine and original training movies are unnecessary for prediction.

## Keep the matching files together

| Task | File 1 | File 2 |
| --- | --- | --- |
| Classification | `best_checkpoint.pt` | `classification_diagnostics.npz` |
| Dimer regression | `best_checkpoint.pt` | `regression_diagnostics.npz` |

Copy the pair into one folder per task. Keep the filenames unchanged when using `--run`. The checkpoint contains the architecture, learned parameters and model settings. The diagnostics supply calibration and reference information. A fingerprint check prevents accidental use of diagnostics from another checkpoint. For recalibration or continued training, retain the full original run and dataset.

Use only files from a trusted source. Run files can include paths, sample identifiers, embeddings and simulation labels. Review their contents before sharing. No pretrained pair is distributed in this preview.

## Try the commands on example data

First run `deepfisik demo` from a fresh working directory. Run the following commands in that same directory. If your demo printed a different folder, substitute it for `runs/demo`.

```bash
deepfisik classification predict --run runs/demo/classification --data-root runs/demo/graphs/unlabeled --device cpu --out runs/check-class
deepfisik regression predict --run runs/demo/regression --data-root runs/demo/graphs/unlabeled --device cpu --out runs/check-dimer
```

Each command writes `input_predictions.csv` with one row for the unlabeled example. Compare it to the same task's `example/input_predictions.csv` in the demo run. The demo illustrates predictions only. Use a validated model for scientific analysis.

## Use your own movie

Assume your two trained folders are `runs/classifier` and `runs/dimer`. Prepare your independent detections once if both models use the same graph settings. Leave out `--state` when preparing unknowns. Use one or both prediction commands as appropriate.

```bash
deepfisik prepare --input detections.csv --out data-local/unknown
deepfisik classification predict --run runs/classifier --data-root data-local/unknown --device cpu --out runs/class-results
deepfisik regression predict --run runs/dimer --data-root data-local/unknown --device cpu --out runs/dimer-results
```

Use a fresh output folder each time. Set `--batch-size 1` if memory is limited. A GPU can use the same commands with `--device cuda`. The model's training interval must agree with your observations. Check the pixel size, intensity scale, recording interval and source grouping before comparing movies.

You can keep the checkpoint and diagnostics in separate places by replacing `--run runs/dimer` with `--checkpoint runs/dimer/best_checkpoint.pt --diagnostics runs/dimer/regression_diagnostics.npz`. For [higher orders](higher-order.md), specify the state matching the checkpoint.

Open the [classification](classification.md#read-a-prediction) or [regression](regression.md#read-a-prediction) table and review the [uncertainty flags](validation.md). Use the saved `test_predictions.csv` for the original held-out data. The prediction command checks for known training inputs. It cannot detect every renamed or re-exported copy of a movie.
