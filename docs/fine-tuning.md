# Fine-tune an existing model

[All guides](README.md) · [Regression](regression.md) · [Validation](validation.md)

Fine-tuning starts a new run from learned weights and a fresh optimizer. Use it for new labeled simulations. To continue the same interrupted training run, use [resume](computing.md#resume-an-interrupted-run).

Start with a compatible `best_checkpoint.pt`. Keep the original run, inputs and `splits.json` intact. The new run inherits the model architecture and input transform. Regression also inherits the recorded frame interval and target scaling. It trains all outputs. The default fine-tuning learning rate is 0.00001. Validation compares updates against the starting model, which can remain the best checkpoint.

## Dimer training with new data

For example, prepare independent dimer simulations with a low labeled fraction. A range of 1–8% is represented as LF values of 0.01–0.08. Keep `AP2,DR2,RD,LF` in physical units and use the same graph settings as the original run.

```bash
deepfisik prepare --input new-dimers.csv --state dimer --out data-local/new-dimers
deepfisik regression finetune --data-root data-local/new-dimers --checkpoint runs/dimer/best_checkpoint.pt --out runs/dimer-new
```

## Mix in earlier training examples

Replay means adding a sample of the original **training split only**. The loader first splits the new simulations by parent. It then draws at most one graph per selected original training parent. All validation, calibration and test examples come from the new dataset.

```bash
deepfisik regression finetune --data-root data-local/new-dimers --checkpoint runs/dimer/best_checkpoint.pt --replay-fraction 0.20 --out runs/dimer-mixed
```

A fraction of 0.20 means about 20% of the combined training graphs. With 9,600 new training graphs, the loader adds 2,400 original graphs, giving 12,000 total. If some simulations have several crops, use the actual training graph count. The loader checks the original split fingerprint, group assignments, graph settings, file metadata and number of eligible parents.

- For datasets built with `deepfisik prepare --state dimer`, the targets are in the graph files. No additional label file is needed.
- For original feature-only tensor dictionaries, supply `--replay-labels labels.csv` as well. The first six columns must be `dataset_index,group_id,AP2,DR2,RD,LF` in original index order. The earlier `AP,DR` pair is accepted. These files require contiguous IDs starting at zero.
- Start from a single-dataset source run. Use the original paths and leave `--splits`, `--group-csv` and `--test-files` unset with replay. The new dataset must be an independently prepared dimer dataset or a finished pipeline export with its parent mapping.
- For a controlled comparison use `--replay-fraction 0` and a fresh output directory. Use the same new dataset, split seed and training settings. Compare on the same held-out movies. Treat 20% as a starting point for comparison.
- A comparison of performance on the earlier distribution also needs independent examples from that distribution. Avoid tuning against the final test data.

Review `splits.json` in the new run for the selected source indices. Recalibration reads that selection again. The same randomly selected indices are never assumed to describe a different version of the source data.

## Fine-tune the classifier

[Prepare four new class folders](classification.md#prepare-four-classes) under `data-local/new-classes`, then run

```bash
deepfisik classification finetune --data-root data-local/new-classes --checkpoint runs/classifier/best_checkpoint.pt --out runs/classifier-adapted
```

Keep the class order and imaging settings unchanged. When reusing an original training root, supply the original `--splits` and all the same roots so held-out movies cannot move into training. For either task, copies of old data can leak across splits even if renamed. Track simulation provenance outside the software as well.

After fine-tuning, [predict](prediction.md) with the **new pair** of checkpoint and diagnostics.
