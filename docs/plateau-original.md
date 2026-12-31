# Plateau dimer regression and original classification

These workflows share the Deep-FISIK graph backbone, diagnostics, training recovery and install. Use the [installation instructions](../README.md#installation) from the repository root on Linux. The commands below take paths to your own trusted graph files and checkpoints. Each output directory must be new or empty.

| Command | Python module | Inputs |
| --- | --- | --- |
| `deepfisik-plateau` | `python -m deepfisik.plateau` | Four-output dimer graphs, with optional replay from the original training split |
| `deepfisik-original` | `python -m deepfisik.original` | Original Gaussian edge features from processed graphs or raw detection CSVs |

## Fine-tune a Plateau checkpoint

Use the Plateau command for the four-head model with AP2, DR2, RD and LF. The target factors are 50, 20 times the frame interval in seconds, 1 and 20. The standard calibrated regression command uses an LF factor of 10. Tagged incompatible checkpoints are rejected. Early checkpoints may have no encoding tag, so confirm their LF scaling before use. Fine-tuning inherits the frame interval (0.1 s for the original Plateau run), architecture and preprocessing. It starts a new optimizer and scheduler and keeps the starting weights if validation never improves.

Set `PLATEAU` to the original training run directory, `NEW_DIMERS` to the completed independent dimer pipeline output and `REPLAY_LABELS` to the verified CSV for the original tensor graphs. For an 80% new and 20% replay mix, run

```bash
deepfisik-plateau finetune --checkpoint "$PLATEAU/best_checkpoint.pt" \
  --data-root "$NEW_DIMERS" --replay-labels "$REPLAY_LABELS" \
  --replay-fraction 0.20 --out runs/dimer_mixed --device cuda
```

- The new root contains `run.json`, `finish.done`, `simulation_id_mapping.csv` with `movie_id,source_id`, `graph_summary/preprocessing.json` and `processed/data_<movie_id>.pt`. Use labeled PyG graphs. Dimer AP1/DR1 and AP/DR are read as AP2/DR2. Graphs keep the four original edge columns.
- Keep the original `splits.json` beside its checkpoint. The loader verifies the split digest, source root, preprocessing and selected file metadata. Original files contain `x`, `edge_index` and `edge_attr` as a tensor dictionary. The label CSV starts with `dataset_index,group_id,AP,DR,RD,LF` or the AP2/DR2 equivalents, ordered by dataset index. A trailing DC column is ignored.
- The loader first splits new parent simulations into 80% training, 5% validation, 10% calibration and 5% test. Sibling crops stay together. Use one graph per simulation for independent calibration examples. All three holdouts contain only new graphs. Use independent simulations even when their folder names differ.
- The requested replay fraction applies across the entire shuffled training set. For example, 9,600 new training graphs take 2,400 original graphs at 0.20. At most one crop per original training simulation is sampled. Original validation, calibration and test graphs are excluded.
- Use `--replay-fraction 0` without a label CSV for a new-only comparison, or 0.10 for a smaller mix. Keep the split seed and new root fixed across comparisons. Leave `--splits`, `--group-csv` and custom loaders unset for replay. The selected source indices and input identities are recorded in the new run's `splits.json`. Recalibration restores them from that manifest.
- Without `--replay-fraction`, the command reads one dataset. Supply `--group-csv` with `dataset_index,group_id` for repeated crops in this mode.

## Train the original four-class model

Point each root at its own `processed/data_<movie_id>.pt` collection. The following settings match the original classifier launcher's per-graph XY normalization and selection of up to 5,000 movies per class.

```bash
deepfisik-original train --processed --normalize-xy --limit 5000 \
  --monomer-root "$MONOMERS" --dimer-root "$DIMERS" \
  --trimer-root "$TRIMERS" --tetramer-root "$TETRAMERS" \
  --out runs/original --device cuda
```

The reader takes just the three node features, edge indices and four edge features from each graph. It constructs the class label from the source folder (0 monomer, 1 dimer, 2 trimer, 3 tetramer). Kinetic targets, RD, LF, DC and saved class labels stay out of the inputs. Source files stay unchanged.

The loader checks `simulation_id_mapping.csv`, `crop_manifest.csv` or `groups.csv` under each root. The last format uses numeric `dataset_index,group_id` keyed by movie ID. For cropped data without mappings, supply one combined `--group-csv` indexed in selected dataset order across the four roots. Use globally unique group IDs across classes. Each class needs at least ten independent groups. Without any mapping, independent movies are assumed only for roots without pipeline or crop metadata.

Omit `--processed` for `raw/graph_<movie_id>.csv` with Frame, X, Y and Intensity. The graph builder uses the original Gaussian intensity scores and successive observed frames. The optional `prepare` command builds a separate cache. For fine-tuning, use `finetune --checkpoint PATH` in place of `train --normalize-xy`. The checkpoint supplies the transform.

## Predict and recover

Use a matching checkpoint and calibration diagnostics for each model. Newly trained models save both in their run directory. Examples for independent input graphs follow.

```bash
deepfisik-original predict --processed --data-root "$INPUT" \
  --checkpoint runs/original/best_checkpoint.pt \
  --diagnostics runs/original/classification_diagnostics.npz --out runs/class_predictions

deepfisik-plateau predict --data-root "$DIMER_INPUT" \
  --checkpoint runs/dimer_mixed/best_checkpoint.pt \
  --diagnostics runs/dimer_mixed/regression_diagnostics.npz --out runs/dimer_predictions
```

Use `--device cpu` for CPU operation. Within a single multi-GPU allocation, replace the command name with `torchrun --standalone --nproc-per-node=2 --module deepfisik.plateau` or `torchrun --standalone --nproc-per-node=2 --module deepfisik.original` for two GPUs and use `--device cuda`. Run preparation and explanations in one process. Resume an interrupted training run with its original command, output directory and `--resume`. Keep the original input files, manifests and checkpoints available. Use the subcommand's `--help` for all options.
