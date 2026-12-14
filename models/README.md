# Bundled pretrained checkpoints

Use the weights listed below with the [historical point-prediction command](../README.md#bundled-pretrained-models).

## Images

- `Images/classification/ImageClassificationModel.pt`
- `Images/dimers/ImageDimerModel.pt`

## PureSimulations

- `PureSimulations/classification/PureSimulationsClassificationModel.pt`
- `PureSimulations/dimers/PureSimulationsDimerModel.pt`
- `PureSimulations/trimers/PureSimulationsTrimerModel.pt`
- `PureSimulations/tetramers/PureSimulationsTetramerModel.pt`

## Checkpoints from calibrated training

The training notebook saves each task under `RUNS_ROOT/RUN_NAME/`. For external predictions, pair the selected checkpoint with the diagnostics fitted for those weights.

| Task folder | Checkpoint | Matching diagnostics |
| --- | --- | --- |
| `classification/` | `best_checkpoint.pt` | `classification_diagnostics.npz` |
| `<state>_no_dc/` | `best_checkpoint.pt` | `regression_diagnostics.npz` |
| `<state>_dc/` | `best_checkpoint.pt` | `regression_diagnostics.npz` |

Here `<state>` is dimer, trimer or tetramer. Run directories are configurable. Select both files from the same calibrated run. [Training and external prediction guide](../docs/calibrated-workflows.md)
