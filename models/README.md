# Bundled pretrained checkpoints

Use the weights listed below with the [original inference scripts](../README.md#inference-with-the-original-scripts).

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
| `regression/` (four properties) | `best_checkpoint.pt` | `regression_diagnostics.npz` |
| `regression-dc/` (five properties) | `best_checkpoint.pt` | `regression_diagnostics.npz` |

The two dimer regressors use the same filenames in separate folders. Select both files from the corresponding run when predicting on new graphs. [Training and external prediction guide](../docs/calibrated-workflows.md)
