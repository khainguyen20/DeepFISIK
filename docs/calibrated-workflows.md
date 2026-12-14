# Calibrated classification and interaction regression

Install the project in the graph-training environment from the repository README. Run the commands below from the checkout. Replace the example data roots with your own. Each root contains `processed/data_<integer>.pt` PyTorch Geometric graphs. Add `--test-files` for files named `data_test_<integer>.pt`. Every model run or prediction job needs a new or empty output directory. The commands create missing parent directories.

| Workflow | Outputs | Commands |
| --- | --- | --- |
| `classification` | Oligomer state, four calibrated probabilities, a class prediction set and an OOD warning | `train`, `calibrate`, `predict` |
| `regression` | Selected state’s kinetic parameters, RD and LF with intervals and graph OOD | `train`, `finetune`, `calibrate`, `predict`, `explain` |
| `regression-dc` | The selected parameters plus DC, with intervals and graph OOD | `train`, `finetune`, `calibrate`, `predict`, `explain` |

Each training command selects a checkpoint using validation data, fits diagnostics, and saves predictions for the held-out test split. `training_history.csv` records epoch-level losses. Save `splits.json`, `best_checkpoint.pt`, and the corresponding `classification_diagnostics.npz` or `regression_diagnostics.npz` with each run. The diagnostics record the checkpoint hash. Existing calibrated runs from the standalone scripts can use their original checkpoint and matching diagnostics. The example checkpoints under `models/` belong to the historical point-prediction workflow in the README.

## 1. Train the classifier

The notebook runs classification followed by regression for the selected state. Its two-epoch CPU example splits each set of ten bundled graphs into four training, two validation, three calibration, and one test graph. It uses 75% nominal coverage so the small calibration set gives a finite threshold. Set `USE_EXAMPLE_DATA = False` and edit the paths for the full-data settings below, which target 90% coverage. [Open the training notebook](../notebooks/DeepFISIK_training.ipynb)

```bash
deepfisik-calibrated classification train \
  --monomer-root /data/monomers --dimer-root /data/dimers \
  --trimer-root /data/trimers --tetramer-root /data/tetramers \
  --samples-per-class 5000 --sample-seed 42 \
  --split-fractions 0.80 0.05 0.10 0.05 \
  --out runs/calibrated/classification --device cpu --batch-size 200 --epochs 100
```

These are the defaults for four class roots. Sampling happens once without replacement, before splitting. With independent graphs, each state contributes 4,000 training, 250 validation, 500 calibration and 250 test graphs. The manifest records which files were selected. A class root with fewer than 5,000 graphs requires a smaller cap or `--samples-per-class 0` for all graphs. Small datasets also need split sizes that leave each state represented in all four partitions. The bundled example folders contain ten graphs per state.

A single mixed training root can use `--data-root` with stored `oligoLabel` values. That mode uses all graphs unless a per-class cap is given. For class-specific roots, folder order supplies the labels: 0 monomers, 1 dimers, 2 trimers, 3 tetramers. The classifier uses graph features and an optional oligomer-state label. It discards kinetic fields before batching, so the four class folders can carry different sets of AP and DR fields. Prediction processes every matching input file.

## 2. Train or fine-tune an interaction model

```bash
deepfisik-calibrated regression train \
  --data-root /data/dimers --out runs/calibrated/dimer_no_dc \
  --time-step 0.1 --device cpu --batch-size 200 \
  --split-fractions 0.80 0.05 0.10 0.05

deepfisik-calibrated regression-dc train \
  --data-root /data/dimers_with_dc --out runs/calibrated/dimer_dc \
  --time-step 0.1 --device cpu --batch-size 200

deepfisik-calibrated regression-dc finetune \
  --checkpoint runs/calibrated/dimer_dc/best_checkpoint.pt \
  --data-root /data/new_dimers_with_dc --out runs/calibrated/dimer_dc_finetuned \
  --device cpu --batch-size 200 --learning-rate 1e-5
```

The four fractions always specify **train, validation, calibration and test**, in that order. All production regression variants default to 80/5/10/5. Supply `--split-fractions .60 .15 .15 .10` to reproduce the previous four-output dimer default, or use the run’s original `--splits` manifest. For multiple graphs derived from one simulation or movie, supply a `--group-csv` with `dataset_index,group_id` for every graph row in the full source inventory. Indices follow numeric filenames within each root and the class-root order above. Splitting keeps each group together, so graph counts can differ from the nominal fractions.

The numbered fields below are the physical interaction labels in the repository’s processed graphs.

| Dataset | Association fields | Dissociation fields |
| --- | --- | --- |
| Monomer | AP2 | DR2 |
| Dimer | AP2 | DR2 |
| Trimer | AP2, AP3 | DR2, DR3 |
| Tetramer | AP2, AP3, AP4 | DR2, DR3, DR4 |

Select `--state dimer`, `--state trimer` or `--state tetramer` after the subcommand. The default state is dimer. Each regressor predicts all association fields for that state, then all dissociation fields, then RD and LF. The DC variant appends DC. Each target has its own head, physical-unit interval, metrics and loss history. The training encoding multiplies AP by 50, DR by 20 times the frame interval, and LF by 10. RD keeps its original scale. The DC head learns 30 times the square root of twice DC times the frame interval.

Dimer graphs can supply AP/DR or AP1/DR1 in place of AP2/DR2. Canonical fields take precedence. Higher-order regressors use numbered labels starting at 2. The original calibrated dimer heads keep their state dictionary keys. Fine-tuning requires compatible output order, preprocessing and frame interval and fits fresh calibration diagnostics. Use the resulting checkpoint and NPZ together.

```bash
python scripts/train_trimers.py --no-dc --data-root /data/trimers --out runs/trimer_no_dc --device cpu
deepfisik-calibrated regression-dc finetune --state tetramer \
  --checkpoint runs/tetramer_dc/best_checkpoint.pt --data-root /data/new_tetramers \
  --out runs/tetramer_dc_finetuned --device cpu --learning-rate 1e-5
```

## 3. Predict on independent graphs

```bash
deepfisik-calibrated classification predict \
  --data-root /data/experiment --checkpoint runs/calibrated/classification/best_checkpoint.pt \
  --diagnostics runs/calibrated/classification/classification_diagnostics.npz \
  --out runs/calibrated/classification/experiment --device cpu --batch-size 1

deepfisik-calibrated regression-dc predict \
  --data-root /data/experiment --checkpoint runs/calibrated/dimer_dc/best_checkpoint.pt \
  --diagnostics runs/calibrated/dimer_dc/regression_diagnostics.npz \
  --out runs/calibrated/dimer_dc/experiment --device cpu --batch-size 1
```

Use `regression` with a no-DC checkpoint or `regression-dc` with a DC checkpoint. Pass the same `--state` used in training. Each command writes one row per graph to `input_predictions.csv`. Add `--labels` on validation simulations with known outcomes to include truth and performance metrics. Unlabeled experimental inputs still receive uncertainty and OOD outputs. The regression model is selected explicitly. The classifier’s probabilities and prediction set help assess the assumed oligomer state.

## 4. Read the uncertainty outputs

| Output | Interpretation |
| --- | --- |
| Class probability and confidence | Temperature scaling uses held-out validation logits. Confidence is the largest calibrated class probability. The uncertainty column is one minus confidence. |
| Class prediction set | Calibration graphs supply one score threshold per true class. Read the set alongside its size. A set containing dimers and trimers leaves both states plausible at the selected level. |
| Regression interval | The default local scale for each target uses mean absolute errors from the 30 nearest **validation** graphs in embedding space. All calibration graphs supply the conformal quantile. The resulting width can vary by graph and by target. |
| Coverage | Default `--alpha 0.10` targets 90% marginal coverage per regression output under exchangeability with calibration data. Report empirical coverage **and** width on labeled data. Experimental graphs with unknown truth can show interval widths and bounds. |
| OOD warning | The default distance uses the 10th nearest training embedding. `ood_p` ranks that distance against calibration distances. Values ≤0.01 are `unsupported`, values above 0.01 through 0.05 are `poorly_supported`, and values above 0.05 are `supported`. A small rank indicates unusual inputs. It does not estimate the probability a prediction is wrong. |

For regression feature attribution, use the matching model’s `explain` command with `--checkpoint`, `--data-root`, `--graph-index`, and `--out`. It saves integrated gradients for node and edge features, feature summaries and a completeness check. Use `deepfisik-calibrated evaluate-ood --help` to compare scores from known in-distribution and deliberately shifted datasets.

## 5. Evaluate saved runs and compare experiments

Launch Jupyter from the checkout. The evaluation notebooks initially read a run’s `test_predictions.csv`. Set `RUN_PREDICTION=True` to generate and analyze fresh external predictions. Point `RUN_DIR` at your actual run if you use other directory names.

- [Classification evaluation](../notebooks/DeepFISIK_classification_evaluation.ipynb) covers class probabilities, reliability, prediction sets and OOD.
- [Regression evaluation](../notebooks/DeepFISIK_regression_evaluation.ipynb) covers errors, interval coverage, widths and OOD. Set `REGRESSION_STATE` and `WITH_DC` to match the run.
- [WT versus truncated experiments](../notebooks/predictInteractionsExperiment_uncertainty.ipynb) first loads the classifier and predicts both datasets, then runs the selected regressor. It saves property histograms, per-graph interval plots, OOD summaries and joined per-graph results. Leave labels empty for unlabeled data, use `assumed` for an expected dimer state, or use `verified` for independently known classes. Each task has a separate switch for generating or reusing predictions.

The three evaluation and comparison notebooks save PNG and PDF figures by default. The destination is the editable `OUTPUT_DIR` in each notebook. The WT/truncated default is `runs/calibrated/WT_truncated_comparison/`.
