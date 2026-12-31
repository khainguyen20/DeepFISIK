# Deep-FISIK

Deep-FISIK is a graph neural network framework for estimating molecular interaction parameters from single-molecule imaging data. The repository contains classification models for oligomer-state prediction and regression models for estimating interaction kinetics from simulated and experimental data.

## Plateau regression and original classification

The [Plateau and original classifier guide](docs/plateau-original.md) covers four-output dimer fine-tuning with training-only replay, the original Gaussian edge features, crop grouping, multi-GPU training and recovery. After installation, use

```bash
deepfisik-plateau finetune --help
deepfisik-original train --help
```

The Plateau model scales LF by 20. The standard regression workflows below scale LF by 10. Use the matching command and calibration diagnostics for each checkpoint.

## Training and prediction

Train the four-class classifier or a dimer, trimer or tetramer regressor from the repository root. The named training scripts run a one-epoch CPU example on the bundled image graphs when called without data paths. Each run saves a checkpoint, its calibration diagnostics and held-out predictions under a new directory in `runs/`.

```bash
python scripts/train_classification.py
python scripts/train_tetramers.py
python scripts/train_tetramers.py --no-dc
```

| Regression script | Outputs, in checkpoint order |
| --- | --- |
| `train_dimers.py` | AP2, DR2, RD, LF |
| `train_trimers.py` | AP2, AP3, DR2, DR3, RD, LF |
| `train_tetramers.py` | AP2, AP3, AP4, DR2, DR3, DR4, RD, LF |

The named scripts add DC as the last output by default. Pass `--no-dc` to train or predict the targets listed in the table alone. For a full run, pass `--data-root` (or four state-specific roots for classification) and `--out`. With user data the default split is 80% training, 5% validation, 10% calibration and 5% test. The ten-graph demo uses 4/2/3/1 and 75% nominal coverage to produce finite intervals.

```bash
python scripts/train_tetramers.py --data-root /data/tetramers --out runs/tetramer_dc --device cpu
python scripts/predict_tetramers.py --data-root /data/experiment \
  --checkpoint runs/tetramer_dc/best_checkpoint.pt \
  --diagnostics runs/tetramer_dc/regression_diagnostics.npz \
  --out runs/tetramer_dc/experiment --device cpu --batch-size 1
```

Regression predictions include an interval for every target and one OOD assessment per graph. The classifier returns calibrated probabilities for monomers, dimers, trimers and tetramers, a prediction set and a graph OOD assessment. Add `--labels` to evaluate known external targets. [Training, fine-tuning, split settings and output guide](docs/calibrated-workflows.md)

- [Training notebook](notebooks/DeepFISIK_training.ipynb) runs classification first, then regression for the selected state and DC option.
- [Classification evaluation](notebooks/DeepFISIK_classification_evaluation.ipynb) and [regression evaluation](notebooks/DeepFISIK_regression_evaluation.ipynb) analyze held-out or external predictions.
- [Experimental comparison](notebooks/predictInteractionsExperiment_uncertainty.ipynb) runs both tasks on two datasets and saves classification plots, property histograms and interval figures.

## Installation

### Clone the repository

```bash
git clone https://github.com/khainguyen20/DeepFISIK.git
cd DeepFISIK
```

### Create the conda environment

```bash
conda env create -f environment.yml
conda activate deepfisik
```

### Install Deep-FISIK

```bash
python -m pip install --no-deps -e .
```

The conda environment installs the pinned graph dependencies. If you already have your training environment, activate it before the editable install. Verify the entry points with

```bash
python -c "import deepfisik"
deepfisik-calibrated --help
```

---

## Data, models and outputs

The processed-graph reader expects a dataset root containing `processed/data_<integer>.pt`. Use `--test-files` for the `data_test_<integer>.pt` prefix. A training run writes `training_history.csv`, `splits.json`, `best_checkpoint.pt`, a task-specific diagnostics NPZ, `test_predictions.csv` and `test_metrics.csv`. External prediction writes `input_predictions.csv`. [Dataset layout and label conventions](Datasets/README.md)

### Bundled pretrained models

Use the historical point-prediction entry point for the supplied weights. Newly trained and previously calibrated models use the matching checkpoint and diagnostics together. [Bundled checkpoint inventory](models/README.md)

```bash
deepfisik-legacy-predict classification --device cpu
deepfisik-legacy-predict interactions --model tetramer --device cpu
```

### CPU workflow checks

After the editable install, run the seven end-to-end checks from the checkout. Each trains on the bundled graphs for one epoch, then checks labeled and unlabeled predictions for an independent input.

```bash
python -m unittest discover -s tests -p test_public_workflows.py -v
```

## Citation

If you use Deep-FISIK in your research, please cite:

```text
Citation information will be added upon publication.
```

---

## License

Deep-FISIK is distributed under the [GNU General Public License](LICENSE).
