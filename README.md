# Deep-FISIK

Deep-FISIK is a graph neural network framework for estimating molecular interaction parameters from single-molecule imaging data. The repository contains classification models for oligomer-state prediction and regression models for estimating interaction kinetics from simulated and experimental data.

## Classification and dimer regression with uncertainty

Use `deepfisik-calibrated` to train a four-class oligomer classifier or a dimer regressor with four outputs (AP2, DR2, RD, LF) or five outputs (including DC). Each run saves a model and its calibration file. Predictions on experimental graphs include calibrated class probabilities or regression intervals, plus an out-of-distribution (OOD) warning.

The training notebook starts with a two-epoch CPU example. For your own simulations, set `USE_EXAMPLE_DATA = False` and edit the dataset paths. Classification runs first. Dimer regression includes DC by default. Set `WITH_DC = False` for four-property regression. [Open the training notebook](notebooks/DeepFISIK_training.ipynb)

- [Training, fine-tuning, external prediction and output guide](docs/calibrated-workflows.md)
- [Classification evaluation](notebooks/DeepFISIK_classification_evaluation.ipynb) and [regression evaluation](notebooks/DeepFISIK_regression_evaluation.ipynb)
- [WT versus truncated experimental comparison](notebooks/predictInteractionsExperiment_uncertainty.ipynb), with classification first and five-property histograms and intervals next

---

## Features

* Maximum oligomer system classification (monomer, dimer, trimer, tetramer)
* SMI parameter estimation
* Dimer, trimer, and tetramer regression models
* Training and inference pipelines
* Pretrained checkpoints
* Support for both labeled and unlabeled datasets

---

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

## Repository Structure

```text
Deep-FISIK/
├── Datasets/
│   ├── Images/
│   │   ├── MonomerDataset/
│   │   ├── DimerDataset/
│   │   ├── TrimerDataset/
│   │   └── TetramerDataset/
│   │
│   └── PureSimulations/
│       ├── MonomerDataset/
│       ├── DimerDataset/
│       ├── TrimerDataset/
│       └── TetramerDataset/
│
├── models/
├── notebooks/
├── docs/
├── scripts/
├── src/
├── requirements.txt
├── environment.yml
└── pyproject.toml
```

---

## Datasets

The bundled graphs are under `Datasets/`. For your own graphs, point the notebook or command-line options to each directory containing `processed/`. [Dataset layout and label conventions](Datasets/README.md)

### Classification datasets

```text
Datasets/
└── Images/
    ├── MonomerDataset/
    ├── DimerDataset/
    ├── TrimerDataset/
    └── TetramerDataset/
```

### Interaction datasets

```text
Datasets/
└── PureSimulations/
    ├── MonomerDataset/
    ├── DimerDataset/
    ├── TrimerDataset/
    └── TetramerDataset/
```

---

## Training with the original scripts

### Classification

```bash
python scripts/train_classification.py
```

### Dimer regression

```bash
python scripts/train_dimers.py
```

### Trimer regression

```bash
python scripts/train_trimers.py
```

### Tetramer regression

```bash
python scripts/train_tetramers.py
```

Custom datasets can be specified using:

```bash
python scripts/train_dimers.py \
    --dataset-roots path/to/dataset1 path/to/dataset2
```

Multiple datasets are automatically concatenated.

---

## Inference with the original scripts

### Classification

```bash
python scripts/predict_classification.py
```

### Dimer

```bash
python scripts/predict_dimers.py
```

### Trimer

```bash
python scripts/predict_trimers.py
```

### Tetramer

```bash
python scripts/predict_tetramers.py
```

### Using a custom checkpoint

```bash
python scripts/predict_tetramers.py \
    --checkpoint checkpoints/my_model.pt
```

---

## Pretrained Models

Pretrained models are provided in:

```text
models/
├── Images/
└── PureSimulations/
```

Use these bundled checkpoints with the original inference scripts above. The calibrated workflows use a trained `best_checkpoint.pt` and its matching diagnostics. [Checkpoint files for each workflow](models/README.md)

---

## Outputs

The original training scripts write their outputs under the following directories. Calibrated runs write their model, split manifest, diagnostics, loss history and held-out predictions directly under the chosen `--out` directory.

```text
runs/
├── parameters/
├── results/
├── checkpoints/
└── finalModel/
```

---

## Citation

If you use Deep-FISIK in your research, please cite:

```text
Citation information will be added upon publication.
```

---

## License

Deep-FISIK is distributed under the [GNU General Public License](LICENSE).
