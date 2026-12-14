# Datasets

## Simulation Generation

The synthetic datasets used to train and evaluate Deep-FISIK are generated in a framework described in:

**Guerrero, J., Malik, Z., Bilal, F., Jana, S., Dasgupta, A., and Jaqaman, K.**

*Inference of VEGFR2 dimerization kinetics on the cell surface by integrating single-molecule imaging and mathematical modeling* (bioRxiv, 2025).

**de Oliveira, L., Jaqaman, K.**

*FISIK: Framework for the Inference of In Situ Interaction Kinetics from Single-Molecule Imaging Data* 
(Biophysical Journal, 2019).

The framework combines:

* stochastic simulation of receptor diffusion and interactions
* synthetic single-molecule imaging trajectories
* parameter inference from single-molecule imaging data

In Deep-FISIK, simulated trajectories are exported as CSV files and converted into graph datasets using the graph-generation utilities contained in:

```text
src/deepfisik/data/
```

The resulting graphs are stored as PyTorch Geometric `.pt` files and used for both classification and interaction-parameter inference.

For complete details regarding the biological system, simulation assumptions, stochastic modeling framework, and kinetic inference methodology, please refer to the original publication:

https://www.biorxiv.org/content/10.1101/2025.06.03.657760v1

https://www.cell.com/biophysj/fulltext/S0006-3495(18)32822-4

https://github.com/kjaqaman/FISIK


---

## Raw CSV Format

Each row corresponds to a single particle detection. The columns below describe the simulation CSVs used to build the bundled graphs. The training notebook reads the processed PyTorch Geometric files directly.

### Required Columns

| Column                  | Description                  |
| ----------------------- | ---------------------------- |
| Frame                   | Frame number                 |
| X                       | X coordinate                 |
| Y                       | Y coordinate                 |
| Intensity               | Detection intensity          |
| Diffusion Coefficient   | Diffusion coefficient (DC)   |
| Receptor Density        | Receptor density (RD)        |
| AP2                     | Association probability (AP2)|
| DR2                     | Dissociation rate (DR2)      |
| Labeled Fraction        | Labeled fraction (LF)        |

### Additional Columns

#### Trimers

| Column |
| ------ |
| AP3    |
| DR3    |

#### Tetramers

| Column |
| ------ |
| AP3    |
| DR3    |
| AP4    |
| DR4    |

---

## Graph Generation

Graphs are generated using the graph-construction functions located in:

```text
src/deepfisik/data/
```

For each pair of consecutive frames:

1. Molecules are treated as graph nodes.
2. Pairwise distances are computed between detections in neighboring frames.
3. Edges are created between detections separated by less than a specified radius threshold.
4. Edge features are computed from:

   * spatial distance
   * intensity difference
5. The graph is trimmed to retain the most relevant connections.

---

## Graph Features

### Node Features

```text
[X, Y, Intensity]
```

### Edge Features

```text
[Distance, Intensity Difference]
```

### Graph Labels

| Simulation graphs | Association fields | Dissociation fields | Other stored parameters |
| --- | --- | --- | --- |
| Monomer and dimer | `AP2` | `DR2` | `RD`, `LF`, `DC` |
| Trimer | `AP2`, `AP3` | `DR2`, `DR3` | `RD`, `LF`, `DC` |
| Tetramer | `AP2`, `AP3`, `AP4` | `DR2`, `DR3`, `DR4` | `RD`, `LF`, `DC` |

**Classification.** The four class-specific folders supply the labels 0 (monomer), 1 (dimer), 2 (trimer), and 3 (tetramer). A single mixed training folder supplies the class through each graph's `oligoLabel`. The classifier discards the kinetic labels before batching.

**Regression.** Each state uses all its numbered association and dissociation fields from the table, plus `RD` and `LF`. A DC-enabled regressor also needs `DC` for training or labeled evaluation. The calibrated dimer reader accepts older `AP`/`DR` and `AP1`/`DR1` fields in memory, giving `AP2`/`DR2` priority. Both calibrated tasks can predict on experimental graphs with unknown labels.

---

## Output Format

Processed graphs are stored as PyTorch Geometric data objects:

```python
Data(
    x=x,
    edge_index=edge_index,
    edge_attr=edge_attr,
)
```

and saved as:

```text
processed/
├── data_0.pt
├── data_1.pt
├── data_2.pt
└── ...
```

---

## Folder Structure

The notebook uses the four `Datasets/Images/` folders for classification and reuses `Images/DimerDataset` for regression. In full-data mode, set `CLASS_ROOTS` for the classifier and `REGRESSION_ROOT` for the dimer regressor. Each root points to the directory containing `processed/`. [Training notebook](../notebooks/DeepFISIK_training.ipynb)

The experimental comparison uses `Datasets/experimental/condition_a` for WT and `Datasets/experimental/condition_b` for truncated. To use existing folders, set each condition's `data_root` to the directory containing `processed/` in the notebook's shared `DATASETS` settings. [Experimental comparison notebook](../notebooks/predictInteractionsExperiment_uncertainty.ipynb)

### Classification Datasets

```text
Datasets/
└── Images/
    ├── MonomerDataset/
    ├── DimerDataset/
    ├── TrimerDataset/
    └── TetramerDataset/
```

### Regression Datasets

```text
Datasets/
└── PureSimulations/
    ├── DimerDataset/
    ├── TrimerDataset/
    └── TetramerDataset/
```

---

## Loading a Dataset

```python
from deepfisik.calibrated.common.datasetInteractionsReadAll import SMI

dataset = SMI(root="Datasets/Images/DimerDataset")
graph = dataset[0]
```

This reader discovers `processed/data_<integer>.pt` files in numeric order. For `data_test_<integer>.pt` files, pass `test=True` to the reader or `--test-files` on the command line. In the full-data notebook, the classifier samples 5,000 graphs per state before splitting. Dimer regression uses all matching graphs in its root.

