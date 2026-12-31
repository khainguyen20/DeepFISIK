# Prepare your detections

[All guides](README.md) · [Classification](classification.md) · [Regression](regression.md)

DeepFISIK creates one graph per movie or crop from a **detection table**. You do not need track IDs.

## Choose a spot detector

You can use Spotiflow or any other spot detection algorithm. Export one row per detected spot per frame and map the output to the [required columns](#columns-and-units). If your detector reports only positions and confidence scores, measure spot intensity from the images using the same method and units used for training. A confidence score cannot substitute for `Intensity`.

When possible, use the same detector and settings for simulated training movies and experimental movies. Differences in detection sensitivity, localization accuracy and intensity estimates can change the graphs and affect predictions. If you switch detectors or settings, process the same held-out simulations with both and [compare predictions against known ground truth](validation.md#files-to-inspect) before interpreting experimental results.

## Small unlabeled example

Save this as `detections.csv`, or use the [included example](../src/deepfisik/examples/unlabeled.csv). The column names are case sensitive.

```csv
Frame,X,Y,Intensity
0,10.2,8.1,0.0020
0,15.3,9.7,0.0042
1,10.5,8.3,0.0022
1,15.0,10.0,0.0043
```

```bash
deepfisik prepare --input detections.csv --out data-local/unknown
```

Check for `data-local/unknown/processed/data_0.pt`. The command also writes `dataset.json` with counts and an input fingerprint, `graph_summary/preprocessing.json` with the graph settings and `simulation_id_mapping.csv` with the parent of each movie.

## Columns and units

| Column | What to supply |
| --- | --- |
| `Frame` | Nonnegative integer index. Include at least two observed frames per movie. |
| `X`, `Y` | Spot coordinates in pixels. Both axes must vary within the movie. |
| `Intensity` | Finite intensity in the same units as the single-emitter scale used for training. |
| `Movie` | Nonnegative integer ID for each independent movie or crop. Omit only for a single movie. |
| `SourceID` | Nonnegative integer parent simulation ID. Give sibling crops different `Movie` IDs and the same `SourceID`. If omitted, each movie is treated as independent. |

For example, use `Movie` 30 and 31 with `SourceID` 8 for two crops from simulation 8. Supply one parent per movie. Keep the original mapping with the graphs so sibling crops remain in one training or evaluation split. A model produces one prediction per crop. Treating sibling crops as independent replicates can inflate precision.

## Labeled simulations

If you need to generate movies first, see [simulation setup and references](#simulation-setup-and-references).

For classification, make one CSV per oligomer state. The [class folder](classification.md#prepare-four-classes) supplies the class label. For regression, repeat every ground truth value on **every detection row** of its movie and pass `--state`. These values must be finite, nonnegative and constant within each movie.

| Target | Meaning | Unit or range |
| --- | --- | --- |
| `AP2` | Association probability for dimer formation | 0 to 1 |
| `DR2` | Dimer dissociation rate | Per second |
| `RD` | Receptor density | Same area units as the training data, typically receptors per µm² |
| `LF` | Fraction of receptors labeled | 0 to 1, e.g. 0.05 for 5% |
| `AP3`, `DR3`, `AP4`, `DR4` | Additional interaction steps for [higher orders](higher-order.md) | Same conventions as AP2 and DR2 |

[Inspect a dimer CSV](../src/deepfisik/examples/dimer.csv). For a labeled dimer table, run

```bash
deepfisik prepare --input dimers.csv --state dimer --out data-local/dimer
```

Omit `--state` for unlabeled inputs and classification-only graphs. This keeps only the detection features. For both tasks the model inputs exclude the regression targets, diffusion coefficient and any saved class label. A graph prepared with regression targets can also be used in the appropriate class folder.

## Match the acquisition settings

The defaults are `--pixel-size-um 0.081`, `--radius-um 1.5` and `--imean 0.0022`. The last value is the intensity scale of one emitter. Check these against your imaging and simulation settings. Use matching values for all classes and for later inference. The software checks recorded settings when available. It cannot infer the units from a CSV.

The [graph builder](../src/deepfisik/data/graphs.py) sorts detections by frame. It connects successive **observed** frames, including across gaps. For each frame pair it takes the union of the three nearest neighbors in both search directions strictly inside the radius. All resulting edges point forward in time. Inspect gaps before analysis. The program does not reconstruct missing frames.

- Each node stores X, Y and per-movie min-max intensity. The default model transform scales X and Y to the unit interval per movie.
- Each edge stores distance divided by the radius and three Gaussian scores for intensity decrease, no change and increase. The scores use the original intensities. See [the graph notebook](../notebooks/01_quickstart.ipynb) for a visual example.
- The regression interval is set at training time. If simulation steps are 0.01 seconds and every tenth step is recorded, set `--time-step 0.1`. Preparing a CSV does not subsample it.

## Existing graphs

Pass the parent of `processed/` as `--data-root`. Graph files are named `data_<Movie>.pt`. Expect tensors `x`, `edge_index` and `edge_attr`, with scalar targets for labeled regression graphs. Classifiers use only the features. Use only trusted graph and checkpoint files. Keep original graphs and mapping files intact.

For existing pipeline outputs the loader reads `simulation_id_mapping.csv`, `crop_manifest.csv` or `groups.csv` when available. If the parent simulation is missing from a cropped dataset, supply `--group-csv` with `dataset_index,group_id`. Indices are zero-based positions in the selected dataset, in numeric movie order within each class. For classification use monomer, dimer, trimer, tetramer order and give unrelated parents distinct IDs across classes.

## Example data and background

The four [labeled CSVs](../src/deepfisik/examples) contain short excerpts from ten previously published example movies per class in the [earlier image dataset](https://github.com/khainguyen20/DeepFISIK/tree/da7065cf76ed1b095861c7fce23e561addb8e7de/Datasets/Images). Only the first four observed frames of each movie are used. The unlabeled table is a small hand-written illustration. These files are intended for learning the interface and testing the software.

## Simulation setup and references

The [FISIK repository](https://github.com/kjaqaman/FISIK) provides the MATLAB simulation code. DeepFISIK starts with a detection table. If you already have detections, you can skip simulation.

1. Open the [FISIK instructions (PDF)](https://github.com/kjaqaman/FISIK/blob/master/HowTo_FISIK.pdf). Pages 1–2 cover installation and the first two steps. Step 1 simulates molecular motion, interactions and labeling. Step 2 generates synthetic movies from the labeled trajectories.
2. [Detect spots](#choose-a-spot-detector) in the synthetic movies and export the [required CSV columns](#columns-and-units). Keep each movie's [ground truth](#labeled-simulations) and the parent simulation ID for any crops.

Please cite the papers relevant to the simulation methods you use. Cite [DeepFISIK](../CITATION.cff) separately for the software.

### Original FISIK framework

de Oliveira, L. R., & Jaqaman, K. (2019). [FISIK: Framework for the Inference of In Situ Interaction Kinetics from Single-Molecule Imaging Data](https://pmc.ncbi.nlm.nih.gov/articles/PMC6818184/). *Biophysical Journal, 117*(6), 1012–1028. [DOI 10.1016/j.bpj.2019.07.050](https://doi.org/10.1016/j.bpj.2019.07.050)

Start with [Figure 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC6818184/#fig1) for the workflow. The [stochastic model section](https://pmc.ncbi.nlm.nih.gov/articles/PMC6818184/#sec3.2) explains how the simulations represent diffusion, interactions and partial labeling.

### VEGFR2 dimerization example

Guerrero, J., Malik, Z., Bilal, F., Jana, S., Dasgupta, A., & Jaqaman, K. (2026). [VEGFR2 dimerization kinetics on the cell surface determined by microscopy and mathematical modeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC13384206/). *Biophysical Journal, 125*(14), 3766–3786. [DOI 10.1016/j.bpj.2026.06.025](https://doi.org/10.1016/j.bpj.2026.06.025)

Go directly to the [VEGFR2 simulation settings](https://pmc.ncbi.nlm.nih.gov/articles/PMC13384206/#sec4.12) or [synthetic movie generation](https://pmc.ncbi.nlm.nih.gov/articles/PMC13384206/#sec4.13). Figure S6 in [Supplementary Document S1](https://pmc.ncbi.nlm.nih.gov/articles/PMC13384206/#mmc1) illustrates the workflow. This is the published version of the 2025 preprint cited in the FISIK instructions.
