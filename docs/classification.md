# Classify oligomer states

[All guides](README.md) · [Prepare data](data.md) · [Prediction on CPU](prediction.md)

The classifier predicts one of four oligomer states for each movie or crop. It uses the original graph classifier with Gaussian intensity edge features. For a working example, run `deepfisik demo` and open [the classification notebook](../notebooks/02_classification.ipynb).

## Prepare four classes

Create one detection CSV per class with a unique `Movie` ID within that class. Add `SourceID` for sibling crops. The commands below assume your detection files are named `monomers.csv`, `dimers.csv`, `trimers.csv` and `tetramers.csv`.

```bash
deepfisik prepare --input monomers.csv --out data-local/classes/monomer
deepfisik prepare --input dimers.csv --out data-local/classes/dimer
deepfisik prepare --input trimers.csv --out data-local/classes/trimer
deepfisik prepare --input tetramers.csv --out data-local/classes/tetramer
```

The order is fixed. The folder determines the class label. Stored kinetic labels, diffusion coefficient, RD, LF and saved class labels are excluded from classifier input. The reader leaves source files intact. The three node features and four edge features are described in [graph construction](data.md#match-the-acquisition-settings).

| Folder | Class ID | Probability column |
| --- | --- | --- |
| `monomer` | 0 | `probability_monomers` |
| `dimer` | 1 | `probability_dimers` |
| `trimer` | 2 | `probability_trimers` |
| `tetramer` | 3 | `probability_tetramers` |

## Train

Use enough independent simulations in every class for [all four splits](validation.md#the-four-splits). The short excerpts in the repository require the smaller settings used by `deepfisik demo`.

```bash
deepfisik classification train --data-root data-local/classes --out runs/classifier
```

- The default selects up to 5,000 movies per class in numeric ID order. To use more, set `--limit` to the desired upper bound per class. Check for correlations between IDs and simulation settings.
- X and Y are min-max scaled per movie by default. Use matching pixel size, radius and intensity settings at preparation and training. For an existing classifier, the saved settings are restored at prediction.
- For four separate folders, replace `--data-root data-local/classes` with `--monomer-root PATH1 --dimer-root PATH2 --trimer-root PATH3 --tetramer-root PATH4`. If using per-movie CSVs named `raw/graph_<ID>.csv`, select `--raw`. The default uses `processed/` if present in every folder.
- Training saves `best_checkpoint.pt`, `classification_diagnostics.npz`, `splits.json` and test results. Inspect `test_confusion.csv` for classes the model confuses and `test_reliability.csv` for confidence versus accuracy.

## Read a prediction

[Run prediction](prediction.md) and open `input_predictions.csv`. The largest temperature-calibrated probability determines `predicted_label`. The probabilities sum to one across the four classes. They describe the model's uncertainty about a movie's class. They do not measure the abundance of different molecules within a movie.

The `prediction_set` contains the classes that pass their individual calibration thresholds. The set can be empty, contain several labels or differ from the highest-probability label. Compare it with `predicted_label` and `latent_support`. Check [review flags](validation.md#review-flags) and resolve ambiguous results before choosing any state-specific regression model.

For independently labeled simulations, add `--labels --class-label 1` to evaluate an all-dimer folder. For all four classes supply four explicit roots and `--labels`. Leave both switches out for experimental data with unknown labels.
