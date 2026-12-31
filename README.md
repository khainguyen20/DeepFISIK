# DeepFISIK

**Work in progress · Research preview**

DeepFISIK turns single-molecule detections into graphs. It can classify the oligomer state of a movie or estimate interaction parameters under a chosen oligomer model.

**DeepFISIK preprint** · Khai Nguyen and Khuloud Jaqaman (2026). [Graph neural network modeling of receptor interaction kinetics from single-molecule imaging data](https://doi.org/10.64898/2026.07.08.737174). *bioRxiv*.

> Both the classifier and the dimer regressor are being validated. **No pretrained weights are included.** The CPU demo trains small models from scratch. Its predictions illustrate the file formats and have no scientific interpretation.

**Use your preferred spot detector.** DeepFISIK accepts detections from Spotiflow or any other algorithm that can supply [one CSV row per spot](docs/data.md#choose-a-spot-detector) with `Frame`, `X`, `Y` and `Intensity`. No particle tracking is required.

[Try the demo](#try-the-demo) · [Use your own data](docs/data.md) · [Open the notebooks](notebooks/README.md) · [Browse all guides](docs/README.md)

![A detection table becomes one graph per movie. Two independent tasks can use that graph, classification and regression.](docs/workflow.svg)

| Your question | Task | Output for each movie or crop |
| --- | --- | --- |
| Which oligomer state best describes these detections? | [Classification](docs/classification.md) | Probabilities for monomer, dimer, trimer and tetramer, plus a set of plausible classes |
| Assuming a dimer model, what are the interaction parameters? | [Dimer regression](docs/regression.md) | Association probability (AP2), dissociation rate (DR2), receptor density (RD) and labeled fraction (LF), with prediction intervals |

Choose the task that matches your question. The classifier does not automatically select a regressor. Diffusion coefficient (DC) is excluded from the regression targets. For other interaction models, see [training a trimer or tetramer regressor](docs/higher-order.md).

## Try the demo

Use a terminal with Git and Conda on Linux. For other setups, see [installation with pip or an NVIDIA GPU](docs/installation.md).

```bash
git clone --depth 1 https://github.com/khainguyen20/DeepFISIK.git
cd DeepFISIK
conda env create -f environment-cpu.yml
conda activate deepfisik-cpu
python -m pip install -e .
deepfisik doctor
deepfisik demo
```

The demo converts [40 short movie excerpts](src/deepfisik/examples) into graphs, trains both tasks for one epoch and predicts on a separate [unlabeled movie](src/deepfisik/examples/unlabeled.csv). It requires no GPU, trained model download or access to a cluster.

Open these two files from the first run in a spreadsheet.

| File | Look for |
| --- | --- |
| [`runs/demo/classification/example/input_predictions.csv`](docs/classification.md#read-a-prediction) | `predicted_label`, the four `probability_` columns and `prediction_set` |
| [`runs/demo/regression/example/input_predictions.csv`](docs/regression.md#read-a-prediction) | `AP2_prediction`, `DR2_prediction`, `RD_prediction`, `LF_prediction` and their bounds |

Look at `review_required` in both tables. A flag helps you spot a result that needs investigation. A clear flag cannot establish accuracy. Held-out results are in each task's `test_predictions.csv`. Repeat runs use new folders such as `runs/demo-2`.

## Simulate training movies

If you need to generate labeled movies, start with the [FISIK simulation instructions and references](docs/data.md#simulation-setup-and-references). [de Oliveira and Jaqaman (2019)](https://doi.org/10.1016/j.bpj.2019.07.050) describe the original FISIK framework. [Jaime Guerrero and colleagues (2026)](https://doi.org/10.1016/j.bpj.2026.06.025) show how they used it to study VEGFR2 dimerization.

## Work with your data

1. [Prepare a CSV](docs/data.md) with one row per detection and the columns `Frame,X,Y,Intensity`. Add `Movie` for multiple movies and `SourceID` for crops from the same simulation.
2. Train the [four-class classifier](docs/classification.md) or [dimer regressor](docs/regression.md) on labeled simulations. You can also [fine-tune an existing checkpoint](docs/fine-tuning.md).
3. [Predict on independent movies](docs/prediction.md). You can train on a GPU and use the resulting checkpoint and diagnostics on a CPU.
4. [Review uncertainty and validation results](docs/validation.md) before interpreting a prediction.

For a guided walkthrough, start with [the first notebook](notebooks/01_quickstart.ipynb). If something goes wrong, see [troubleshooting](docs/troubleshooting.md) or run `deepfisik --help`.

## Project information

Developed by the Jaqaman Lab at UT Southwestern. See [software citation](CITATION.cff), [background and example sources](docs/data.md#example-data-and-background), [contributing and tests](CONTRIBUTING.md) and the [GNU General Public License](LICENSE).

## How to cite DeepFISIK

If you use DeepFISIK in your research, please cite our preprint and report the software version or commit you used. See [CITATION.cff](CITATION.cff) for the software citation.

Nguyen, K., & Jaqaman, K. (2026). Graph neural network modeling of receptor interaction kinetics from single-molecule imaging data. *bioRxiv* [Preprint]. [https://doi.org/10.64898/2026.07.08.737174](https://doi.org/10.64898/2026.07.08.737174)

### BibTeX

```bibtex
@article{NguyenJaqaman2026DeepFISIK,
  author  = {Nguyen, Khai and Jaqaman, Khuloud},
  title   = {Graph neural network modeling of receptor interaction kinetics from single-molecule imaging data},
  journal = {bioRxiv},
  year    = {2026},
  note    = {Preprint},
  doi     = {10.64898/2026.07.08.737174},
  url     = {https://doi.org/10.64898/2026.07.08.737174}
}
```
