# DeepFISIK guides

[Project home](../README.md) · [Example notebooks](../notebooks/README.md)

## Start here

| Goal | Guide |
| --- | --- |
| Install the package and check your device | [CPU and GPU installation](installation.md) |
| See both tasks on sample movies | [Run the demo](../README.md#try-the-demo) or [open the walkthrough](../notebooks/01_quickstart.ipynb) |
| Generate simulated movies for training | [FISIK simulation instructions and papers](data.md#simulation-setup-and-references) |
| Convert detections into graphs or look up a column | [Data and terminology](data.md) |
| Use a trained model on a new movie, including on CPU | [Prediction](prediction.md) |
| Interpret probabilities, bounds and review flags | [Validation and uncertainty](validation.md) |
| Resolve a failed command | [Troubleshooting](troubleshooting.md) |

## Train on simulations

- [Classify monomers, dimers, trimers and tetramers](classification.md)
- [Estimate dimer interaction parameters](regression.md)
- [Train a separate trimer or tetramer regressor](higher-order.md)
- [Fine-tune with new simulations and optionally mix in earlier dimer training data](fine-tuning.md)
- [Scale to several GPUs or resume an interrupted run](computing.md)

## Updating an existing checkout

The command line now starts with `deepfisik`. Use `deepfisik classification` for the original four-class workflow and `deepfisik regression` for the four-output dimer workflow with plateau scheduling. Use `--state` for higher orders. Keep each run's checkpoint, diagnostics and split file together. Check a dimer checkpoint's [LF scaling](regression.md#target-scaling) before reuse.

The [previous source snapshot](https://github.com/khainguyen20/DeepFISIK/tree/da7065cf76ed1b095861c7fce23e561addb8e7de) preserves earlier scripts for reproducibility. It is separate from this research preview. See [contributing](../CONTRIBUTING.md) for the current code layout.
