# Contributing to DeepFISIK

Please [open an issue](https://github.com/khainguyen20/DeepFISIK/issues) for a reproducible problem or proposed change. For bugs, include the software version or commit, operating system, Python and PyTorch versions, selected device, command and expected result. Use the public example data where possible. Remove credentials, user-specific paths and unpublished results.

## Work locally

Follow [installation](docs/installation.md), then run these checks from the checkout with the environment active.

```bash
deepfisik doctor
python -m unittest discover -s tests -v
deepfisik demo
```

The tests use CPU and temporary files. For changes to tutorials, execute the [notebooks](notebooks/README.md) in fresh kernels. Clear generated notebook outputs before committing. For changes to model inputs, include a check that training and prediction use compatible settings. Keep example data small and exclude trained parameters and generated research outputs.

## Where to look

| Folder under [`src/deepfisik`](src/deepfisik) | Contents |
| --- | --- |
| [`commands`](src/deepfisik/commands) | Public commands and the CPU demo |
| [`data`](src/deepfisik/data) | Graphs, labels, split membership and mixed training data |
| [`models`](src/deepfisik/models) | The classifier and configurable regressor architecture definitions |
| [`training`](src/deepfisik/training) and [`losses`](src/deepfisik/losses) | Optimization and loss functions |
| [`inference`](src/deepfisik/inference) and [`diagnostics`](src/deepfisik/diagnostics) | Prediction, calibration and uncertainty |
| [`parallel`](src/deepfisik/parallel) | Distributed execution and recovery |
| [`examples`](src/deepfisik/examples) | Small CSV inputs included with the package |

The [tests](tests) cover data preparation, target conversion, optimizer workflows, diagnostics, replay and CPU prediction. To rerun only the public command checks, use `python -m unittest discover -s tests -p test_public_workflows.py -v`.
