# Guided notebooks

[Project home](../README.md) · [Installation](../docs/installation.md) · [All guides](../docs/README.md)

Each notebook runs independently on CPU with the included movie excerpts. No pretrained weights or data downloads are required. The examples illustrate how to use the software. They are too small to evaluate biological performance.

| Open | What you will check |
| --- | --- |
| [01 · Quickstart](01_quickstart.ipynb) | Match CSV detections to nodes and candidate links, then find both prediction tables |
| [02 · Classification](02_classification.ipynb) | Read probabilities and a prediction set, and compare predictions with known classes |
| [03 · Regression](03_regression.ipynb) | Interpret AP2, DR2, RD and LF with their bounds and review flags |
| [04 · Fine-tuning](04_fine_tuning.ipynb) | Combine two disjoint subsets of dimer movies and verify that replay affects only training |

## Run locally

After [installing DeepFISIK](../docs/installation.md), run these commands in the repository root with the environment active.

```bash
python -m pip install -e '.[notebooks]'
python -m jupyter lab
```

Choose the matching Python kernel, open a notebook and select **Run All Cells**. To start over, restart the kernel and run all cells again. Outputs are temporary. To save your results permanently use the [command-line workflow](../README.md#try-the-demo) with an output directory.
