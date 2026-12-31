# Troubleshooting

[All guides](README.md) · [Installation](installation.md)

Start with `deepfisik doctor`. It reports the Python executable, library versions, visible GPUs and whether an example graph can be built. To see options for one task, use `deepfisik regression train --help` or `deepfisik classification predict --help`.

## Installation and hardware

| Symptom | What to check |
| --- | --- |
| `deepfisik` command missing | Activate the intended environment. Run `python -m pip install -e .` from the repository root. Try `python -m deepfisik doctor`. |
| Missing PyTorch or PyTorch Geometric | Check that `python -m pip --version` uses the same Python installation as the active environment. Revisit [installation](installation.md). |
| CUDA is unavailable | CPU prediction works with a GPU-trained model. Use `--device cpu`. For GPU work, check the GPU allocation and that you installed the GPU environment. |
| Out of memory | Reduce `--batch-size`. Start prediction with 1. For training see [gradient accumulation](computing.md#multiple-gpus-on-one-machine). |
| Notebook cannot import the package | Select a kernel in the environment where you installed the [notebook extras](installation.md#optional-notebooks). |

## Input and results

| Symptom | What to check |
| --- | --- |
| No edges or zero coordinate range | Inspect the frame IDs, X/Y variation, pixel size and search radius. Each movie needs links between at least two observed frames. |
| Cannot find graph files | Point `--data-root` to the parent of `processed/`. For classification training, use the parent of the four class folders. |
| Missing targets | Prepare labeled regressions with the correct `--state`. For unknown movies leave out `--labels` at prediction. |
| Preprocessing mismatch | Use the pixel size, radius, intensity units and graph features used for training. Avoid editing metadata to bypass the check. |
| Too few groups or neighbors | Use more independent simulations. For the bundled excerpts run `deepfisik demo`. See [split requirements](validation.md#the-four-splits). |
| Input appeared in training | Use the run's `test_predictions.csv` for its held-out predictions. Use independent movies for new predictions. |
| Incompatible checkpoint or diagnostics | Confirm the task and state and use both files from the same run. Check the [dimer scaling](regression.md#target-scaling). |
| Existing output folder | Choose a new directory. For interrupted training only, use [resume](computing.md#resume-an-interrupted-run). |
| Infinite bounds or implausible numbers | Check calibration size, input units, model fit and review flags. The small demo can produce impossible estimates. |

If the problem persists, [open an issue](https://github.com/khainguyen20/DeepFISIK/issues) with the failing command, relevant package versions, operating system and a minimal reproducible example. Remove private paths, credentials and unpublished data.
