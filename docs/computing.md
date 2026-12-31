# CPU, GPU and recovery

[All guides](README.md) · [Installation](installation.md) · [Move a model to CPU](prediction.md)

## One workflow on different hardware

Use the same data preparation, model choices and output formats on both devices. Only the environment and device selection change. Run `deepfisik doctor` inside the environment and on the machine you plan to use.

| Option | Behavior |
| --- | --- |
| `--device auto` | Default for training and prediction. Use CUDA when available, otherwise CPU. |
| `--device cpu` | Force CPU execution, including with a GPU-trained checkpoint. |
| `--device cuda` | Request an NVIDIA GPU. An unavailable GPU produces an error. |

`deepfisik prepare` and the demo run on CPU. Model training, fine-tuning and prediction accept a device choice. The demo uses small settings. For normal training, monitor memory usage and adjust `--batch-size` for your graph sizes. `--num-workers` is the number of data loader worker processes per training process. It defaults to zero. Start small on shared filesystems.

## One GPU

For example, train the classifier and the regressor using the folders from the [classification](classification.md) and [dimer](regression.md) guides. These are independent runs.

```bash
deepfisik classification train --device cuda --data-root data-local/classes --out runs/class-gpu
deepfisik regression train --device cuda --data-root data-local/dimer --out runs/dimer-gpu
```

Inference can use the same files with [`--device cpu`](prediction.md). Small floating-point differences across hardware and library versions are possible.

## Multiple GPUs on one machine

After allocating two visible GPUs on one machine, launch one process per device. The following commands demonstrate each task separately.

```bash
torchrun --standalone --nproc-per-node=2 --module deepfisik classification train --device cuda --data-root data-local/classes --out runs/class-two-gpus
torchrun --standalone --nproc-per-node=2 --module deepfisik regression train --device cuda --data-root data-local/dimer --out runs/dimer-two-gpus
```

This uses PyTorch distributed data parallel training on one node. The training sampler splits each optimizer update across the workers. The intended number of graphs per full update is `--batch-size` multiplied by `--accumulation-steps`. For instance, `--batch-size 25 --accumulation-steps 4` gives 100 graphs per full update. Do not multiply this by the GPU count. Run preparation, cache creation and integrated gradient explanations with one process.

## Resume an interrupted run

Rerun the original `train` or `finetune` command with `--resume` and the same output directory. For example, if the first command below is interrupted, use the second.

```bash
deepfisik regression train --data-root data-local/dimer --out runs/dimer-long
deepfisik regression train --data-root data-local/dimer --out runs/dimer-long --resume
```

- Wait until the previous process has stopped. Keep `recovery.json`, `splits.json`, `latest_checkpoint.pt`, `best_checkpoint.pt` and any recorded settings in place.
- Recovery reads the last committed state. Work after that boundary can be repeated. The software checks settings, input files and split membership. Use trusted local training state.
- A completed run has `run_complete.json`. To adapt a completed run, use [fine-tuning](fine-tuning.md) and a new folder. For prediction use the best checkpoint and its diagnostics.
