"""Five-output dimer regression with a separate model-selection validation set."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch

from deepfisik.calibrated.with_dc.customLoss import MultiMSE
from deepfisik.calibrated.with_dc.regressionWorkflow import encode_targets, physical_targets, run_model, validate_checkpoint_schema
from deepfisik.calibrated.with_dc.regressionTargets import TARGETS, N_TARGETS, MODEL_VARIANT, TARGET_ENCODING
from deepfisik.calibrated.with_dc.regressionTrainingConfig import finetune_setup, validate_training_options
from deepfisik.calibrated.with_dc.regressionWorkflow import GraphTransform


def _epoch(device, loader, model, time_step, criterion, optimizer=None):
    model.train(optimizer is not None)
    totals = np.zeros(len(TARGETS) + 1, dtype=float)
    n = 0
    with torch.set_grad_enabled(optimizer is not None):
        for data in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            outputs = run_model(model, data, device)
            target = encode_targets(physical_targets(data, device), time_step)
            losses = criterion(list(target.split(1, dim=1)), list(outputs[3:3 + N_TARGETS]))
            if not torch.isfinite(losses[-1]):
                raise ValueError("Nonfinite training/validation loss")
            if optimizer is not None:
                losses[-1].backward()
                optimizer.step()
            count = target.shape[0]
            # Weight by graphs, so the final short batch has the correct weight.
            totals += count * np.array([v.detach().item() for v in (losses[-1], *losses[:-1])])
            n += count
    if not n:
        raise ValueError("Empty training/validation loader")
    return (totals / n).tolist()


def train(device, train_loader, model, time_step, optimizer, criterion):
    return _epoch(device, train_loader, model, time_step, criterion, optimizer)


def test(device, loader, model, time_step, criterion):
    """Historical name retained for callers; use this on validation during fitting."""
    return _epoch(device, loader, model, time_step, criterion)


def train_testDimerComponent(device, train_loader, test_loader, model, time_step,
                            model_params, savePath, date, checkpointFlag=False,
                            edge_col_name=None, learning_rate=.01, e_patience=10,
                            min_acc=.005, n_epochs=500, weight_decay=.01,
                            checkpoint_path=None, run_metadata=None, initial_model=None,
                            lr_scheduler="step", lr_patience=5, lr_factor=.5, min_lr=1e-7):
    """test_loader is VALIDATION, never calibration or final test.

    Uses one selected device even on a multi-GPU host. The previous DataParallel
    branch passed tensors as if they were Data lists and omitted two targets.
    checkpoint_path or initial_model initializes weights only. A fresh optimizer
    and scheduler are always created, and all layers are trainable. For fine-tuning,
    the unmodified starting weights also compete for best validation checkpoint.
    Returns the best validation checkpoint, not the final epoch.
    """
    validate_training_options(learning_rate, weight_decay, n_epochs, e_patience,
                              min_acc, lr_scheduler, lr_patience, lr_factor, min_lr)
    if initial_model is not None and checkpoint_path is not None:
        raise ValueError("Pass either initial_model or checkpoint_path, not both")
    folder = Path(savePath)
    folder.mkdir(parents=True, exist_ok=True)
    is_finetune = initial_model is not None or checkpoint_path is not None
    net = (initial_model if initial_model is not None else model(model_params=model_params)).to(device)
    if checkpointFlag and checkpoint_path is None:
        raise ValueError("checkpointFlag requires an explicit checkpoint_path")
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        validate_checkpoint_schema(ckpt)
        saved_params, _, _ = finetune_setup(ckpt, time_step, GraphTransform().config(),
                                            model_params.get("model_batch_size", [1])[0])
        if any(saved_params.get(key) != value for key, value in model_params.items()
               if key != "model_batch_size"):
            raise ValueError("Model parameters differ from the initialization checkpoint")
        state = ckpt["model_state_dict"]
        if state and all(key.startswith("module.") for key in state):
            state = {key[7:]: value for key, value in state.items()}
        net.load_state_dict(state, strict=True)
        del ckpt, state
    net.requires_grad_(True)
    criterion = MultiMSE().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay, amsgrad=True)
    if lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=lr_factor, patience=lr_patience,
            threshold=min_acc, threshold_mode="abs", min_lr=min_lr)
    elif lr_scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=.4)
    else:
        scheduler = None
    # Convert numpy/pandas scalars to plain JSON-like values for safe torch.load.
    params = {k: [v.item() if hasattr(v, "item") else v for v in model_params[k]]
              for k in model_params}
    best, stale, rows, start = float("inf"), 0, [], time.time()
    checkpoint_file = folder / "best_checkpoint.pt"

    def save_best(epoch, loss):
        torch.save(dict(epoch=epoch, model_state_dict=net.state_dict(),
                        model_variant=MODEL_VARIANT, target_order=list(TARGETS),
                        target_encoding=TARGET_ENCODING, model_params=params,
                        time_step=float(time_step), run_metadata=run_metadata or {},
                        validation_loss=float(loss),
                        selection_source="initial_checkpoint" if epoch == -1 else "training_epoch"),
                   checkpoint_file)

    if is_finetune:
        initial = test(device, test_loader, net, time_step, criterion)
        best = initial[0]
        baseline = dict(validation_loss=best)
        baseline.update({f"validation_{name}_mse_scaled": initial[j]
                         for j, name in enumerate(TARGETS, 1)})
        (folder / "initial_validation_metrics.json").write_text(json.dumps(baseline, indent=2) + "\n")
        save_best(-1, best)
        if lr_scheduler == "plateau":
            scheduler.step(best)
        print(f"Validation before fine-tuning: {best:.6g}", flush=True)
    best_for_stopping = best
    for epoch in range(n_epochs):
        learning_rate_used = optimizer.param_groups[0]["lr"]
        tr = train(device, train_loader, net, time_step, optimizer, criterion)
        va = test(device, test_loader, net, time_step, criterion)
        if lr_scheduler == "plateau":
            scheduler.step(va[0])
        elif scheduler is not None:
            scheduler.step()
        row = dict(epoch=epoch, train_loss=tr[0], validation_loss=va[0],
                   learning_rate=learning_rate_used,
                   next_learning_rate=optimizer.param_groups[0]["lr"],
                   elapsed_minutes=(time.time() - start) / 60)
        for j, name in enumerate(TARGETS, 1):
            row[f"train_{name}_mse_scaled"] = tr[j]
            row[f"validation_{name}_mse_scaled"] = va[j]
        rows.append(row)
        if va[0] < best:
            best = va[0]
            save_best(epoch, best)
        if va[0] < best_for_stopping - min_acc:
            best_for_stopping, stale = va[0], 0
        else:
            stale += 1
        pd.DataFrame(rows).to_csv(folder / "training_history.csv", index=False)
        print(f"Epoch {epoch + 1}: train={tr[0]:.6g}, validation={va[0]:.6g}, "
              f"best={best:.6g}, lr={learning_rate_used:.3g}", flush=True)
        if stale >= e_patience:
            break
    selected = torch.load(checkpoint_file, map_location=device, weights_only=True)
    net.load_state_dict(selected["model_state_dict"])
    if selected["epoch"] == -1:
        print("No fine-tuning epoch improved validation loss; keeping the starting weights.", flush=True)
    net.eval()
    return net, pd.DataFrame(rows)
