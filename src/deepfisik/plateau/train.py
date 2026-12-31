"""Four-output dimer regression with a separate model-selection validation set."""
from pathlib import Path
import json

from deepfisik.parallel import graph_parallel as parallel
from deepfisik.parallel.recovery import EpochState
import pandas as pd
import torch

from deepfisik.losses.regression import MultiMSE
from deepfisik.inference.regression import encode_targets, physical_targets, run_model
from deepfisik.plateau.schema import TARGETS, N_TARGETS, MODEL_VARIANT, TARGET_ENCODING
from deepfisik.training.settings import validate_training_options
from .schema import SPEC, GraphTransform, finetune_setup


def _epoch(device, loader, model, time_step, criterion, optimizer=None, accumulation_steps=1):
    def objective(net, data):
        outputs = run_model(net, data, device)
        target = encode_targets(physical_targets(data, device), time_step, SPEC)
        losses = criterion(list(target.split(1, dim=1)), list(outputs[3:3 + N_TARGETS]))
        return losses[-1], *losses[:-1]

    return parallel.epoch(device, loader, model, objective, N_TARGETS + 1,
                          optimizer, accumulation_steps)


def train(device, train_loader, model, time_step, optimizer, criterion):
    return _epoch(device, train_loader, model, time_step, criterion, optimizer)


def test(device, loader, model, time_step, criterion):
    """Historical name retained for callers; use this on validation during fitting."""
    return _epoch(device, loader, model, time_step, criterion)


def train_dimer(device, train_loader, test_loader, model, time_step,
                            model_params, savePath, date, checkpointFlag=False,
                            edge_col_name=None, learning_rate=.01, e_patience=10,
                            min_acc=.005, n_epochs=500, weight_decay=.01,
                            checkpoint_path=None, run_metadata=None, accumulation_steps=1,
                            lr_scheduler="step", lr_patience=5, lr_factor=.5, min_lr=1e-7,
                            initial_model=None, recovery_run=None):
    """test_loader is VALIDATION, never calibration or final test.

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
    net = parallel.wrap(net.requires_grad_(True), device)
    criterion = MultiMSE(N_TARGETS).to(device)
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
    state = EpochState(recovery_run, folder, net, optimizer, scheduler, device,
                       (train_loader, test_loader), run_metadata)
    checkpoint_file = folder / "best_checkpoint.pt"

    def best_info(epoch):
        return dict(epoch=epoch, model_variant=MODEL_VARIANT, kinetic_naming="oligomer_size", target_order=list(TARGETS),
                    target_encoding=TARGET_ENCODING, model_params=params,
                    time_step=float(time_step), run_metadata=run_metadata or {},
                    validation_loss=float(state.best),
                    selection_source="initial_checkpoint" if epoch == -1 else "training_epoch")

    if not state.resume:
        if is_finetune:
            initial = test(device, test_loader, net, time_step, criterion)
            state.best = state.threshold = initial[0]
            baseline = dict(validation_loss=state.best)
            baseline.update({f"validation_{name}_mse_scaled": initial[j]
                             for j, name in enumerate(TARGETS, 1)})
            if parallel.primary():
                (folder / "initial_validation_metrics.json").write_text(json.dumps(baseline, indent=2) + "\n")
            if lr_scheduler == "plateau":
                scheduler.step(state.best)
            parallel.log(f"Validation before fine-tuning: {state.best:.6g}", flush=True)
        state.commit(best_info(-1) if is_finetune else None)

    for epoch in range(len(state.rows), n_epochs):
        if state.stale >= e_patience:
            break
        learning_rate_used = optimizer.param_groups[0]["lr"]
        if accumulation_steps == 1:
            tr = train(device, train_loader, net, time_step, optimizer, criterion)
        else:
            tr = _epoch(device, train_loader, net, time_step, criterion, optimizer, accumulation_steps)
        va = test(device, test_loader, net, time_step, criterion)
        if lr_scheduler == "plateau":
            scheduler.step(va[0])
        elif scheduler is not None:
            scheduler.step()
        row = dict(epoch=epoch, train_loss=tr[0], validation_loss=va[0],
                   learning_rate=learning_rate_used,
                   next_learning_rate=optimizer.param_groups[0]["lr"],
                   elapsed_minutes=state.elapsed())
        for j, name in enumerate(TARGETS, 1):
            row[f"train_{name}_mse_scaled"] = tr[j]
            row[f"validation_{name}_mse_scaled"] = va[j]
        state.rows.append(row)
        improved = va[0] < state.best
        if improved:
            state.best = va[0]
        if va[0] < state.threshold - min_acc:
            state.threshold, state.stale = va[0], 0
        else:
            state.stale += 1
        state.commit(best_info(epoch) if improved else None)
        parallel.log(f"Epoch {epoch + 1}: train={tr[0]:.6g}, validation={va[0]:.6g}, "
              f"best={state.best:.6g}, lr={learning_rate_used:.3g}", flush=True)
    parallel.barrier()
    net = parallel.bare(net)
    selected = torch.load(checkpoint_file, map_location=device, weights_only=True)
    net.load_state_dict(selected["model_state_dict"])
    if selected["epoch"] == -1:
        parallel.log("No fine-tuning epoch improved validation loss; keeping the starting weights.", flush=True)
    net.eval()
    return net, pd.DataFrame(state.rows)
