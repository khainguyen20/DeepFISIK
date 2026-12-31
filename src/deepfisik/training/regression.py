"""Interaction regression with a separate model-selection validation set."""
from pathlib import Path
import json

from deepfisik.parallel import graph_parallel as parallel
from deepfisik.parallel.recovery import EpochState
import pandas as pd
import torch

from deepfisik.losses.regression import MultiMSE
from deepfisik.inference.regression import encode_targets, physical_targets, run_model
from deepfisik.models.regression import RegressionGNN


def _epoch(device, loader, model, time_step, criterion, optimizer=None, accumulation_steps=1):
    spec = parallel.bare(model).spec
    count = len(spec.targets)

    def objective(net, data):
        outputs = run_model(net, data, device)
        target = encode_targets(physical_targets(data, device, spec), time_step, spec)
        losses = criterion(list(target.split(1, dim=1)), list(outputs[3:3 + count]))
        return losses[-1], *losses[:-1]

    return parallel.epoch(device, loader, model, objective, count + 1,
                          optimizer, accumulation_steps)


def train_regression(device, train_loader, validation_loader, spec, time_step,
                     model_params, folder, *, learning_rate, e_patience, min_acc, n_epochs,
                     weight_decay, run_metadata, accumulation_steps, lr_scheduler,
                     lr_patience, lr_factor, min_lr, initial_model, recovery_run):
    """Select on validation loss. Fine-tuning includes the unmodified starting model."""
    folder = Path(folder)
    is_finetune = initial_model is not None
    net = initial_model if is_finetune else RegressionGNN(model_params, spec)
    net = parallel.wrap(net.requires_grad_(True), device)
    criterion = MultiMSE(len(spec.targets)).to(device)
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
                       (train_loader, validation_loader), run_metadata)
    checkpoint_file = folder / "best_checkpoint.pt"

    def best_info(epoch):
        return dict(epoch=epoch, model_variant=spec.variant, kinetic_naming="oligomer_size", target_order=list(spec.targets),
                    target_encoding=spec.encoding, model_params=params,
                    time_step=float(time_step), run_metadata=run_metadata or {},
                    validation_loss=float(state.best),
                    selection_source="initial_checkpoint" if epoch == -1 else "training_epoch")

    if not state.resume:
        if is_finetune:
            initial = _epoch(device, validation_loader, net, time_step, criterion)
            state.best = state.threshold = initial[0]
            baseline = dict(validation_loss=state.best)
            baseline.update({f"validation_{name}_mse_scaled": initial[j]
                             for j, name in enumerate(spec.targets, 1)})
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
        tr = _epoch(device, train_loader, net, time_step, criterion, optimizer, accumulation_steps)
        va = _epoch(device, validation_loader, net, time_step, criterion)
        if lr_scheduler == "plateau":
            scheduler.step(va[0])
        elif scheduler is not None:
            scheduler.step()
        row = dict(epoch=epoch, train_loss=tr[0], validation_loss=va[0],
                   learning_rate=learning_rate_used,
                   next_learning_rate=optimizer.param_groups[0]["lr"],
                   elapsed_minutes=state.elapsed())
        for j, name in enumerate(spec.targets, 1):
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
